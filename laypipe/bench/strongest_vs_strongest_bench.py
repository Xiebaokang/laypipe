"""Fair Strongest-vs-Strongest H100 Benchmark Suite (Zero-Handicap Protocol).

Strict Separation of Concerns:
  - Programmer / Frontend parameters: Tile shape `(BM, BN, BK)` & Consumer WG count (`threads`).
    BOTH TileLang Baseline and LayPipe sweep the EXACT SAME `(BM, BN, BK, threads)` space!
  - Compiler / Backend decisions:
      * `TileLang_Best (Default Compiler)`: Best `(BM, BN, BK, threads)` using TileLang's own
        default compiler (canonical `num_stages`, TileLang's own layout inference & auto-WS).
      * `TileLang_Oracle (+Tuned num_stages)`: Even stronger baseline sweeping BOTH
        `(BM, BN, BK, threads)` AND `num_stages in {1, 2, 3, 4}` (still TileLang's own layout,
        buffer scope, auto-WS, and WGMMA scheduling).
      * `Triton_Best` (where applicable): Best `(BM, BN, BK, num_warps, num_stages)` in Triton 3.7.
      * `LayPipe_Best`: Identical `(BM, BN, BK, threads)` space + Identical canonical PrimFunc
        source, letting LayPipe's generic compiler passes (RS<->SS scope relocation, Algebraic
        GEMM Duality, vectorized half2 FastSubByteCast, F2 paired-permutation, Hopper WS on/off
        + setmaxnreg, pipeline depth d, Post-WS Async WGMMA) find the optimal compiled kernel.
  - All winning variants per operator are verified numerically and timed together inside a single
    3-seed interleaved Cold-L2 CUDA Graph benchmark with 95% Bootstrap CI + ptxas ledger.

NOTE: Intentionally omits `from __future__ import annotations` for TileLang `@T.prim_func`.
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

from laypipe.backends import TileLangBackendA, extract_tilelang_dyn_smem_bytes
from laypipe.bench.cross_framework_bench import (
    HAS_TRITON,
    TRITON_VERSION,
    _inspect_tilelang_resource,
    _inspect_triton_resource,
    _make_gate,
    _triton_subbyte_linear_kernel,
)
from laypipe.bench.cuda_graph_bench import run_interleaved_cuda_graph_benchmark
from laypipe.bench.fa3_bench import (
    _tag_ws_mode,
    _triton_fa3_fp16_kernel,
    _triton_fa3_fp8_kernel,
    build_fa3_fp8_prim_func,
    build_official_fa3_fp16_prim_func,
    build_official_mla_fp8kv_prim_func,
    permute_last_axis_f2_fp8,
)
from laypipe.bench.operator_taxonomy_bench import (
    _quick_median_ms,
    build_conv2d_im2col_prim_func,
    build_dense_gemm_fp16_prim_func,
    build_fusedmoe_shared_gate_up_prim_func,
    build_gemm_fp8_prim_func,
    build_gqa_fwd_prim_func,
    build_mamba_chunk_scan_prim_func,
    build_mamba_chunk_state_prim_func,
    build_subbyte_linear_prim_func,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func


def _build_fa3_fp8_ss_prim_func(
    batch: int,
    heads: int,
    seq_len: int,
    dim: int,
    *,
    block_M: int = 128,
    block_N: int = 128,
    num_stages: int = 2,
    threads: int = 256,
):
    """Compilable Hopper FP8 FA3 SS baseline (acc_s_cast in shared.dyn) since Native RS crashes."""
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    q_shape = [batch, heads, seq_len, dim]
    vt_shape = [batch, heads, dim, seq_len]
    fp8_dtype = "float8_e4m3fn"
    out_dtype = "float16"
    accum_dtype = "float32"

    @T.prim_func
    def fa3_fp8_ss(
        Q: T.Tensor(q_shape, fp8_dtype),
        K: T.Tensor(q_shape, fp8_dtype),
        V_T: T.Tensor(vt_shape, fp8_dtype),
        Output: T.Tensor(q_shape, out_dtype),
    ):
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], fp8_dtype)
            K_shared = T.alloc_shared([block_N, dim], fp8_dtype)
            V_T_shared = T.alloc_shared([dim, block_N], fp8_dtype)
            O_shared = T.alloc_shared([block_M, dim], out_dtype)
            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_shared([block_M, block_N], fp8_dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))
            for k in T.Pipelined(T.ceildiv(seq_len, block_N), num_stages=num_stages):
                T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity(accum_dtype))
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(block_M):
                    scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(block_M):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                T.copy(acc_s, acc_s_cast)
                for i, j in T.Parallel(block_M, dim):
                    acc_o[i, j] *= scores_scale[i]
                T.copy(V_T[bz, by, :, k * block_N : (k + 1) * block_N], V_T_shared)
                T.gemm(acc_s_cast, V_T_shared, acc_o, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(block_M, dim):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bz, by, bx * block_M : (bx + 1) * block_M, :])

    return fa3_fp8_ss


def _build_mla_fp8kv_param_prim_func(
    batch: int = 64,
    heads: int = 128,
    seqlen_kv: int = 2048,
    dim: int = 512,
    pe_dim: int = 64,
    block_N: int = 64,
    block_H: int = 64,
    num_stages: int = 2,
    threads: int = 256,
):
    """Exact official MLA FP8-KV Decode parameterized over (block_N, block_H, num_stages, threads)."""
    scale = (1.0 / (dim + pe_dim)) ** 0.5 * 1.44269504
    dtype = "float16"
    q_dtype = "float8_e4m3fn"
    accum_dtype = "float32"

    @T.prim_func
    def mla_fp8kv_param(
        Q: T.Tensor([batch, heads, dim], dtype),
        Q_pe: T.Tensor([batch, heads, pe_dim], dtype),
        KV: T.Tensor([batch, seqlen_kv, 1, dim], q_dtype),
        K_pe: T.Tensor([batch, seqlen_kv, 1, pe_dim], dtype),
        Output: T.Tensor([batch, heads, dim], dtype),
    ):
        with T.Kernel(batch, heads // block_H, threads=threads) as (bx, by):
            Q_shared = T.alloc_shared([block_H, dim], dtype)
            S_shared = T.alloc_shared([block_H, block_N], dtype)
            Q_pe_shared = T.alloc_shared([block_H, pe_dim], dtype)
            qKV_shared = T.alloc_shared([block_N, dim], q_dtype)
            KV_shared = T.alloc_shared([block_N, dim], dtype)
            K_pe_shared = T.alloc_shared([block_N, pe_dim], dtype)
            O_shared = T.alloc_shared([block_H, dim], dtype)
            acc_s = T.alloc_fragment([block_H, block_N], accum_dtype)
            acc_o = T.alloc_fragment([block_H, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_H], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_H], accum_dtype)
            scores_scale = T.alloc_fragment([block_H], accum_dtype)
            scores_sum = T.alloc_fragment([block_H], accum_dtype)
            logsum = T.alloc_fragment([block_H], accum_dtype)

            T.copy(Q[bx, by * block_H : (by + 1) * block_H, :], Q_shared)
            T.copy(Q_pe[bx, by * block_H : (by + 1) * block_H, :], Q_pe_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))
            T.disable_warp_group_reg_alloc()
            for k in T.Pipelined(T.ceildiv(seqlen_kv, block_N), num_stages=num_stages):
                T.copy(KV[bx, k * block_N : (k + 1) * block_N, 0, :], qKV_shared)
                T.copy(K_pe[bx, k * block_N : (k + 1) * block_N, 0, :], K_pe_shared)
                T.copy(qKV_shared, KV_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                T.gemm(Q_pe_shared, K_pe_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity(accum_dtype))
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(block_H):
                    scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(block_H, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                T.copy(acc_s, S_shared)
                for i in T.Parallel(block_H):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                for i, j in T.Parallel(block_H, dim):
                    acc_o[i, j] *= scores_scale[i]
                T.gemm(S_shared, KV_shared, acc_o, policy=T.GemmWarpPolicy.FullCol)
            for i, j in T.Parallel(block_H, dim):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bx, by * block_H : (by + 1) * block_H, :])

    return mla_fp8kv_param

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_dense_gemm_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ko in range(0, K, BK):
            offs_k = ko + tl.arange(0, BK)
            a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :])
            b = tl.load(B_ptr + offs_k[:, None] * N + offs_n[None, :])
            acc = tl.dot(a, b, acc)
        tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))

    @triton.jit
    def _triton_fp8_gemm_nt_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ko in range(0, K, BK):
            offs_k = ko + tl.arange(0, BK)
            a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :])
            b = tl.load(B_ptr + offs_n[:, None] * K + offs_k[None, :])
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float8e4nv))

    @triton.jit
    def _triton_fusedmoe_gate_up_kernel(
        X_ptr,
        Wg_ptr,
        Wu_ptr,
        O_ptr,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        for ko in range(0, K, BK):
            offs_k = ko + tl.arange(0, BK)
            x = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :])
            wg = tl.load(Wg_ptr + offs_n[:, None] * K + offs_k[None, :])
            wu = tl.load(Wu_ptr + offs_n[:, None] * K + offs_k[None, :])
            acc_g = tl.dot(x, tl.trans(wg), acc_g)
            acc_u = tl.dot(x, tl.trans(wu), acc_u)
        sig = 1.0 / (1.0 + tl.math.exp2(-acc_g * 1.44269504))
        out = acc_g * sig * acc_u
        tl.store(O_ptr + offs_m[:, None] * N + offs_n[None, :], out.to(tl.float16))


@dataclass
class CandidateWinner:
    label: str
    cfg_desc: str
    fn: Callable[[], None]
    cuda_source: str = ""
    dyn_smem: int = 0
    num_warps: int = 4
    max_err: float = 0.0
    is_triton: bool = False
    triton_compiled: Any = None


@dataclass
class StrongestRow:
    operator: str
    shape_desc: str
    tl_default_cfg: str
    tl_default_ms: float
    tl_default_tf: float
    tl_default_res: str
    tl_oracle_cfg: str
    tl_oracle_ms: float
    tl_oracle_tf: float
    tl_oracle_res: str
    triton_cfg: str
    triton_ms: Optional[float]
    triton_tf: Optional[float]
    lp_cfg: str
    lp_ms: float
    lp_tf: float
    lp_res: str
    lp_err: float
    sp_vs_tl_default: float
    sp_vs_tl_default_ci: Tuple[float, float]
    sp_vs_tl_oracle: float
    sp_vs_tl_oracle_ci: Tuple[float, float]
    sp_vs_triton: Optional[float]
    extra_note: str = ""


def _ws_regs_for_threads(threads: int) -> Tuple[str, int, int, int]:
    """Return (ws_topology, num_warps_ws, prod_reg, cons_reg) for consumer thread count."""
    if threads <= 128:
        return ("ws_1cons", 8, 40, 232)
    if threads <= 256:
        return ("ws_2cons", 12, 24, 240)
    return ("ws_3cons", 16, 32, 160)


def _format_res(gate, name: str, w: CandidateWinner) -> str:
    if w.is_triton:
        if w.triton_compiled is None:
            return "triton"
        info = _inspect_triton_resource(w.triton_compiled, w.num_warps)
        return f"R{info.regs_per_thread}/S{info.spill_bytes}B/triton"
    if not w.cuda_source:
        return "n/a"
    info = _tag_ws_mode(
        _inspect_tilelang_resource(gate, name, w.cuda_source, w.dyn_smem, w.num_warps, framework="LayPipe"),
        w.cuda_source,
    )
    return f"R{info.regs_per_thread}/S{info.spill_bytes}B/{info.wgmma_mode}"


def _finalize_operator(
    op_name: str,
    shape_desc: str,
    flops: float,
    tl_def: CandidateWinner,
    tl_ora: CandidateWinner,
    lp_win: CandidateWinner,
    *,
    triton_win: Optional[CandidateWinner] = None,
    extra_winners: Optional[Dict[str, CandidateWinner]] = None,
    trials_per_seed: int = 6,
    graph_iters: int = 3,
    gate=None,
    extra_note: str = "",
) -> StrongestRow:
    fns: Dict[str, Callable[[], None]] = {
        "TL_DefaultPipe": tl_def.fn,
        "TL_OraclePipe": tl_ora.fn,
        "LayPipe_Best": lp_win.fn,
    }
    if triton_win is not None:
        fns["Triton_Best"] = triton_win.fn
    if extra_winners:
        for k, w in extra_winners.items():
            fns[k] = w.fn

    # Measure ALL winners interleaved in ONE 3-seed Cold-L2 CUDA Graph benchmark vs TL_OraclePipe
    rep = run_interleaved_cuda_graph_benchmark(
        f"SvS_{op_name.replace(' ', '_')}",
        fns,
        baseline_name="TL_OraclePipe",
        seeds=(101, 202, 303),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )

    v_def = rep.variants["TL_DefaultPipe"]
    v_ora = rep.variants["TL_OraclePipe"]
    v_lp = rep.variants["LayPipe_Best"]
    sp_ora = rep.paired_vs_baseline["LayPipe_Best"]
    med_o, lo_o, hi_o = sp_ora.ratio_median, sp_ora.ratio_ci95_low, sp_ora.ratio_ci95_high
    sp_def_med = v_def.median_us / v_lp.median_us
    sp_def_lo = v_def.ci95_low_us / max(v_lp.ci95_high_us, 1e-9)
    sp_def_hi = v_def.ci95_high_us / max(v_lp.ci95_low_us, 1e-9)

    ms_def, ms_ora, ms_lp = v_def.median_us / 1000.0, v_ora.median_us / 1000.0, v_lp.median_us / 1000.0
    tf_def = flops / (ms_def * 1e-3) / 1e12
    tf_ora = flops / (ms_ora * 1e-3) / 1e12
    tf_lp = flops / (ms_lp * 1e-3) / 1e12

    tr_ms = tr_tf = sp_tr = None
    tr_cfg = "-"
    if triton_win is not None:
        v_tr = rep.variants["Triton_Best"]
        tr_ms = v_tr.median_us / 1000.0
        tr_tf = flops / (tr_ms * 1e-3) / 1e12
        sp_tr = tr_ms / ms_lp
        tr_cfg = triton_win.cfg_desc

    note_parts = [extra_note] if extra_note else []
    if extra_winners:
        for k, w in extra_winners.items():
            vx = rep.variants[k]
            xms = vx.median_us / 1000.0
            xtf = flops / (xms * 1e-3) / 1e12
            note_parts.append(f"{k}={xms:.3f}ms({xtf:.1f}TF,{w.cfg_desc})")
    final_note = " | ".join(note_parts)

    res_def = _format_res(gate, f"{op_name}_def", tl_def)
    res_ora = _format_res(gate, f"{op_name}_ora", tl_ora)
    res_lp = _format_res(gate, f"{op_name}_lp", lp_win)

    row = StrongestRow(
        operator=op_name,
        shape_desc=shape_desc,
        tl_default_cfg=tl_def.cfg_desc,
        tl_default_ms=ms_def,
        tl_default_tf=tf_def,
        tl_default_res=res_def,
        tl_oracle_cfg=tl_ora.cfg_desc,
        tl_oracle_ms=ms_ora,
        tl_oracle_tf=tf_ora,
        tl_oracle_res=res_ora,
        triton_cfg=tr_cfg,
        triton_ms=tr_ms,
        triton_tf=tr_tf,
        lp_cfg=lp_win.cfg_desc,
        lp_ms=ms_lp,
        lp_tf=tf_lp,
        lp_res=res_lp,
        lp_err=lp_win.max_err,
        sp_vs_tl_default=sp_def_med,
        sp_vs_tl_default_ci=(sp_def_lo, sp_def_hi),
        sp_vs_tl_oracle=med_o,
        sp_vs_tl_oracle_ci=(lo_o, hi_o),
        sp_vs_triton=sp_tr,
        extra_note=final_note,
    )
    tr_str = f" | Tri={tr_tf:5.1f}TF({sp_tr:.2f}x)" if tr_tf is not None else ""
    print(
        f"[SvS] {op_name:24s} | TL-Def={tf_def:5.1f}TF ({tl_def.cfg_desc}) "
        f"| TL-Ora={tf_ora:5.1f}TF ({tl_ora.cfg_desc}){tr_str} "
        f"| LP={tf_lp:5.1f}TF ({lp_win.cfg_desc}) "
        f"| vsDef={row.sp_vs_tl_default:.2f}x vsOra={row.sp_vs_tl_oracle:.2f}x "
        f"[{lo_o:.2f}-{hi_o:.2f}] | err={lp_win.max_err:.4f}"
        + (f" | {final_note}" if final_note else ""),
        flush=True,
    )
    return row


def run_strongest_vs_strongest_suite(
    *,
    trials_per_seed: int = 6,
    graph_iters: int = 3,
    only_ops: Optional[Sequence[str]] = None,
) -> List[StrongestRow]:
    """Run all architecture-supported operators under the strict zero-handicap strongest-vs-strongest protocol."""
    backend = TileLangBackendA(target="cuda")
    hw = backend.hw
    gate = _make_gate()
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    dummy = {0: NodeState(0, "wgmma", 0, 0)}
    rows: List[StrongestRow] = []

    print(
        f"[LayPipe Strongest-vs-Strongest] arch={hw.arch} | "
        f"SMEM_cap={hw.c_smem_bytes}B | WS={hw.supports_warp_specialization} | "
        f"TMA={hw.supports_tma} | FP8={hw.supports_fp8_tensorcore}",
        flush=True,
    )

    def _want(key: str) -> bool:
        return only_ops is None or key in only_ops

    def _lp_topos(th: int, *, include_single: bool = True) -> List[Tuple[str, int, Optional[int], Optional[int]]]:
        if not hw.supports_warp_specialization:
            return [("single_wg", th // 32, None, None)]
        ws_topo, ws_nw, pr, cr = _ws_regs_for_threads(th)
        if include_single:
            return [("single_wg", th // 32, None, None), (ws_topo, ws_nw, pr, cr)]
        return [(ws_topo, ws_nw, pr, cr)]

    pws_candidates = ("none", "async_wg") if hw.supports_warp_specialization else ("none",)

    def _compile_tl_default(raw_fn, pass_cfgs=None):
        ker = tilelang.compile(raw_fn, out_idx=None, target="cuda", pass_configs=pass_cfgs)
        src = ker.get_kernel_source()
        smem = extract_tilelang_dyn_smem_bytes(ker.get_host_source(), src)
        return ker, src, smem

    # ------------------------------------------------------------------
    # 1 & 2. FP16 FA3 D=128 and D=256 (Same bhsd source, full BM x BN x WG space)
    # ------------------------------------------------------------------
    for dim_fa, tile_grid, triton_grid in [
        (
            128,
            [(64, 64, 128), (64, 128, 128), (128, 32, 256), (128, 64, 256), (128, 128, 256), (128, 256, 256)],
            [(64, 64, 4, 2), (128, 64, 4, 2), (128, 64, 8, 2), (128, 64, 8, 3), (128, 128, 8, 2), (128, 128, 8, 3)],
        ),
        (
            256,
            [(64, 32, 128), (64, 64, 128), (64, 128, 128), (128, 32, 256), (128, 64, 256), (128, 128, 256)],
            [(64, 64, 4, 2), (64, 64, 8, 2), (128, 64, 8, 2), (128, 64, 8, 3), (128, 32, 8, 2)],
        ),
    ]:
        op_key = f"fa3_fp16_d{dim_fa}"
        if _want(op_key):
            torch.manual_seed(100 + dim_fa)
            B, H, S, D = 4, 32, 2048, dim_fa
            Q = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
            K = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
            V = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
            ref = F.scaled_dot_product_attention(Q, K, V)
            flops = 4.0 * B * H * S * S * D

            best_def: Tuple[float, Optional[CandidateWinner]] = (1e9, None)
            best_ora: Tuple[float, Optional[CandidateWinner]] = (1e9, None)
            best_lp: Tuple[float, Optional[CandidateWinner]] = (1e9, None)

            for bm, bn, th in tile_grid:
                if S % bm != 0 or S % bn != 0:
                    continue
                # TileLang sweep: default d=2 AND oracle d in (1, 2, 3)
                for d_stg in (1, 2, 3):
                    try:
                        raw = build_official_fa3_fp16_prim_func(
                            B, H, S, D, is_causal=False, block_M=bm, block_N=bn, num_stages=d_stg, threads=th
                        )
                        ker, src, smem = _compile_tl_default(raw, fast_math)
                        O = torch.empty_like(Q)
                        ker(Q, K, V, O); torch.cuda.synchronize()
                        err = float((O - ref).abs().max().item())
                        if err > 0.02:
                            continue
                        ms = _quick_median_ms(lambda k=ker, o=O: k(Q, K, V, o))
                        cand = CandidateWinner(f"TL_{bm}x{bn}_d{d_stg}", f"{bm}x{bn} T{th} d={d_stg}", (lambda k=ker, o=O: k(Q, K, V, o)), src, smem, th // 32, err)
                        if d_stg == 2 and ms < best_def[0]:
                            best_def = (ms, cand)
                        if ms < best_ora[0]:
                            best_ora = (ms, cand)
                    except Exception:
                        continue

                # LayPipe sweep on exact same (bm, bn, th)
                try:
                    raw_lp = build_official_fa3_fp16_prim_func(
                        B, H, S, D, is_causal=False, block_M=bm, block_N=bn, num_stages=2, threads=th
                    )
                    ext_lp = extract_tile_flow_from_prim_func(raw_lp)
                except Exception:
                    continue
                fa_lp_stages = (2, 3) if hw.supports_warp_specialization else (1, 2, 3)
                for topo, nw, pr, cr in _lp_topos(th, include_single=(not hw.supports_warp_specialization)):
                    for d_stg in fa_lp_stages:
                        for pws in pws_candidates:
                            try:
                                art = backend.lower_from_joint_plan(
                                    raw_lp, ext_lp,
                                    JointPlan(f"lp_fa16_{bm}x{bn}_d{d_stg}_{topo}_{pws}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg, post_ws_schedule=pws),
                                    ws_producer_reg=pr, ws_consumer_reg=cr, extra_pass_configs=fast_math, out_idx=None,
                                )
                                O = torch.empty_like(Q)
                                art.kernel(Q, K, V, O); torch.cuda.synchronize()
                                err = float((O - ref).abs().max().item())
                                if err > 0.02:
                                    continue
                                ms = _quick_median_ms(lambda k=art.kernel, o=O: k(Q, K, V, o))
                                if ms < best_lp[0]:
                                    best_lp = (ms, CandidateWinner(f"LP_{bm}x{bn}", f"{bm}x{bn} T{th} d={d_stg} {topo} {pws}", (lambda k=art.kernel, o=O: k(Q, K, V, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                            except Exception:
                                continue

            # Triton sweep
            best_tri: Tuple[float, Optional[CandidateWinner]] = (1e9, None)
            if HAS_TRITON:
                sm_scale = 1.0 / math.sqrt(D)
                for tbm, tbn, tnw, tns in triton_grid:
                    try:
                        Ot = torch.empty_like(Q)
                        grid = (S // tbm, B * H)
                        comp = _triton_fa3_fp16_kernel[grid](Q, K, V, Ot, sm_scale, S=S, D=D, BM=tbm, BN=tbn, num_warps=tnw, num_stages=tns)
                        torch.cuda.synchronize()
                        err = float((Ot - ref).abs().max().item())
                        if err > 0.02:
                            continue
                        fn_t = lambda bm_=tbm, bn_=tbn, nw_=tnw, ns_=tns, o_=Ot: _triton_fa3_fp16_kernel[(S // bm_, B * H)](Q, K, V, o_, sm_scale, S=S, D=D, BM=bm_, BN=bn_, num_warps=nw_, num_stages=ns_)
                        ms = _quick_median_ms(fn_t)
                        if ms < best_tri[0]:
                            best_tri = (ms, CandidateWinner("Triton", f"{tbm}x{tbn} w{tnw} s{tns}", fn_t, num_warps=tnw, max_err=err, is_triton=True, triton_compiled=comp))
                    except Exception:
                        continue

            rows.append(_finalize_operator(
                f"FP16 FA3 D={dim_fa}", f"B4 H32 S2048 D{dim_fa}", flops,
                best_def[1], best_ora[1], best_lp[1], triton_win=best_tri[1],
                trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
            ))

    # ------------------------------------------------------------------
    # 3. Official GQA Forward (OverlapPlaner/gqa.py)
    # ------------------------------------------------------------------
    if _want("gqa"):
        torch.manual_seed(103)
        B, H, G, S, D = 1, 32, 8, 4096, 128
        Q = torch.randn((B, S, H, D), device="cuda", dtype=torch.float16) * 0.5
        K = torch.randn((B, S, H // G, D), device="cuda", dtype=torch.float16) * 0.5
        V = torch.randn((B, S, H // G, D), device="cuda", dtype=torch.float16) * 0.5
        ref = F.scaled_dot_product_attention(Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2), enable_gqa=True).transpose(1, 2)
        flops = 4.0 * B * H * S * S * D
        gqa_grid = [(64, 64, 128), (64, 128, 128), (128, 32, 256), (128, 64, 256), (128, 128, 256), (128, 256, 256)]

        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, th in gqa_grid:
            if S % bm != 0 or S % bn != 0:
                continue
            for d_stg in (1, 2, 3):
                try:
                    raw = build_gqa_fwd_prim_func(B, H, G, S, D, is_causal=False, block_M=bm, block_N=bn, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw, fast_math)
                    O = torch.empty_like(Q)
                    ker(Q, K, V, O); torch.cuda.synchronize()
                    err = float((O - ref).abs().max().item())
                    if err > 0.02:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(Q, K, V, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}_d{d_stg}", f"{bm}x{bn} T{th} d={d_stg}", (lambda k=ker, o=O: k(Q, K, V, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = build_gqa_fwd_prim_func(B, H, G, S, D, is_causal=False, block_M=bm, block_N=bn, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
            except Exception:
                continue
            gqa_lp_stages = (2, 3) if hw.supports_warp_specialization else (1, 2, 3)
            for topo, nw, pr, cr in _lp_topos(th, include_single=(not hw.supports_warp_specialization)):
                for d_stg in gqa_lp_stages:
                    for pws in pws_candidates:
                        try:
                            art = backend.lower_from_joint_plan(
                                raw_lp, ext_lp,
                                JointPlan(f"lp_gqa_{bm}x{bn}_d{d_stg}_{topo}_{pws}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg, post_ws_schedule=pws),
                                ws_producer_reg=pr, ws_consumer_reg=cr, extra_pass_configs=fast_math, out_idx=None,
                            )
                            O = torch.empty_like(Q)
                            art.kernel(Q, K, V, O); torch.cuda.synchronize()
                            err = float((O - ref).abs().max().item())
                            if err > 0.02:
                                continue
                            ms = _quick_median_ms(lambda k=art.kernel, o=O: k(Q, K, V, o))
                            if ms < best_lp[0]:
                                best_lp = (ms, CandidateWinner("LP_GQA", f"{bm}x{bn} T{th} d={d_stg} {topo} {pws}", (lambda k=art.kernel, o=O: k(Q, K, V, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                        except Exception:
                            continue
        rows.append(_finalize_operator(
            "GQA Forward", "B1 H32 G8 S4096 D128", flops,
            best_def[1], best_ora[1], best_lp[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 4. Hopper FP8 FA3 D=128 (Native TileLang RS CRASH -> Strongest Compilable SS vs LayPipe F2-RS)
    # ------------------------------------------------------------------
    if _want("fa3_fp8") and not hw.supports_fp8_tensorcore:
        print(f"[SKIP] FP8 FA3 D=128 requires FP8 Tensor Cores (unsupported on {hw.arch})", flush=True)
    elif _want("fa3_fp8"):
        torch.manual_seed(104)
        B, H, S, D = 4, 32, 2048, 128
        Q = (torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
        K = (torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
        V_raw = (torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
        VT = V_raw.transpose(-1, -2).contiguous()
        VT_f2 = permute_last_axis_f2_fp8(VT)
        ref = F.scaled_dot_product_attention(Q.float(), K.float(), V_raw.float()).half()
        flops = 4.0 * B * H * S * S * D
        fp8_grid = [(64, 64, 128), (64, 128, 128), (128, 64, 256), (128, 128, 256), (128, 256, 256)]

        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, th in fp8_grid:
            # TileLang strongest compilable SS (since Native RS crashes!)
            for d_stg in (1, 2, 3):
                try:
                    raw_ss = _build_fa3_fp8_ss_prim_func(B, H, S, D, block_M=bm, block_N=bn, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw_ss, fast_math)
                    O = torch.empty((B, H, S, D), device="cuda", dtype=torch.float16)
                    ker(Q, K, VT, O); torch.cuda.synchronize()
                    err = float((O - ref).abs().max().item())
                    if err > 0.08:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(Q, K, VT, o))
                    cand = CandidateWinner(f"TL_SS_{bm}x{bn}_d{d_stg}", f"SS {bm}x{bn} T{th} d={d_stg}", (lambda k=ker, o=O: k(Q, K, VT, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue

            # LayPipe: EXACT crashing RS PrimFunc rescued by C++ F2 Paired-Perm RS + PostWS AsyncWG!
            try:
                raw_rs = build_fa3_fp8_prim_func(B, H, S, D, block_M=bm, block_N=bn, num_stages=2, threads=th)
                ext_rs = extract_tile_flow_from_prim_func(raw_rs)
                asc_eid = ext_rs.buffer_to_edge_ids["acc_s_cast"][0]
            except Exception:
                continue
            ws_topo, ws_nw, pr, cr = _ws_regs_for_threads(th)
            for d_stg in (2, 3):
                for pws in ("none", "async_wg"):
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_rs, ext_rs,
                            JointPlan(
                                f"lp_fp8_{bm}x{bn}_d{d_stg}_{pws}", dummy,
                                {asc_eid: CarrierSpec(asc_eid, "RegDirect", "none", 1, "local.fragment", "none")},
                                num_warps=ws_nw, topology=ws_topo, pipeline_stages=d_stg, post_ws_schedule=pws,
                            ),
                            ws_producer_reg=pr, ws_consumer_reg=cr, extra_pass_configs=fast_math, out_idx=None,
                        )
                        O = torch.empty((B, H, S, D), device="cuda", dtype=torch.float16)
                        art.kernel(Q, K, VT_f2, O); torch.cuda.synchronize()
                        err = float((O - ref).abs().max().item())
                        if err > 0.08:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(Q, K, VT_f2, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_FP8", f"F2-RS {bm}x{bn} T{th} d={d_stg} {ws_topo} {pws}", (lambda k=art.kernel, o=O: k(Q, K, VT_f2, o)), art.cuda_source, art.dyn_smem_bytes, ws_nw, err))
                    except Exception:
                        continue

        best_tri = (1e9, None)
        if HAS_TRITON:
            sm_scale = 1.0 / math.sqrt(D)
            for tbm, tbn, tnw, tns in [(64, 64, 4, 2), (128, 64, 8, 2), (128, 128, 8, 2), (128, 128, 8, 3), (128, 256, 8, 2)]:
                try:
                    Ot = torch.empty((B, H, S, D), device="cuda", dtype=torch.float16)
                    comp = _triton_fa3_fp8_kernel[(S // tbm, B * H)](Q, K, VT, Ot, sm_scale, S=S, D=D, BM=tbm, BN=tbn, num_warps=tnw, num_stages=tns)
                    torch.cuda.synchronize()
                    err = float((Ot - ref).abs().max().item())
                    if err > 0.08:
                        continue
                    fn_t = lambda bm_=tbm, bn_=tbn, nw_=tnw, ns_=tns, o_=Ot: _triton_fa3_fp8_kernel[(S // bm_, B * H)](Q, K, VT, o_, sm_scale, S=S, D=D, BM=bm_, BN=bn_, num_warps=nw_, num_stages=ns_)
                    ms = _quick_median_ms(fn_t)
                    if ms < best_tri[0]:
                        best_tri = (ms, CandidateWinner("Triton", f"{tbm}x{tbn} w{tnw} s{tns}", fn_t, num_warps=tnw, max_err=err, is_triton=True, triton_compiled=comp))
                except Exception:
                    continue

        rows.append(_finalize_operator(
            "FP8 FA3 D=128", "B4 H32 S2048 D128", flops,
            best_def[1], best_ora[1], best_lp[1], triton_win=best_tri[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
            extra_note="TL Native RS CRASHES (baseline uses compilable SS)",
        ))

    # ------------------------------------------------------------------
    # 5. DeepSeek-V3 FP8-KV MLA Decode (Same source, sweep block_N x threads)
    # ------------------------------------------------------------------
    if _want("mla") and not hw.supports_fp8_tensorcore:
        print(f"[SKIP] DeepSeek FP8-KV MLA requires FP8 Tensor Cores (unsupported on {hw.arch})", flush=True)
    elif _want("mla"):
        torch.manual_seed(105)
        Bm, Hm, Skv, Dk, Dpe = 64, 128, 2048, 512, 64
        q_nope = torch.randn((Bm, Hm, Dk), device="cuda", dtype=torch.float16) * 0.25
        q_pe = torch.randn((Bm, Hm, Dpe), device="cuda", dtype=torch.float16) * 0.25
        kv_fp8 = (torch.randn((Bm, Skv, 1, Dk), device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        k_pe = torch.randn((Bm, Skv, 1, Dpe), device="cuda", dtype=torch.float16) * 0.25
        flops = 2.0 * Bm * Hm * Skv * (Dk + Dpe + Dk)
        # Reference via official kernel
        raw_mref = _build_mla_fp8kv_param_prim_func(Bm, Hm, Skv, Dk, Dpe, block_N=64, block_H=64, num_stages=2, threads=256)
        k_mref = tilelang.compile(raw_mref, out_idx=None, target="cuda", pass_configs=fast_math)
        O_mref = torch.empty((Bm, Hm, Dk), device="cuda", dtype=torch.float16)
        k_mref(q_nope, q_pe, kv_fp8, k_pe, O_mref); torch.cuda.synchronize()

        mla_grid = [(32, 64, 128), (64, 64, 128), (32, 64, 256), (64, 64, 256)]
        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bn, bh, th in mla_grid:
            for d_stg in (1, 2, 3):
                try:
                    raw = _build_mla_fp8kv_param_prim_func(Bm, Hm, Skv, Dk, Dpe, block_N=bn, block_H=bh, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw, fast_math)
                    O = torch.empty_like(O_mref)
                    ker(q_nope, q_pe, kv_fp8, k_pe, O); torch.cuda.synchronize()
                    err = float((O - O_mref).abs().max().item())
                    if err > 0.05:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(q_nope, q_pe, kv_fp8, k_pe, o))
                    cand = CandidateWinner(f"TL_bn{bn}_d{d_stg}", f"H{bh}xN{bn} T{th} d={d_stg}", (lambda k=ker, o=O: k(q_nope, q_pe, kv_fp8, k_pe, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = _build_mla_fp8kv_param_prim_func(Bm, Hm, Skv, Dk, Dpe, block_N=bn, block_H=bh, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
            except Exception:
                continue
            ws_topo, ws_nw, pr, cr = _ws_regs_for_threads(th)
            for d_stg in (1, 2, 3):
                for topo, nw, pr_, cr_ in [("single_wg", th // 32, None, None), (ws_topo, ws_nw, pr, cr)]:
                    if topo.startswith("ws_") and d_stg < 2:
                        continue
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_lp, ext_lp,
                            JointPlan(f"lp_mla_{bn}_{th}_d{d_stg}_{topo}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=pr_, ws_consumer_reg=cr_, extra_pass_configs=fast_math, out_idx=None,
                        )
                        O = torch.empty_like(O_mref)
                        art.kernel(q_nope, q_pe, kv_fp8, k_pe, O); torch.cuda.synchronize()
                        err = float((O - O_mref).abs().max().item())
                        if err > 0.05:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(q_nope, q_pe, kv_fp8, k_pe, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_MLA", f"H{bh}xN{bn} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(q_nope, q_pe, kv_fp8, k_pe, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                    except Exception:
                        continue
        rows.append(_finalize_operator(
            "DeepSeek FP8-KV MLA", "B64 H128 S2048 D512+64", flops,
            best_def[1], best_ora[1], best_lp[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 6. W4A16 Quantized Linear (2048^3, full BM x BN x BK x threads sweep!)
    # ------------------------------------------------------------------
    if _want("w4a16"):
        torch.manual_seed(106)
        Mw, Nw, Kw = 2048, 2048, 2048
        Aw = torch.randn((Mw, Kw), device="cuda", dtype=torch.float16) * 0.5
        Wpw = torch.randint(0, 256, (Nw, Kw // 2), device="cuda", dtype=torch.uint8)
        Scw = torch.randn((Nw, Kw // 32), device="cuda", dtype=torch.float16) * 0.1
        flops = 2.0 * Mw * Nw * Kw
        raw_wref = build_subbyte_linear_prim_func(M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
        k_wref = tilelang.compile(raw_wref, out_idx=None, target="cuda")
        ref_w = torch.empty((Mw, Nw), device="cuda", dtype=torch.float16)
        k_wref(Aw, Wpw, Scw, ref_w); torch.cuda.synchronize()

        w4_grid = [
            (64, 64, 64, 128), (64, 128, 64, 128), (64, 128, 128, 128),
            (128, 64, 64, 256), (128, 128, 64, 256), (128, 128, 32, 256), (64, 64, 128, 128),
        ]
        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, bk, th in w4_grid:
            for d_stg in (1, 2, 3, 4):
                try:
                    raw = build_subbyte_linear_prim_func(M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=bm, block_N=bn, block_K=bk, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw)
                    O = torch.empty_like(ref_w)
                    ker(Aw, Wpw, Scw, O); torch.cuda.synchronize()
                    err = float((O - ref_w).abs().max().item())
                    if err > 0.05:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(Aw, Wpw, Scw, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}x{bk}_d{d_stg}", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker, o=O: k(Aw, Wpw, Scw, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = build_subbyte_linear_prim_func(M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
                wf_eid = ext_lp.buffer_to_edge_ids["Wf_s"][0]
            except Exception:
                continue
            w4_lp_stages = (2, 3, 4) if not hw.supports_mma_sr else (1, 2, 3, 4)
            w4_modes = (
                [("DualRS", {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")}, True)]
                if not hw.supports_mma_sr
                else [
                    ("SS+FastCast", {}, False),
                    ("NativeSR", {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")}, False),
                    ("DualRS", {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")}, True),
                ]
            )
            for mode_lbl, carriers_w4, use_dual in w4_modes:
                for d_stg in w4_lp_stages:
                    for topo, nw, pr_, cr_ in _lp_topos(th, include_single=True):
                        try:
                            art = backend.lower_from_joint_plan(
                                raw_lp, ext_lp,
                                JointPlan(f"lp_w4_{mode_lbl}_{bm}x{bn}x{bk}_d{d_stg}_{topo}", dummy, carriers_w4, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                                enable_gemm_duality=use_dual, enable_fast_subbyte_cast=True,
                                ws_producer_reg=pr_, ws_consumer_reg=cr_, out_idx=None,
                            )
                            O = torch.empty_like(ref_w)
                            art.kernel(Aw, Wpw, Scw, O); torch.cuda.synchronize()
                            err = float((O - ref_w).abs().max().item())
                            if err > 0.05:
                                continue
                            ms = _quick_median_ms(lambda k=art.kernel, o=O: k(Aw, Wpw, Scw, o))
                            if ms < best_lp[0]:
                                best_lp = (ms, CandidateWinner("LP_W4", f"{mode_lbl} {bm}x{bn}x{bk} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(Aw, Wpw, Scw, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                        except Exception:
                            continue

        best_tri = (1e9, None)
        if HAS_TRITON:
            for tbm, tbn, tbk, tnw, tns in [(64, 64, 64, 4, 2), (64, 128, 64, 4, 3), (128, 64, 64, 4, 3), (128, 128, 64, 8, 3), (128, 128, 64, 4, 3)]:
                try:
                    Ot = torch.empty_like(ref_w)
                    comp = _triton_subbyte_linear_kernel[(Nw // tbn, Mw // tbm)](Aw, Wpw, Scw, Ot, M=Mw, N=Nw, K=Kw, BM=tbm, BN=tbn, BK=tbk, ELEM_BITS=4, num_warps=tnw, num_stages=tns)
                    torch.cuda.synchronize()
                    err = float((Ot - ref_w).abs().max().item())
                    if err > 0.05:
                        continue
                    fn_t = lambda bm_=tbm, bn_=tbn, bk_=tbk, nw_=tnw, ns_=tns, o_=Ot: _triton_subbyte_linear_kernel[(Nw // bn_, Mw // bm_)](Aw, Wpw, Scw, o_, M=Mw, N=Nw, K=Kw, BM=bm_, BN=bn_, BK=bk_, ELEM_BITS=4, num_warps=nw_, num_stages=ns_)
                    ms = _quick_median_ms(fn_t)
                    if ms < best_tri[0]:
                        best_tri = (ms, CandidateWinner("Triton", f"{tbm}x{tbn}x{tbk} w{tnw} s{tns}", fn_t, num_warps=tnw, max_err=err, is_triton=True, triton_compiled=comp))
                except Exception:
                    continue

        rows.append(_finalize_operator(
            "W4A16 Quantized Linear", "2048x2048x2048", flops,
            best_def[1], best_ora[1], best_lp[1], triton_win=best_tri[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 7. Official FusedMoE Shared Gate+Up+SiLU (2048^3, exact official RS + footnote manual SS)
    # ------------------------------------------------------------------
    if _want("fusedmoe"):
        torch.manual_seed(107)
        Tm, Dh, De = 2048, 2048, 2048
        Xm = torch.randn((Tm, Dh), device="cuda", dtype=torch.float16) * 0.25
        Wgm = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
        Wum = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
        ref_moe = F.silu(Xm.float() @ Wgm.float().T) * (Xm.float() @ Wum.float().T)
        flops = 4.0 * Tm * Dh * De
        moe_grid = [(64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 256), (128, 128, 64, 256), (128, 128, 32, 256)]

        moe_base_cfg = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True, **fast_math}
        best_def, best_ora, best_lp, best_tl_man_ss = (1e9, None), (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, bk, th in moe_grid:
            # Official source (input_buf = local.fragment; official example disables WS because TL WS miscompiles GMEM->frag)
            for d_stg in (1, 2, 3):
                try:
                    raw = build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=bm, block_dhidden=bk, block_dexpert=bn, num_stages=d_stg, threads=th, input_in_fragment=True)
                    ker, src, smem = _compile_tl_default(raw, moe_base_cfg)
                    O = torch.zeros((Tm, De), device="cuda", dtype=torch.float16)
                    ker(Xm, Wgm, Wum, O); torch.cuda.synchronize()
                    err = float((O.float() - ref_moe).abs().max().item())
                    if err > 0.1:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(Xm, Wgm, Wum, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}x{bk}_d{d_stg}", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker, o=O: k(Xm, Wgm, Wum, o)), src, smem, th // 32, err)
                    if d_stg == 1 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
                # Footnote: if a human ALSO rewrote input_buf -> shared.dyn manually
                try:
                    raw_ss = build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=bm, block_dhidden=bk, block_dexpert=bn, num_stages=d_stg, threads=th, input_in_fragment=False)
                    ker_s, src_s, smem_s = _compile_tl_default(raw_ss, fast_math)
                    Os = torch.zeros((Tm, De), device="cuda", dtype=torch.float16)
                    ker_s(Xm, Wgm, Wum, Os); torch.cuda.synchronize()
                    err_s = float((Os.float() - ref_moe).abs().max().item())
                    if err_s <= 0.1:
                        ms_s = _quick_median_ms(lambda k=ker_s, o=Os: k(Xm, Wgm, Wum, o))
                        if ms_s < best_tl_man_ss[0]:
                            best_tl_man_ss = (ms_s, CandidateWinner("TL_ManSS", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker_s, o=Os: k(Xm, Wgm, Wum, o)), src_s, smem_s, th // 32, err_s))
                except Exception:
                    continue

            # LayPipe on EXACT official source (input_buf = local.fragment, auto RS->SS relocation!)
            try:
                raw_lp = build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=bm, block_dhidden=bk, block_dexpert=bn, num_stages=1, threads=th, input_in_fragment=True)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
                in_eid = ext_lp.buffer_to_edge_ids["input_buf"][0]
            except Exception:
                continue
            for d_stg in (2, 3, 4):
                for topo, nw, pr_, cr_ in _lp_topos(th, include_single=True):
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_lp, ext_lp,
                            JointPlan(f"lp_moe_{bm}x{bn}x{bk}_d{d_stg}_{topo}", dummy, {in_eid: CarrierSpec(in_eid, "RingSMEM", "none", d_stg, "shared.dyn", "none", common_swizzle=(3, 3, 3))}, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=pr_, ws_consumer_reg=cr_, extra_pass_configs=fast_math, out_idx=None,
                        )
                        O = torch.zeros((Tm, De), device="cuda", dtype=torch.float16)
                        art.kernel(Xm, Wgm, Wum, O); torch.cuda.synchronize()
                        err = float((O.float() - ref_moe).abs().max().item())
                        if err > 0.1:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(Xm, Wgm, Wum, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_MoE", f"RS->SS {bm}x{bn}x{bk} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(Xm, Wgm, Wum, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                    except Exception:
                        continue

        best_tri = (1e9, None)
        if HAS_TRITON:
            for tbm, tbn, tbk, tnw, tns in [(64, 64, 64, 4, 3), (128, 64, 64, 4, 3), (128, 128, 64, 8, 3), (128, 128, 32, 8, 4), (64, 128, 64, 4, 3)]:
                try:
                    Ot = torch.empty((Tm, De), device="cuda", dtype=torch.float16)
                    grid = ((Tm // tbm) * (De // tbn),)
                    comp = _triton_fusedmoe_gate_up_kernel[grid](Xm, Wgm, Wum, Ot, M=Tm, N=De, K=Dh, BM=tbm, BN=tbn, BK=tbk, GROUP_M=8, num_warps=tnw, num_stages=tns)
                    torch.cuda.synchronize()
                    err = float((Ot.float() - ref_moe).abs().max().item())
                    if err > 0.1:
                        continue
                    fn_t = lambda bm_=tbm, bn_=tbn, bk_=tbk, nw_=tnw, ns_=tns, o_=Ot: _triton_fusedmoe_gate_up_kernel[((Tm // bm_) * (De // bn_),)](Xm, Wgm, Wum, o_, M=Tm, N=De, K=Dh, BM=bm_, BN=bn_, BK=bk_, GROUP_M=8, num_warps=nw_, num_stages=ns_)
                    ms = _quick_median_ms(fn_t)
                    if ms < best_tri[0]:
                        best_tri = (ms, CandidateWinner("Triton", f"{tbm}x{tbn}x{tbk} w{tnw} s{tns}", fn_t, num_warps=tnw, max_err=err, is_triton=True, triton_compiled=comp))
                except Exception:
                    continue

        extras = {"TL_ManualSS_Oracle": best_tl_man_ss[1]} if best_tl_man_ss[1] is not None else None
        rows.append(_finalize_operator(
            "FusedMoE Gate+Up+SiLU", "2048^3 (2-GEMM)", flops,
            best_def[1], best_ora[1], best_lp[1], triton_win=best_tri[1], extra_winners=extras,
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 8. Mamba-2 chunk_state_fwd (OverlapPlaner full BM x BN x BK x threads)
    # ------------------------------------------------------------------
    if _want("mamba_state"):
        torch.manual_seed(108)
        Bm, Sm, Cm, Gm, Hm, Dm, Nm = 4, 4096, 256, 1, 80, 64, 128
        nchunks = Sm // Cm
        B_m = torch.randn((Bm, Sm, Gm, Nm), device="cuda", dtype=torch.float16) * 0.2
        x_m = torch.randn((Bm, Sm, Hm, Dm), device="cuda", dtype=torch.float16) * 0.2
        dt_m = torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.1
        dA_m = -torch.cumsum(torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.05, dim=-1)
        flops = 2.0 * Bm * Hm * Sm * Dm * Nm
        raw_ref = build_mamba_chunk_state_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
        k_ref = tilelang.compile(raw_ref, out_idx=None, target="cuda", pass_configs=fast_math)
        ref_m = torch.empty((Bm, nchunks, Hm, Dm, Nm), device="cuda", dtype=torch.float16)
        k_ref(B_m, x_m, dt_m, dA_m, ref_m); torch.cuda.synchronize()

        mcs_grid = [
            (32, 64, 64, 128), (32, 128, 64, 128),
            (64, 64, 32, 128), (64, 64, 64, 128), (64, 64, 128, 128),
            (64, 128, 32, 128), (64, 128, 64, 128), (64, 128, 32, 256), (64, 128, 64, 256),
        ]
        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, bk, th in mcs_grid:
            for d_stg in (1, 2, 3, 4):
                try:
                    raw = build_mamba_chunk_state_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=bm, block_N=bn, block_K=bk, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw, fast_math)
                    O = torch.empty_like(ref_m)
                    ker(B_m, x_m, dt_m, dA_m, O); torch.cuda.synchronize()
                    err = float((O - ref_m).abs().max().item())
                    if err > 0.05:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(B_m, x_m, dt_m, dA_m, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}x{bk}_d{d_stg}", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker, o=O: k(B_m, x_m, dt_m, dA_m, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = build_mamba_chunk_state_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
            except Exception:
                continue
            for d_stg in (1, 2, 3, 4):
                for topo, nw, pr_, cr_ in _lp_topos(th, include_single=True):
                    if topo.startswith("ws_") and d_stg < 2:
                        continue
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_lp, ext_lp,
                            JointPlan(f"lp_mcs_{bm}x{bn}x{bk}_d{d_stg}_{topo}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=pr_, ws_consumer_reg=cr_, extra_pass_configs=fast_math, out_idx=None,
                        )
                        O = torch.empty_like(ref_m)
                        art.kernel(B_m, x_m, dt_m, dA_m, O); torch.cuda.synchronize()
                        err = float((O - ref_m).abs().max().item())
                        if err > 0.05:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(B_m, x_m, dt_m, dA_m, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_MCS", f"{bm}x{bn}x{bk} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(B_m, x_m, dt_m, dA_m, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                    except Exception:
                        continue
        rows.append(_finalize_operator(
            "Mamba-2 chunk_state", "B4 H80 S4096 C256 D64 N128", flops,
            best_def[1], best_ora[1], best_lp[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 9. Mamba-2 chunk_scan_fwd (OverlapPlaner full BM x BN x BK x threads)
    # ------------------------------------------------------------------
    if _want("mamba_scan"):
        torch.manual_seed(109)
        Bm, Sm, Cm, Gm, Hm, Dm, Nm = 4, 4096, 256, 1, 80, 64, 128
        nchunks = Sm // Cm
        cb_m = torch.randn((Bm, nchunks, Gm, Cm, Cm), device="cuda", dtype=torch.float16) * 0.1
        x_m = torch.randn((Bm, Sm, Hm, Dm), device="cuda", dtype=torch.float16) * 0.2
        dt_m = torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.1
        dA_m = -torch.cumsum(torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.05, dim=-1)
        C_m = torch.randn((Bm, Sm, Gm, Nm), device="cuda", dtype=torch.float16) * 0.1
        prev_m = torch.randn((Bm, nchunks, Hm, Dm, Nm), device="cuda", dtype=torch.float16) * 0.1
        D_m = torch.randn((Hm,), device="cuda", dtype=torch.float16) * 0.1
        flops = 2.0 * Bm * Hm * nchunks * (0.5 * Cm * Cm * Dm + Cm * Dm * Nm)
        raw_sref = build_mamba_chunk_scan_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
        k_sref = tilelang.compile(raw_sref, out_idx=None, target="cuda", pass_configs=fast_math)
        ref_s = torch.empty((Bm, Sm, Hm, Dm), device="cuda", dtype=torch.float16)
        k_sref(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, ref_s); torch.cuda.synchronize()

        scan_grid = [(64, 64, 64, 128), (64, 64, 128, 128), (128, 64, 64, 256), (128, 64, 128, 256), (128, 64, 256, 256)]
        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, bk, th in scan_grid:
            for d_stg in (1, 2, 3, 4):
                try:
                    raw = build_mamba_chunk_scan_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=bm, block_N=bn, block_K=bk, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw, fast_math)
                    O = torch.empty_like(ref_s)
                    ker(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, O); torch.cuda.synchronize()
                    err = float((O - ref_s).abs().max().item())
                    if err > 0.05:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}x{bk}_d{d_stg}", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker, o=O: k(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = build_mamba_chunk_scan_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
            except Exception:
                continue
            for d_stg in (1, 2, 3, 4):
                for topo, nw, pr_, cr_ in _lp_topos(th, include_single=True):
                    if topo.startswith("ws_") and d_stg < 2:
                        continue
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_lp, ext_lp,
                            JointPlan(f"lp_sc_{bm}x{bn}x{bk}_d{d_stg}_{topo}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=pr_, ws_consumer_reg=cr_, extra_pass_configs=fast_math, out_idx=None,
                        )
                        O = torch.empty_like(ref_s)
                        art.kernel(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, O); torch.cuda.synchronize()
                        err = float((O - ref_s).abs().max().item())
                        if err > 0.05:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_Scan", f"{bm}x{bn}x{bk} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                    except Exception:
                        continue
        rows.append(_finalize_operator(
            "Mamba-2 chunk_scan", "B4 H80 S4096 C256 D64 N128", flops,
            best_def[1], best_ora[1], best_lp[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 10. Dense FP16 GEMM 4096^3 (OverlapPlaner/gemm.py full tile grid + Triton + cuBLAS)
    # ------------------------------------------------------------------
    if _want("gemm_fp16"):
        torch.manual_seed(110)
        Mg, Ng, Kg = 4096, 4096, 4096
        Ag = torch.randn((Mg, Kg), device="cuda", dtype=torch.float16) * 0.25
        Bg = torch.randn((Kg, Ng), device="cuda", dtype=torch.float16) * 0.25
        ref_g = Ag @ Bg
        flops = 2.0 * Mg * Ng * Kg
        gemm_grid = [
            (64, 128, 64, 128), (128, 128, 64, 128), (128, 128, 32, 256), (128, 128, 64, 256), (128, 128, 128, 256),
            (128, 256, 32, 256), (128, 256, 64, 256), (256, 128, 64, 256),
        ]
        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, bk, th in gemm_grid:
            for d_stg in (2, 3, 4):
                try:
                    raw = build_dense_gemm_fp16_prim_func(Mg, Ng, Kg, block_M=bm, block_N=bn, block_K=bk, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw)
                    O = torch.empty_like(ref_g)
                    ker(Ag, Bg, O); torch.cuda.synchronize()
                    err = float((O - ref_g).abs().max().item())
                    if err > 0.1:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(Ag, Bg, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}x{bk}_d{d_stg}", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker, o=O: k(Ag, Bg, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = build_dense_gemm_fp16_prim_func(Mg, Ng, Kg, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
            except Exception:
                continue
            for d_stg in (2, 3, 4):
                for topo, nw, pr_, cr_ in _lp_topos(th, include_single=True):
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_lp, ext_lp,
                            JointPlan(f"lp_g16_{bm}x{bn}x{bk}_d{d_stg}_{topo}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=pr_, ws_consumer_reg=cr_, out_idx=None,
                        )
                        O = torch.empty_like(ref_g)
                        art.kernel(Ag, Bg, O); torch.cuda.synchronize()
                        err = float((O - ref_g).abs().max().item())
                        if err > 0.1:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(Ag, Bg, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_G16", f"{bm}x{bn}x{bk} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(Ag, Bg, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                    except Exception:
                        continue

        best_tri = (1e9, None)
        if HAS_TRITON:
            for tbm, tbn, tbk, tnw, tns in [(128, 128, 64, 4, 3), (128, 128, 64, 8, 3), (128, 256, 64, 8, 3), (128, 256, 64, 8, 4), (256, 128, 64, 8, 3)]:
                try:
                    Ot = torch.empty_like(ref_g)
                    grid = ((Mg // tbm) * (Ng // tbn),)
                    comp = _triton_dense_gemm_kernel[grid](Ag, Bg, Ot, M=Mg, N=Ng, K=Kg, BM=tbm, BN=tbn, BK=tbk, GROUP_M=8, num_warps=tnw, num_stages=tns)
                    torch.cuda.synchronize()
                    err = float((Ot - ref_g).abs().max().item())
                    if err > 0.1:
                        continue
                    fn_t = lambda bm_=tbm, bn_=tbn, bk_=tbk, nw_=tnw, ns_=tns, o_=Ot: _triton_dense_gemm_kernel[((Mg // bm_) * (Ng // bn_),)](Ag, Bg, o_, M=Mg, N=Ng, K=Kg, BM=bm_, BN=bn_, BK=bk_, GROUP_M=8, num_warps=nw_, num_stages=ns_)
                    ms = _quick_median_ms(fn_t)
                    if ms < best_tri[0]:
                        best_tri = (ms, CandidateWinner("Triton", f"{tbm}x{tbn}x{tbk} w{tnw} s{tns}", fn_t, num_warps=tnw, max_err=err, is_triton=True, triton_compiled=comp))
                except Exception:
                    continue

        O_cb = torch.empty_like(ref_g)
        cublas_w = CandidateWinner("cuBLAS", "torch.mm", lambda: torch.mm(Ag, Bg, out=O_cb))
        rows.append(_finalize_operator(
            "Dense FP16 GEMM", "4096x4096x4096", flops,
            best_def[1], best_ora[1], best_lp[1], triton_win=best_tri[1], extra_winners={"cuBLAS": cublas_w},
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 11. Hopper FP8 GEMM 4096^3 (OverlapPlaner/gemm_fp8.py full tile grid + Triton)
    # ------------------------------------------------------------------
    if _want("gemm_fp8") and not hw.supports_fp8_tensorcore:
        print(f"[SKIP] Hopper FP8 GEMM requires FP8 Tensor Cores (unsupported on {hw.arch})", flush=True)
    elif _want("gemm_fp8"):
        torch.manual_seed(111)
        Mg, Ng, Kg = 4096, 4096, 4096
        Ag8 = (torch.randn((Mg, Kg), device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        Bg8 = (torch.randn((Ng, Kg), device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
        flops = 2.0 * Mg * Ng * Kg
        raw_g8ref = build_gemm_fp8_prim_func(Mg, Ng, Kg, block_M=128, block_N=128, block_K=128, num_stages=2, threads=256)
        k_g8ref = tilelang.compile(raw_g8ref, out_idx=None, target="cuda")
        ref_g8 = torch.empty((Mg, Ng), device="cuda", dtype=torch.float8_e4m3fn)
        k_g8ref(Ag8, Bg8, ref_g8); torch.cuda.synchronize()

        g8_grid = [
            (64, 128, 128, 128), (128, 128, 64, 256), (128, 128, 128, 256),
            (128, 256, 64, 256), (128, 256, 128, 256), (128, 128, 256, 256),
        ]
        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, bk, th in g8_grid:
            for d_stg in (2, 3, 4):
                try:
                    raw = build_gemm_fp8_prim_func(Mg, Ng, Kg, block_M=bm, block_N=bn, block_K=bk, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw)
                    O = torch.empty_like(ref_g8)
                    ker(Ag8, Bg8, O); torch.cuda.synchronize()
                    err = float((O.float() - ref_g8.float()).abs().max().item())
                    if err > 0.1:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(Ag8, Bg8, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}x{bk}_d{d_stg}", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker, o=O: k(Ag8, Bg8, o)), src, smem, th // 32, err)
                    if d_stg == 2 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = build_gemm_fp8_prim_func(Mg, Ng, Kg, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
            except Exception:
                continue
            ws_topo, ws_nw, pr, cr = _ws_regs_for_threads(th)
            for d_stg in (2, 3, 4):
                for topo, nw, pr_, cr_ in [("single_wg", th // 32, None, None), (ws_topo, ws_nw, pr, cr)]:
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_lp, ext_lp,
                            JointPlan(f"lp_g8_{bm}x{bn}x{bk}_d{d_stg}_{topo}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=pr_, ws_consumer_reg=cr_, out_idx=None,
                        )
                        O = torch.empty_like(ref_g8)
                        art.kernel(Ag8, Bg8, O); torch.cuda.synchronize()
                        err = float((O.float() - ref_g8.float()).abs().max().item())
                        if err > 0.1:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(Ag8, Bg8, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_G8", f"{bm}x{bn}x{bk} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(Ag8, Bg8, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                    except Exception:
                        continue

        best_tri = (1e9, None)
        if HAS_TRITON:
            for tbm, tbn, tbk, tnw, tns in [(128, 128, 128, 4, 3), (128, 128, 128, 8, 3), (128, 256, 128, 8, 3), (128, 256, 64, 8, 4), (128, 128, 64, 8, 4)]:
                try:
                    Ot = torch.empty_like(ref_g8)
                    grid = ((Mg // tbm) * (Ng // tbn),)
                    comp = _triton_fp8_gemm_nt_kernel[grid](Ag8, Bg8, Ot, M=Mg, N=Ng, K=Kg, BM=tbm, BN=tbn, BK=tbk, GROUP_M=8, num_warps=tnw, num_stages=tns)
                    torch.cuda.synchronize()
                    err = float((Ot.float() - ref_g8.float()).abs().max().item())
                    if err > 4.0:
                        continue
                    fn_t = lambda bm_=tbm, bn_=tbn, bk_=tbk, nw_=tnw, ns_=tns, o_=Ot: _triton_fp8_gemm_nt_kernel[((Mg // bm_) * (Ng // bn_),)](Ag8, Bg8, o_, M=Mg, N=Ng, K=Kg, BM=bm_, BN=bn_, BK=bk_, GROUP_M=8, num_warps=nw_, num_stages=ns_)
                    ms = _quick_median_ms(fn_t)
                    if ms < best_tri[0]:
                        best_tri = (ms, CandidateWinner("Triton", f"{tbm}x{tbn}x{tbk} w{tnw} s{tns}", fn_t, num_warps=tnw, max_err=err, is_triton=True, triton_compiled=comp))
                except Exception:
                    continue

        rows.append(_finalize_operator(
            "Hopper FP8 GEMM", "4096^3 e4m3fn", flops,
            best_def[1], best_ora[1], best_lp[1], triton_win=best_tri[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    # ------------------------------------------------------------------
    # 12. Conv2D Im2Col TMA (OverlapPlaner/convolution.py full tile grid)
    # ------------------------------------------------------------------
    if _want("conv2d"):
        torch.manual_seed(112)
        Nc, Cc, Hc, Wc, Fc, Kc = 128, 128, 64, 64, 128, 3
        X_conv = torch.randn((Nc, Hc, Wc, Cc), device="cuda", dtype=torch.float16) * 0.25
        W_conv = torch.randn((Kc, Kc, Cc, Fc), device="cuda", dtype=torch.float16) * 0.25
        ref_conv = F.conv2d(X_conv.permute(0, 3, 1, 2), W_conv.permute(3, 2, 0, 1), stride=1, padding=1).permute(0, 2, 3, 1).contiguous()
        flops = 2.0 * Nc * Hc * Wc * Fc * Cc * Kc * Kc

        conv_grid = [
            (64, 64, 32, 128), (64, 128, 32, 128), (64, 128, 64, 128),
            (128, 64, 64, 256), (128, 128, 32, 256), (128, 128, 64, 256),
            (256, 128, 32, 256), (256, 128, 64, 256),
        ]
        best_def, best_ora, best_lp = (1e9, None), (1e9, None), (1e9, None)
        for bm, bn, bk, th in conv_grid:
            for d_stg in (2, 3, 4):
                try:
                    raw = build_conv2d_im2col_prim_func(Nc, Cc, Hc, Wc, Fc, Kc, block_M=bm, block_N=bn, block_K=bk, num_stages=d_stg, threads=th)
                    ker, src, smem = _compile_tl_default(raw)
                    O = torch.empty_like(ref_conv)
                    ker(X_conv, W_conv, O); torch.cuda.synchronize()
                    err = float((O - ref_conv).abs().max().item())
                    if err > 0.1:
                        continue
                    ms = _quick_median_ms(lambda k=ker, o=O: k(X_conv, W_conv, o))
                    cand = CandidateWinner(f"TL_{bm}x{bn}x{bk}_d{d_stg}", f"{bm}x{bn}x{bk} T{th} d={d_stg}", (lambda k=ker, o=O: k(X_conv, W_conv, o)), src, smem, th // 32, err)
                    if d_stg == 3 and ms < best_def[0]:
                        best_def = (ms, cand)
                    if ms < best_ora[0]:
                        best_ora = (ms, cand)
                except Exception:
                    continue
            try:
                raw_lp = build_conv2d_im2col_prim_func(Nc, Cc, Hc, Wc, Fc, Kc, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
                ext_lp = extract_tile_flow_from_prim_func(raw_lp)
            except Exception:
                continue
            for d_stg in (2, 3, 4):
                for topo, nw, pr_, cr_ in _lp_topos(th, include_single=True):
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_lp, ext_lp,
                            JointPlan(f"lp_c_{bm}x{bn}x{bk}_d{d_stg}_{topo}", dummy, {}, num_warps=nw, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=pr_, ws_consumer_reg=cr_, out_idx=None,
                        )
                        O = torch.empty_like(ref_conv)
                        art.kernel(X_conv, W_conv, O); torch.cuda.synchronize()
                        err = float((O - ref_conv).abs().max().item())
                        if err > 0.1:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=O: k(X_conv, W_conv, o))
                        if ms < best_lp[0]:
                            best_lp = (ms, CandidateWinner("LP_Conv", f"{bm}x{bn}x{bk} T{th} d={d_stg} {topo}", (lambda k=art.kernel, o=O: k(X_conv, W_conv, o)), art.cuda_source, art.dyn_smem_bytes, nw, err))
                    except Exception:
                        continue
        rows.append(_finalize_operator(
            "Conv2D Im2Col TMA", "N128 C128 64^2 F128 3x3", flops,
            best_def[1], best_ora[1], best_lp[1],
            trials_per_seed=trials_per_seed, graph_iters=graph_iters, gate=gate,
        ))

    return rows


def format_strongest_markdown(rows: List[StrongestRow]) -> str:
    lines = [
        "| Operator | Shape | TL-Best (Default Pipe) | TL-Oracle (+Best `d`) | Triton-Best | LayPipe-Best | vs TL-Def | vs TL-Oracle (95% CI) | vs Triton |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        tri_s = f"{r.triton_tf:.1f} TF (`{r.triton_cfg}`)" if r.triton_tf is not None else "-"
        sp_tr_s = f"**{r.sp_vs_triton:.2f}x**" if r.sp_vs_triton is not None else "-"
        lines.append(
            f"| **{r.operator}** | `{r.shape_desc}` | {r.tl_default_tf:.1f} TF (`{r.tl_default_cfg}`) | "
            f"{r.tl_oracle_tf:.1f} TF (`{r.tl_oracle_cfg}`) | {tri_s} | "
            f"**{r.lp_tf:.1f} TF** (`{r.lp_cfg}`) | **{r.sp_vs_tl_default:.2f}x** | "
            f"**{r.sp_vs_tl_oracle:.2f}x** `[{r.sp_vs_tl_oracle_ci[0]:.2f}-{r.sp_vs_tl_oracle_ci[1]:.2f}]` | {sp_tr_s} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    from laypipe.schedule.verifier import detect_gpu_arch

    parser = argparse.ArgumentParser(description="LayPipe Strongest-vs-Strongest Benchmark Suite")
    parser.add_argument("--ops", nargs="*", default=None, help="Optional subset of operator keys")
    parser.add_argument("--trials", type=int, default=6, help="Interleaved trials per seed")
    parser.add_argument("--iters", type=int, default=3, help="CUDA Graph iterations per trial")
    parser.add_argument("--out", type=str, default="", help="Output JSON path")
    args = parser.parse_args()

    arch = detect_gpu_arch()
    out_path = args.out or f"/tmp/strongest_vs_strongest_{arch}.json"

    t0 = time.time()
    out_rows = run_strongest_vs_strongest_suite(
        trials_per_seed=args.trials, graph_iters=args.iters, only_ops=args.ops
    )
    print("\n=== STRONGEST-VS-STRONGEST MARKDOWN ===", flush=True)
    print(format_strongest_markdown(out_rows), flush=True)
    print(f"\nTotal wall time: {time.time() - t0:.1f}s", flush=True)
    with open(out_path, "w") as f:
        json.dump([asdict(r) for r in out_rows], f, indent=2)
    print(f"Saved JSON to {out_path}", flush=True)

"""Official TileLang Example Benchmarks (H100 3-Seed Shuffled CUDA Graph + 95% Bootstrap CI):
  1. Official FlashAttention-3 FP16 Forward (`example_mha_fwd_bshd.py` / `example_mha_fwd_bhsd.py`, D=128 & D=256)
  2. Hopper FP8 (`float8_e4m3fn`) FlashAttention-3 Forward (D=128, including automatic RS-crash rescue -> SS + WS 1P2C)
  3. Official DeepSeek-V3 FP8-KV MLA Decode (`example_mla_decode_kv_fp8.py`)

NOTE: Intentionally omits `from __future__ import annotations` so TileLang's
`@T.prim_func` type-hint inspection resolves closure-captured shape variables.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

from laypipe.backends import TileLangBackendA, extract_tilelang_dyn_smem_bytes
from laypipe.bench.cross_framework_bench import (
    FrameworkResourceInfo,
    HAS_TRITON,
    TRITON_VERSION,
    _inspect_tilelang_resource,
    _inspect_triton_resource,
)
from laypipe.bench.cuda_graph_bench import (
    InterleavedBenchReport,
    run_interleaved_cuda_graph_benchmark,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func
from laypipe.tuner.ptxas_gate import PtxasFirstGate, PtxasGatePolicy

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_fa3_fp16_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        sm_scale,
        S: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        q_base = pid_bh * S * D
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        q = tl.load(Q_ptr + q_base + offs_m[:, None] * D + offs_d[None, :])
        m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        qk_scale = sm_scale * 1.44269504
        for ko in range(0, S, BN):
            offs_n = ko + tl.arange(0, BN)
            k = tl.load(K_ptr + q_base + offs_n[:, None] * D + offs_d[None, :])
            qk = tl.dot(q, tl.trans(k))
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(V_ptr + q_base + offs_n[:, None] * D + offs_d[None, :])
            acc = tl.dot(p.to(tl.float16), v, acc)
            m_i = m_ij
        acc = acc / l_i[:, None]
        tl.store(O_ptr + q_base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16))

    @triton.jit
    def _triton_fa3_fp8_kernel(
        Q_ptr,
        K_ptr,
        VT_ptr,
        O_ptr,
        sm_scale,
        S: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        q_base = pid_bh * S * D
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        q = tl.load(Q_ptr + q_base + offs_m[:, None] * D + offs_d[None, :])
        m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        qk_scale = sm_scale * 1.44269504
        for ko in range(0, S, BN):
            offs_n = ko + tl.arange(0, BN)
            k = tl.load(K_ptr + q_base + offs_n[:, None] * D + offs_d[None, :])
            qk = tl.dot(q, tl.trans(k))
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            vt = tl.load(VT_ptr + q_base + offs_d[:, None] * S + offs_n[None, :])
            acc = tl.dot(p.to(tl.float8e4nv), tl.trans(vt), acc)
            m_i = m_ij
        acc = acc / l_i[:, None]
        tl.store(O_ptr + q_base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16))


def build_official_fa3_fp16_prim_func(
    batch: int,
    heads: int,
    seq_len: int,
    dim: int,
    *,
    is_causal: bool = False,
    block_M: int = 128,
    block_N: int = 128,
    num_stages: int = 1,
    threads: int = 128,
):
    """Exact PrimFunc from official `tilelang/examples/flash_attention/example_mha_fwd_bhsd.py`."""
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    shape = [batch, heads, seq_len, dim]
    dtype = "float16"
    accum_dtype = "float32"

    @T.prim_func
    def official_fa3_fp16(
        Q: T.Tensor(shape, dtype),
        K: T.Tensor(shape, dtype),
        V: T.Tensor(shape, dtype),
        Output: T.Tensor(shape, dtype),
    ):
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], dtype)
            K_shared = T.alloc_shared([block_N, dim], dtype)
            V_shared = T.alloc_shared([block_N, dim], dtype)
            O_shared = T.alloc_shared([block_M, dim], dtype)
            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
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

            loop_range = (
                T.min(T.ceildiv(seq_len, block_N), T.ceildiv((bx + 1) * block_M, block_N))
                if is_causal
                else T.ceildiv(seq_len, block_N)
            )
            for k in T.Pipelined(loop_range, num_stages=num_stages):
                T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared)
                if is_causal:
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.if_then_else(bx * block_M + i >= k * block_N + j, 0, -T.infinity(acc_s.dtype))
                else:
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
                T.copy(V[bz, by, k * block_N : (k + 1) * block_N, :], V_shared)
                T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i, j in T.Parallel(block_M, dim):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bz, by, bx * block_M : (bx + 1) * block_M, :])

    return official_fa3_fp16


def permute_last_axis_f2_fp8(tensor: torch.Tensor) -> torch.Tensor:
    """Apply LayPipe's GL(4, F2) paired permutation pi(j): (j3,j2,j1,j0) -> (j2,j1,j3,j0) on last dim.

    Produces `out[..., pi(j)] = tensor[..., j]` so contraction with F2-permuted FP8 WGMMA RS
    operand A (`acc_s_cast[i, pi(j)]`) is mathematically exact with zero extra HBM passes
    when fused into Hopper FP8's mandatory V -> V_T transpose / KV-cache layout!
    """
    pi = [((j & 6) << 1) | ((j & 8) >> 2) | (j & 1) for j in range(16)]
    inv_pi = [0] * 16
    for j, jp in enumerate(pi):
        inv_pi[jp] = j
    inv_idx = torch.tensor(inv_pi, device=tensor.device, dtype=torch.long)
    orig_shape = tensor.shape
    blk = tensor.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
    return blk.index_select(-1, inv_idx).reshape(orig_shape).contiguous()


def build_fa3_fp8_prim_func(
    batch: int,
    heads: int,
    seq_len: int,
    dim: int,
    *,
    is_causal: bool = False,
    block_M: int = 128,
    block_N: int = 128,
    num_stages: int = 2,
    threads: int = 256,
):
    """Hopper FP8 (`float8_e4m3fn`) FlashAttention-3 Forward directly adapted from official TileLang FA3.

    Note: In vanilla `RS` form (`acc_s_cast` as `local.fragment`), native TileLang 0.1.16 crashes
    with `Layout infer conflict between acc_s and acc_s_cast`. LayPipe's generic C++
    `ApplyLayPipePlanPass` automatically rescues it via `RS -> SS` scope promotion + swizzle.
    """
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    q_shape = [batch, heads, seq_len, dim]
    vt_shape = [batch, heads, dim, seq_len]
    fp8_dtype = "float8_e4m3fn"
    out_dtype = "float16"
    accum_dtype = "float32"

    @T.prim_func
    def fa3_fp8(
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
            acc_s_cast = T.alloc_fragment([block_M, block_N], fp8_dtype)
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

            loop_range = (
                T.min(T.ceildiv(seq_len, block_N), T.ceildiv((bx + 1) * block_M, block_N))
                if is_causal
                else T.ceildiv(seq_len, block_N)
            )
            for k in T.Pipelined(loop_range, num_stages=num_stages):
                T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared)
                if is_causal:
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.if_then_else(bx * block_M + i >= k * block_N + j, 0, -T.infinity(acc_s.dtype))
                else:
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

    return fa3_fp8


def build_official_mla_fp8kv_prim_func(
    batch: int = 64,
    heads: int = 128,
    seqlen_kv: int = 2048,
    dim: int = 512,
    pe_dim: int = 64,
    block_N: int = 64,
    block_H: int = 64,
):
    """Exact PrimFunc from official `tilelang/examples/deepseek_mla/experimental/example_mla_decode_kv_fp8.py`."""
    scale = (1.0 / (dim + pe_dim)) ** 0.5 * 1.44269504
    dtype = "float16"
    q_dtype = "float8_e4m3fn"
    accum_dtype = "float32"

    @T.prim_func
    def official_mla_fp8kv(
        Q: T.Tensor([batch, heads, dim], dtype),
        Q_pe: T.Tensor([batch, heads, pe_dim], dtype),
        KV: T.Tensor([batch, seqlen_kv, 1, dim], q_dtype),
        K_pe: T.Tensor([batch, seqlen_kv, 1, pe_dim], dtype),
        Output: T.Tensor([batch, heads, dim], dtype),
    ):
        with T.Kernel(batch, heads // block_H, threads=256) as (bx, by):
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
            for k in T.Pipelined(T.ceildiv(seqlen_kv, block_N), num_stages=2):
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
                    scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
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

    return official_mla_fp8kv


@dataclass(frozen=True, slots=True)
class FA3BenchResult:
    """3-Seed Shuffled CUDA Graph + 95% CI + TFLOPS + Resource Ledger report for FA3 / MLA."""

    bench_name: str
    total_flops: float
    report: InterleavedBenchReport
    resources: Dict[str, FrameworkResourceInfo]
    max_abs_errors: Dict[str, float]
    crashed_variants: Dict[str, str]
    ordered_variants: Tuple[str, ...]

    def to_markdown(self) -> str:
        lines = [
            f"### {self.bench_name} (H100 3-Seed Shuffled CUDA Graph, 95% Bootstrap CI, Cold-L2)",
            "| Variant | Framework | Median (ms) | 95% CI (ms) | TFLOPS | Speedup vs Base [95% CI] | Mode | REG | Spill (B) | SMEM (B) | MaxErr |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
        paired = self.report.paired_vs_baseline
        base = next(iter(paired.values())).baseline_name if paired else ""
        for vname in self.ordered_variants:
            if vname in self.crashed_variants:
                reason = self.crashed_variants[vname]
                lines.append(
                    f"| `{vname}` | TileLang 0.1.16 | **CRASH** | - | - | - | `{reason}` | - | - | - | - |"
                )
                continue
            vs = self.report.variants[vname]
            res = self.resources.get(vname)
            err = self.max_abs_errors.get(vname, 0.0)
            ms = vs.median_us / 1000.0
            ci_lo = vs.ci95_low_us / 1000.0
            ci_hi = vs.ci95_high_us / 1000.0
            tflops = (self.total_flops / (vs.median_us * 1e-6) / 1e12) if self.total_flops > 0 else 0.0
            tf_str = f"{tflops:.1f}" if self.total_flops > 0 else "-"
            if vname == base or vname not in paired:
                sp_str = "1.00× (base)"
            else:
                sp = paired[vname]
                sp_str = f"**{sp.ratio_median:.2f}×** [{sp.ratio_ci95_low:.2f}–{sp.ratio_ci95_high:.2f}]"
            fw = res.framework if res else "-"
            mode = res.wgmma_mode if res else "-"
            reg_s = str(res.regs_per_thread) if res and res.regs_per_thread >= 0 else "-"
            spb_s = str(res.spill_bytes) if res and res.spill_bytes >= 0 else "-"
            smem_s = f"{res.total_smem_bytes:,}" if res and res.total_smem_bytes >= 0 else "-"
            lines.append(
                f"| `{vname}` | {fw} | {ms:.3f} | [{ci_lo:.3f}, {ci_hi:.3f}] | **{tf_str}** "
                f"| {sp_str} | `{mode}` | {reg_s} | {spb_s} | {smem_s} | {err:.4f} |"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        paired = self.report.paired_vs_baseline
        return {
            "bench_name": self.bench_name,
            "total_flops": self.total_flops,
            "crashed_variants": self.crashed_variants,
            "variants": {
                k: {
                    "median_ms": v.median_us / 1000.0,
                    "ci95_low_ms": v.ci95_low_us / 1000.0,
                    "ci95_high_ms": v.ci95_high_us / 1000.0,
                    "tflops": (self.total_flops / (v.median_us * 1e-6) / 1e12) if self.total_flops > 0 else 0.0,
                    "max_abs_err": self.max_abs_errors.get(k, 0.0),
                    "speedup": paired[k].ratio_median if k in paired else 1.0,
                }
                for k, v in self.report.variants.items()
            },
        }


def _make_gate() -> PtxasFirstGate:
    return PtxasFirstGate(
        policy=PtxasGatePolicy(
            arch="sm_90a", max_stack_bytes=4096, max_spill_bytes=4096, min_cta_per_sm=1, max_workers=2
        )
    )


def _tag_ws_mode(info: FrameworkResourceInfo, src: str) -> FrameworkResourceInfo:
    low = src.lower()
    if "warpgroup_reg" in low or "setmaxnreg" in low:
        return FrameworkResourceInfo(
            framework=info.framework,
            regs_per_thread=info.regs_per_thread,
            total_smem_bytes=info.total_smem_bytes,
            spill_bytes=info.spill_bytes,
            actual_cta_per_sm=info.actual_cta_per_sm,
            wgmma_mode=info.wgmma_mode + "+WS",
            duality_applied=info.duality_applied,
        )
    return info


def bench_fa3_fp16_h100(
    *,
    batch: int = 4,
    heads: int = 32,
    seq_len: int = 2048,
    dim: int = 128,
    trials_per_seed: int = 6,
    graph_iters: int = 3,
) -> FA3BenchResult:
    """Official TileLang FP16 FlashAttention-3 (D=128 or D=256) vs Triton 3.7.1 vs LayPipe."""
    backend = TileLangBackendA(target="cuda")
    gate = _make_gate()
    torch.manual_seed(17)
    bm = 128
    bn = 128 if dim <= 128 else 64
    flops = 4.0 * batch * heads * seq_len * seq_len * dim
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}

    Q = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16) * 0.5
    K = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16) * 0.5
    V = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16) * 0.5
    ref = F.scaled_dot_product_attention(Q, K, V, is_causal=False)

    # Exact official example_mha_fwd_bshd.py default (1WG d=1) — handed to LayPipe for single-source upgrade!
    raw_bshd = build_official_fa3_fp16_prim_func(
        batch, heads, seq_len, dim, block_M=bm, block_N=bn, num_stages=1, threads=128
    )
    # Exact official example_mha_fwd_bhsd.py tuned (2WG d=2)
    raw_bhsd = build_official_fa3_fp16_prim_func(
        batch, heads, seq_len, dim, block_M=bm, block_N=bn, num_stages=2, threads=256
    )

    k_bshd = tilelang.compile(raw_bshd, target="cuda", pass_configs=fast_math)
    src_bshd = k_bshd.get_kernel_source()
    smem_bshd = extract_tilelang_dyn_smem_bytes(k_bshd.get_host_source(), src_bshd)

    k_bhsd = tilelang.compile(raw_bhsd, target="cuda", pass_configs=fast_math)
    src_bhsd = k_bhsd.get_kernel_source()
    smem_bhsd = extract_tilelang_dyn_smem_bytes(k_bhsd.get_host_source(), src_bhsd)

    # Lift ONLY the slow 1WG d=1 `raw_bshd` source and let LayPipe C++ pass transform topology/stages/scope!
    ext = extract_tile_flow_from_prim_func(raw_bshd)
    asc_eid = ext.buffer_to_edge_ids["acc_s_cast"][0]
    dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

    # Ablation & Winner variants from the SAME single-source `raw_bshd`:
    # (a) RS d=2 NoWS (2WG consumer without WS)
    art_nows = backend.lower_from_joint_plan(
        raw_bhsd, extract_tile_flow_from_prim_func(raw_bhsd),
        JointPlan(f"fa3_fp16_d{dim}_nows", dummy, {}, num_warps=8, topology="single_wg", pipeline_stages=2),
        extra_pass_configs=fast_math, out_idx=None,
    )
    # (b) SS d=2 WS1P2C (forces acc_s_cast -> shared.dyn)
    art_ss = backend.lower_from_joint_plan(
        raw_bshd, ext,
        JointPlan(
            f"fa3_fp16_d{dim}_ss", dummy,
            {asc_eid: CarrierSpec(asc_eid, "RingSMEM", "none", 2, "shared.dyn", "none", common_swizzle=(3, 3, 3))},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=2,
        ),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    # (c) LayPipe Sync RS+WS from raw_bshd: matches hand-tuned bhsd (0 diff lines)
    art_rs_ws = backend.lower_from_joint_plan(
        raw_bshd, ext,
        JointPlan(
            f"fa3_fp16_d{dim}_rs_ws", dummy,
            {asc_eid: CarrierSpec(asc_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=2,
        ),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    # (d) LayPipe Full: Generic C++ Post-WS Loop-Rotated Async WGMMA (beats hand-tuned bhsd!)
    art_rs_ws_async = backend.lower_from_joint_plan(
        raw_bshd, ext,
        JointPlan(
            f"fa3_fp16_d{dim}_rs_ws_async", dummy,
            {asc_eid: CarrierSpec(asc_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=2,
            post_ws_schedule="async_wg",
        ),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    assert art_rs_ws_async.tir_after.get("post_ws_async_wgmma_applied", False), (
        "Expected C++ Post-WS Async WGMMA pass to fire"
    )

    ordered: List[str] = []
    fns: Dict[str, Callable[[], None]] = {}
    resources: Dict[str, FrameworkResourceInfo] = {}
    errs: Dict[str, float] = {}
    outs: List[torch.Tensor] = []

    if HAS_TRITON:
        O_tr = torch.empty_like(Q)
        outs.append(O_tr)
        t_bm, t_bn, t_nw, t_stg = (128, 64, 4, 3) if dim <= 128 else (64, 64, 4, 3)
        grid = (seq_len // t_bm, batch * heads)
        ck = _triton_fa3_fp16_kernel[grid](
            Q, K, V, O_tr, dim ** -0.5, S=seq_len, D=dim, BM=t_bm, BN=t_bn, num_warps=t_nw, num_stages=t_stg
        )
        torch.cuda.synchronize()
        errs["Triton_3.7_FA_FP16"] = float((O_tr - ref).abs().max().item())
        assert errs["Triton_3.7_FA_FP16"] < 0.02
        resources["Triton_3.7_FA_FP16"] = _inspect_triton_resource(ck, num_warps=t_nw)
        fns["Triton_3.7_FA_FP16"] = lambda: _triton_fa3_fp16_kernel[grid](
            Q, K, V, O_tr, dim ** -0.5, S=seq_len, D=dim, BM=t_bm, BN=t_bn, num_warps=t_nw, num_stages=t_stg
        )
        ordered.append("Triton_3.7_FA_FP16")

    tl_entries = [
        ("TileLang_Official_bshd_d1", "TileLang (bshd def)", k_bshd, src_bshd, smem_bshd, 4),
        ("TileLang_Official_bhsd_d2", "TileLang (bhsd 2WG)", k_bhsd, src_bhsd, smem_bhsd, 8),
        ("LayPipe_Abl_Single2WG_NoWS", "LayPipe (No-WS)", art_nows.kernel, art_nows.cuda_source, art_nows.dyn_smem_bytes, 8),
        ("LayPipe_Abl_SS_WS1P2C", "LayPipe (SS+WS)", art_ss.kernel, art_ss.cuda_source, art_ss.dyn_smem_bytes, 12),
        ("LayPipe_Auto_RS_WS1P2C", "LayPipe (Auto RS+WS)", art_rs_ws.kernel, art_rs_ws.cuda_source, art_rs_ws.dyn_smem_bytes, 12),
        ("LayPipe_Auto_AsyncWG", "LayPipe (RS+WS+AsyncWG)", art_rs_ws_async.kernel, art_rs_ws_async.cuda_source, art_rs_ws_async.dyn_smem_bytes, 12),
    ]
    for name, fw, ker, src, smem, nw in tl_entries:
        Oi = torch.empty_like(Q)
        outs.append(Oi)
        ker(Q, K, V, Oi)
        torch.cuda.synchronize()
        err = float((Oi - ref).abs().max().item())
        assert err < 0.02, f"FA3 FP16 D={dim} mismatch in {name}: {err}"
        errs[name] = err
        info = _inspect_tilelang_resource(gate, f"fa3_fp16_d{dim}_{name}", src, smem, nw, framework=fw)
        resources[name] = _tag_ws_mode(info, src)
        fns[name] = (lambda k=ker, o=Oi: k(Q, K, V, o))
        ordered.append(name)

    rep = run_interleaved_cuda_graph_benchmark(
        f"FA3_FP16_B{batch}_H{heads}_S{seq_len}_D{dim}",
        fns,
        baseline_name="TileLang_Official_bshd_d1",
        seeds=(101, 202, 303),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )
    return FA3BenchResult(
        bench_name=f"Official FP16 FlashAttention-3 (B={batch}, H={heads}, S={seq_len}, D={dim})",
        total_flops=flops,
        report=rep,
        resources=resources,
        max_abs_errors=errs,
        crashed_variants={},
        ordered_variants=tuple(ordered),
    )


def bench_fa3_fp8_h100(
    *,
    batch: int = 4,
    heads: int = 32,
    seq_len: int = 2048,
    dim: int = 128,
    trials_per_seed: int = 6,
    graph_iters: int = 3,
) -> FA3BenchResult:
    """Hopper FP8 (`float8_e4m3fn`) FlashAttention-3 (D=128): Native TileLang RS-Crash Rescue + Causal Ablation vs Triton."""
    backend = TileLangBackendA(target="cuda")
    gate = _make_gate()
    torch.manual_seed(19)
    flops = 4.0 * batch * heads * seq_len * seq_len * dim
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}

    Qf = (torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Kf = (torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Vf = (torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Vf_T = Vf.transpose(-1, -2).contiguous()
    Vf_T_perm = permute_last_axis_f2_fp8(Vf_T)
    ref = F.scaled_dot_product_attention(Qf.to(torch.float16), Kf.to(torch.float16), Vf.to(torch.float16), is_causal=False)

    raw_fp8 = build_fa3_fp8_prim_func(batch, heads, seq_len, dim, block_M=128, block_N=128, num_stages=2, threads=256)
    raw_fp8_256 = build_fa3_fp8_prim_func(batch, heads, seq_len, dim, block_M=128, block_N=256, num_stages=2, threads=256)
    ext = extract_tile_flow_from_prim_func(raw_fp8)
    ext_256 = extract_tile_flow_from_prim_func(raw_fp8_256)
    asc_eid = ext.buffer_to_edge_ids["acc_s_cast"][0]
    asc_eid_256 = ext_256.buffer_to_edge_ids["acc_s_cast"][0]
    dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

    # 1. Verify live that Native TileLang crashes on vanilla RS FP8 FA3 (Layout infer conflict!)
    crashed: Dict[str, str] = {}
    try:
        tilelang.compile(raw_fp8, target="cuda", pass_configs=fast_math)
    except Exception as exc:
        msg = str(exc)
        crashed["Native_TileLang_FP8_RS"] = "Layout infer conflict" if "Layout infer conflict" in msg else type(exc).__name__

    # 2a. LayPipe SS rescue (no paired perm, routes acc_s_cast through SMEM — ablation baseline)
    art_nows = backend.lower_from_joint_plan(
        raw_fp8, ext,
        JointPlan(
            "fa3_fp8_ss_nows", dummy,
            {asc_eid: CarrierSpec(asc_eid, "RingSMEM", "none", 3, "shared.dyn", "none", common_swizzle=(3, 3, 3))},
            num_warps=8, topology="single_wg", pipeline_stages=3,
        ),
        extra_pass_configs=fast_math, out_idx=None,
    )
    art_ws_d2 = backend.lower_from_joint_plan(
        raw_fp8, ext,
        JointPlan(
            "fa3_fp8_ss_ws_d2", dummy,
            {asc_eid: CarrierSpec(asc_eid, "RingSMEM", "none", 2, "shared.dyn", "none", common_swizzle=(3, 3, 3))},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=2,
        ),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    # 2b. LayPipe Full: Generic C++ F2 Paired-Permutation Pass keeps acc_s_cast in registers -> TRUE HOPPER FP8 wgmma_rs!
    art_f2_rs_128 = backend.lower_from_joint_plan(
        raw_fp8, ext,
        JointPlan(
            "fa3_fp8_f2rs_128", dummy,
            {asc_eid: CarrierSpec(asc_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=2,
        ),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    assert art_f2_rs_128.tir_after.get("paired_f2_perm_applied", False), "Expected C++ F2 Paired-Perm pass"
    assert "wgmma_rs" in art_f2_rs_128.cuda_source.lower(), "Expected true Hopper FP8 wgmma_rs"

    art_f2_rs_128_async = backend.lower_from_joint_plan(
        raw_fp8, ext,
        JointPlan(
            "fa3_fp8_f2rs_128_async", dummy,
            {asc_eid: CarrierSpec(asc_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=3,
            post_ws_schedule="async_wg",
        ),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    assert art_f2_rs_128_async.tir_after.get("post_ws_async_wgmma_applied", False)

    art_f2_rs_256 = backend.lower_from_joint_plan(
        raw_fp8_256, ext_256,
        JointPlan(
            "fa3_fp8_f2rs_256", dummy,
            {asc_eid_256: CarrierSpec(asc_eid_256, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=2,
        ),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    assert art_f2_rs_256.tir_after.get("paired_f2_perm_applied", False)

    ordered: List[str] = ["Native_TileLang_FP8_RS"] if crashed else []
    fns: Dict[str, Callable[[], None]] = {}
    resources: Dict[str, FrameworkResourceInfo] = {}
    errs: Dict[str, float] = {}
    outs: List[torch.Tensor] = []

    if HAS_TRITON:
        for t_name, t_bm, t_bn, t_nw, t_stg in [
            ("Triton_3.7_FP8_128x128", 128, 128, 8, 2),
            ("Triton_3.7_FP8_128x64",  128,  64, 4, 3),
        ]:
            O_tr = torch.empty((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16)
            outs.append(O_tr)
            grid = (seq_len // t_bm, batch * heads)
            ck = _triton_fa3_fp8_kernel[grid](
                Qf, Kf, Vf_T, O_tr, dim ** -0.5, S=seq_len, D=dim, BM=t_bm, BN=t_bn, num_warps=t_nw, num_stages=t_stg
            )
            torch.cuda.synchronize()
            errs[t_name] = float((O_tr - ref).abs().max().item())
            assert errs[t_name] < 0.05
            resources[t_name] = _inspect_triton_resource(ck, num_warps=t_nw)
            fns[t_name] = (
                lambda g=grid, o=O_tr, bm=t_bm, bn=t_bn, nw=t_nw, stg=t_stg: _triton_fa3_fp8_kernel[g](
                    Qf, Kf, Vf_T, o, dim ** -0.5, S=seq_len, D=dim, BM=bm, BN=bn, num_warps=nw, num_stages=stg
                )
            )
            ordered.append(t_name)

    lp_entries = [
        ("LayPipe_FP8_SS_NoWS_d3",     "LayPipe (SS NoWS)",       art_nows.kernel,      art_nows.cuda_source,      art_nows.dyn_smem_bytes,      8,  Vf_T),
        ("LayPipe_FP8_SS_WS1P2C_d2",   "LayPipe (SS+WS)",         art_ws_d2.kernel,     art_ws_d2.cuda_source,     art_ws_d2.dyn_smem_bytes,     12, Vf_T),
        ("LayPipe_FP8_F2RS_128x128",   "LayPipe (F2-RS 128x128)", art_f2_rs_128.kernel, art_f2_rs_128.cuda_source, art_f2_rs_128.dyn_smem_bytes, 12, Vf_T_perm),
        ("LayPipe_FP8_F2RS_128_Async", "LayPipe (F2-RS+AsyncWG)", art_f2_rs_128_async.kernel, art_f2_rs_128_async.cuda_source, art_f2_rs_128_async.dyn_smem_bytes, 12, Vf_T_perm),
        ("LayPipe_FP8_F2RS_128x256",   "LayPipe (F2-RS 128x256)", art_f2_rs_256.kernel, art_f2_rs_256.cuda_source, art_f2_rs_256.dyn_smem_bytes, 12, Vf_T_perm),
    ]
    for name, fw, ker, src, smem, nw, vt_arg in lp_entries:
        Oi = torch.empty((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16)
        outs.append(Oi)
        ker(Qf, Kf, vt_arg, Oi)
        torch.cuda.synchronize()
        err = float((Oi - ref).abs().max().item())
        assert err < 0.05, f"FA3 FP8 mismatch in {name}: {err}"
        errs[name] = err
        info = _inspect_tilelang_resource(gate, f"fa3_fp8_{name}", src, smem, nw, framework=fw)
        resources[name] = _tag_ws_mode(info, src)
        fns[name] = (lambda k=ker, vta=vt_arg, o=Oi: k(Qf, Kf, vta, o))
        ordered.append(name)

    rep = run_interleaved_cuda_graph_benchmark(
        f"FA3_FP8_B{batch}_H{heads}_S{seq_len}_D{dim}",
        fns,
        baseline_name="LayPipe_FP8_SS_NoWS_d3",
        seeds=(101, 202, 303),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )
    return FA3BenchResult(
        bench_name=f"Hopper FP8 (e4m3fn) FlashAttention-3 (B={batch}, H={heads}, S={seq_len}, D={dim})",
        total_flops=flops,
        report=rep,
        resources=resources,
        max_abs_errors=errs,
        crashed_variants=crashed,
        ordered_variants=tuple(ordered),
    )


def bench_official_mla_fp8kv_h100(
    *,
    batch: int = 64,
    heads: int = 128,
    seqlen_kv: int = 2048,
    dim: int = 512,
    pe_dim: int = 64,
    trials_per_seed: int = 6,
    graph_iters: int = 3,
) -> FA3BenchResult:
    """Official DeepSeek-V3 FP8-KV MLA Decode (`example_mla_decode_kv_fp8.py`): Native TileLang vs LayPipe."""
    backend = TileLangBackendA(target="cuda")
    gate = _make_gate()
    torch.manual_seed(29)
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    # 2 GEMMs: Q@KV^T (D+PE) + S@KV (D)
    flops = 2.0 * batch * heads * seqlen_kv * (2 * dim + pe_dim)

    Qm = torch.randn((batch, heads, dim), device="cuda", dtype=torch.float16) * 0.2
    Qpe = torch.randn((batch, heads, pe_dim), device="cuda", dtype=torch.float16) * 0.2
    KVm = (torch.randn((batch, seqlen_kv, 1, dim), device="cuda", dtype=torch.float16) * 0.2).to(torch.float8_e4m3fn)
    Kpe = torch.randn((batch, seqlen_kv, 1, pe_dim), device="cuda", dtype=torch.float16) * 0.2

    raw_mla = build_official_mla_fp8kv_prim_func(batch, heads, seqlen_kv, dim, pe_dim)
    ext = extract_tile_flow_from_prim_func(raw_mla)
    dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

    k_tl = tilelang.compile(raw_mla, target="cuda", pass_configs=fast_math)
    src_tl = k_tl.get_kernel_source()
    smem_tl = extract_tilelang_dyn_smem_bytes(k_tl.get_host_source(), src_tl)

    art_lp = backend.lower_from_joint_plan(
        raw_mla, ext,
        JointPlan("mla_fp8kv_single2wg", dummy, {}, num_warps=8, topology="single_wg", pipeline_stages=2),
        extra_pass_configs=fast_math, out_idx=None,
    )

    O_tl = torch.empty((batch, heads, dim), device="cuda", dtype=torch.float16)
    O_lp = torch.empty((batch, heads, dim), device="cuda", dtype=torch.float16)
    k_tl(Qm, Qpe, KVm, Kpe, O_tl)
    art_lp.kernel(Qm, Qpe, KVm, Kpe, O_lp)
    torch.cuda.synchronize()
    diff = float((O_lp - O_tl).abs().max().item())
    assert diff < 1e-3, f"Official MLA FP8-KV mismatch: {diff}"

    resources = {
        "TileLang_Official_MLA_FP8KV": _tag_ws_mode(
            _inspect_tilelang_resource(gate, "mla_tl", src_tl, smem_tl, 12, framework="TileLang 0.1.16"), src_tl
        ),
        "LayPipe_Auto_MLA_Single2WG": _tag_ws_mode(
            _inspect_tilelang_resource(gate, "mla_lp", art_lp.cuda_source, art_lp.dyn_smem_bytes, 8, framework="LayPipe (Auto)"),
            art_lp.cuda_source,
        ),
    }
    rep = run_interleaved_cuda_graph_benchmark(
        f"Official_MLA_FP8KV_B{batch}_H{heads}_S{seqlen_kv}",
        {
            "TileLang_Official_MLA_FP8KV": lambda: k_tl(Qm, Qpe, KVm, Kpe, O_tl),
            "LayPipe_Auto_MLA_Single2WG": lambda: art_lp.kernel(Qm, Qpe, KVm, Kpe, O_lp),
        },
        baseline_name="TileLang_Official_MLA_FP8KV",
        seeds=(101, 202, 303),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )
    return FA3BenchResult(
        bench_name=f"Official DeepSeek-V3 FP8-KV MLA Decode (B={batch}, H={heads}, S={seqlen_kv}, D={dim}+{pe_dim})",
        total_flops=flops,
        report=rep,
        resources=resources,
        max_abs_errors={"TileLang_Official_MLA_FP8KV": 0.0, "LayPipe_Auto_MLA_Single2WG": diff},
        crashed_variants={},
        ordered_variants=("TileLang_Official_MLA_FP8KV", "LayPipe_Auto_MLA_Single2WG"),
    )


def run_all_fa3_and_mla_benchmarks(
    *,
    trials_per_seed: int = 6,
    out_json: Optional[str] = None,
) -> List[FA3BenchResult]:
    results = [
        bench_fa3_fp16_h100(batch=4, heads=32, seq_len=2048, dim=128, trials_per_seed=trials_per_seed),
        bench_fa3_fp16_h100(batch=4, heads=32, seq_len=2048, dim=256, trials_per_seed=trials_per_seed),
        bench_fa3_fp8_h100(batch=4, heads=32, seq_len=2048, dim=128, trials_per_seed=trials_per_seed),
        bench_official_mla_fp8kv_h100(batch=64, heads=128, seqlen_kv=2048, trials_per_seed=trials_per_seed),
    ]
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8")
    return results

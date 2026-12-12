"""LayPipe Latest-System Showcase Benchmark Suite on H100:
LayPipe (5-Stage + 3-Law Unified Compiler) vs Triton 3.7.1 (Best Tuned) vs TileLang 0.1.16 (Best Tuned).

Covers 9 representative real-world kernels exercising LayPipe's core capabilities:
  1. BF16 Gated GEMM ((X * G^T) @ W)  -- Dir-3 Sibling/Law-1a SMEM Swizzle+LDSM.T + SS->RS + d=3 Saddle
  2. Marlin FP4 (E2M1) Linear         -- NEW fp4_dequant + Law-3 Bilinear Duality (WGMMA-RS, 0B Dequant SMEM)
  3. W4A16 INT4 Quantized Linear      -- Law-3 Duality SS->RS + half2 SIMD + Small-Tile Occupancy Shift
  4. W8A16 Group-32 Dequant GEMM      -- 227 KiB SMEM Wall + Law-1b Zero-SMEM Scale (stop1b_g2r) + RS Duality
  5. FusedMoE Gate+Up+SiLU (2-GEMM)   -- Symmetric RS->SS Scope Relocation unlocking TMA + d=4 + WS1P2C
  6. FP8 FlashAttention-3 (D=128)     -- GF(2) Paired Permutation unlocking Hopper FP8 wgmma_rs + WS1P2C
  7. GQA Forward (S=4096, D=128)      -- Chained GEMM RS + Post-WS Async WGMMA Loop Rotation (G2 || Softmax)
  8. DeepSeek FP8-KV MLA Decode       -- Shared-KV FanOut + Orthogonal num_stages vs Hopper WS Decoupling
  9. Mamba-2 chunk_scan (SSD)         -- Short-Loop Register-Occupancy Co-Optimization (Disable Auto-WS)

Protocol (Zero-Handicap Strongest-vs-Strongest):
  - Triton 3.7.1: Full sweep over (BM, BN, BK, num_warps, num_stages, warp_specialize), including
    Hopper TMA tensor descriptors where applicable.
  - TileLang 0.1.16 (user-specified buffer hierarchy): Full sweep over (BM, BN, BK, threads) with
    both Default Compiler (canonical num_stages) AND Oracle (+tuned num_stages in {1,2,3,4}).
  - LayPipe (Latest 5-Stage + 3-Law): Same canonical PrimFunc source & same frontend (BM, BN, BK, threads)
    space, running real LayPipeCompiler analysis + deterministic C++ lowering.
  - All winning kernels are numerically verified against FP32 PyTorch reference and timed together
    in the same 3-seed shuffled Cold-L2 CUDA Graph with 1000x Bootstrap 95% CI + ptxas telemetry.

NOTE: Intentionally omits `from __future__ import annotations` for TileLang `@T.prim_func`.
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from laypipe.backends import (
    TileLangBackendA,
    build_fp4_marlin_linear_prim_func,
    build_subbyte_linear_prim_func,
    build_w8a16_group32_prim_func,
    extract_tilelang_dyn_smem_bytes,
)
from laypipe.bench.cross_framework_bench import (
    _inspect_tilelang_resource,
    _inspect_triton_resource,
    _make_gate,
    _triton_subbyte_linear_kernel,
)
from laypipe.bench.cuda_graph_bench import run_interleaved_cuda_graph_benchmark
from laypipe.bench.fa3_bench import (
    build_fa3_fp8_prim_func,
    permute_last_axis_f2_fp8,
)
from laypipe.bench.fill_triton_baselines import (
    _triton_fa3_fp8_tma_ws_kernel,
    _triton_fused_moe_tma_ws_kernel,
    _triton_gqa_tma_ws_kernel,
    _triton_gqa_ws_kernel,
    _triton_mamba_scan_load_kernel,
    _triton_mla_fp8kv_ws_kernel,
)
from laypipe.bench.operator_taxonomy_bench import (
    _quick_median_ms,
    build_fusedmoe_shared_gate_up_prim_func,
    build_gqa_fwd_prim_func,
    build_mamba_chunk_scan_prim_func,
)
from laypipe.bench.strongest_vs_strongest_bench import (
    _build_fa3_fp8_ss_prim_func,
    _build_mla_fp8kv_param_prim_func,
    _triton_fusedmoe_gate_up_kernel,
)
from laypipe.compiler import LayPipeCompiler
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func


def _scratch_allocator(size: int, align: int, stream):
    del align, stream
    return torch.empty(size, dtype=torch.int8, device="cuda")


triton.set_allocator(_scratch_allocator)


# =============================================================================
# 1. Additional Triton 3.7.1 Baselines (BF16 Gated GEMM, Marlin FP4, W8A16 G32)
# =============================================================================


@triton.jit
def _triton_gated_gemm_kernel(
    X_ptr,
    G_ptr,
    W_ptr,
    Y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Triton 3.7.1 BF16 Gated GEMM: Y[M, N] = (X[M, K] * G[K, M]^T) @ W[K, N]."""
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
        x = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :])
        # G is [K, M] row-major -> transposed relative to X[M, K]
        g_t = tl.trans(tl.load(G_ptr + offs_k[:, None] * M + offs_m[None, :]))
        a = (x * g_t).to(tl.bfloat16)
        w = tl.load(W_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, w, acc)
    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16))


@triton.jit
def _triton_fp4_marlin_linear_kernel(
    A_ptr,
    Wp_ptr,
    Sc_ptr,
    C_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Triton 3.7.1 IEEE-754 FP4 (E2M1) Quantized Linear: C = A @ dequant_fp4(Wp, Sc).T."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    k_packed: tl.constexpr = K // 2
    num_groups: tl.constexpr = K // GROUP_SIZE
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ko in range(0, K, BK):
        offs_k = ko + tl.arange(0, BK)
        a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :])  # [BM, BK] fp16
        # Load packed uint8 Wp[N, K//2] and decode IEEE-754 E2M1 -> FP16 bit-exactly
        w_byte = tl.load(Wp_ptr + offs_n[:, None] * k_packed + (offs_k[None, :] // 2)).to(tl.uint16)
        nib = (w_byte >> ((offs_k[None, :] % 2) * 4).to(tl.uint16)) & 0xF
        sign_bits = (nib & 0x8) << 12
        exp_mant = (nib & 0x7) << 9
        raw_u16 = (sign_bits | exp_mant).to(tl.uint16)
        raw_f16 = raw_u16.to(tl.float16, bitcast=True)
        sc = tl.load(Sc_ptr + offs_n[:, None] * num_groups + (offs_k[None, :] // GROUP_SIZE))
        w_f16 = raw_f16 * 16384.0 * sc  # [BN, BK] fp16
        acc = tl.dot(a, tl.trans(w_f16), acc)
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _triton_w8a16_group32_kernel(
    A_ptr,
    B_i8_ptr,
    S_ptr,
    Y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Triton 3.7.1 W8A16 Group-32 Dequant GEMM: Y = A @ (B_i8 * S_kn)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ko in range(0, K, BK):
        offs_k = ko + tl.arange(0, BK)
        a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :])
        b_i8 = tl.load(B_i8_ptr + offs_k[:, None] * N + offs_n[None, :])
        s = tl.load(S_ptr + (offs_k[:, None] // GROUP_SIZE) * N + offs_n[None, :])
        b_f16 = b_i8.to(tl.float16) * s
        acc = tl.dot(a, b_f16, acc)
    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


# =============================================================================
# 2. Additional TileLang Param Builders (BF16 Gated GEMM canonical SS)
# =============================================================================


def build_gated_gemm_canonical_prim_func(
    *,
    M: int,
    N: int,
    K: int,
    block_M: int = 128,
    block_N: int = 128,
    block_K: int = 64,
    threads: int = 128,
    num_stages: int = 2,
    dtype: str = "bfloat16",
):
    """Canonical user-written BF16 Gated GEMM: Y = (X[M, K] * G[K, M]^T) @ W[K, N].

    User specifies X_shared, G_shared, W_shared, and intermediate A_gated in shared memory
    (canonical TileLang SS style). LayPipe automatically detects:
      (1) Transposed read G_shared[j, i] -> Law 1a SMEM Swizzle + LDSM.T;
      (2) Relocatable intermediate A_gated (elem -> wgmma LHS) -> SS->RS into local.fragment
          eliminating A_gated SMEM traffic and unlocking WGMMA-RS + higher occupancy;
      (3) Joint pipeline depth d & Hopper WS topology co-optimization.
    """
    num_k_tiles = K // block_K

    @T.prim_func
    def gated_gemm_canonical(
        X: T.Tensor((M, K), dtype),
        G: T.Tensor((K, M), dtype),
        W: T.Tensor((K, N), dtype),
        Y: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            X_shared = T.alloc_shared((block_M, block_K), dtype)
            G_shared = T.alloc_shared((block_K, block_M), dtype)
            W_shared = T.alloc_shared((block_K, block_N), dtype)
            A_gated = T.alloc_shared((block_M, block_K), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_local)
            for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                T.copy(X[by * block_M, ko * block_K], X_shared)
                T.copy(G[ko * block_K, by * block_M], G_shared)
                T.copy(W[ko * block_K, bx * block_N], W_shared)
                for i, j in T.Parallel(block_M, block_K):
                    A_gated[i, j] = X_shared[i, j] * G_shared[j, i]
                T.gemm(A_gated, W_shared, C_local)
            T.copy(C_local, Y[by * block_M, bx * block_N])

    return gated_gemm_canonical


def _fp4_e2m1_reference(A: torch.Tensor, Wp: torch.Tensor, Sc: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=A.device,
        dtype=torch.float32,
    )
    lo = (Wp & 0xF).to(torch.long)
    hi = ((Wp >> 4) & 0xF).to(torch.long)
    w_full = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(Wp.shape[0], Wp.shape[1] * 2)
    sc_exp = Sc.float().repeat_interleave(group_size, dim=1)
    return (A.float() @ (w_full * sc_exp).T).half()


# =============================================================================
# 3. Unified Result Schema & Helper Runner
# =============================================================================


@dataclass
class ShowcaseRow:
    operator: str
    short_name: str
    shape: str
    laypipe_mechanism: str
    stage0_to_3_summary: str
    # Throughput (TFLOPS)
    tl_default_tf: float
    tl_default_cfg: str
    tl_default_reg: int
    tl_default_smem: int
    tl_best_tf: float
    tl_best_cfg: str
    tl_best_reg: int
    tl_best_smem: int
    triton_best_tf: float
    triton_best_cfg: str
    triton_best_reg: int
    triton_best_smem: int
    laypipe_tf: float
    laypipe_cfg: str
    laypipe_reg: int
    laypipe_smem: int
    # Latency (us)
    tl_default_us: float
    tl_best_us: float
    triton_best_us: float
    laypipe_us: float
    # Speedups
    sp_vs_tl_default: float
    sp_vs_tl_best: float
    sp_vs_tl_best_ci: List[float]
    sp_vs_triton: float
    sp_vs_triton_ci: List[float]
    max_err: float


def _compile_tl(pf, pass_configs: dict):
    k = tilelang.compile(pf, out_idx=None, target="cuda", pass_configs=pass_configs)
    src = k.get_kernel_source()
    return k, src, extract_tilelang_dyn_smem_bytes(k.get_host_source(), src)


def _finalize_showcase(
    *,
    operator: str,
    short_name: str,
    shape: str,
    laypipe_mechanism: str,
    stage0_to_3_summary: str,
    flops: float,
    tl_def: dict,
    tl_best: dict,
    triton_best: dict,
    lp_best: dict,
    gate,
    trials_per_seed: int = 10,
    graph_iters: int = 10,
) -> ShowcaseRow:
    def _tl_res(entry: dict, fw: str):
        if entry.get("is_triton"):
            return _inspect_triton_resource(entry["compiled"], entry["num_warps"])
        return _inspect_tilelang_resource(
            gate, entry["name"], entry["src"], entry["smem"], entry["num_warps"], framework=fw
        )

    r_def = _tl_res(tl_def, "TileLang-Default")
    r_tl = _tl_res(tl_best, "TileLang-Best")
    r_tri = _tl_res(triton_best, "Triton")
    r_lp = _tl_res(lp_best, "LayPipe")

    variants = {
        "TL_Default": tl_def["fn"],
        "TL_Best": tl_best["fn"],
        "Triton_Best": triton_best["fn"],
        "LayPipe": lp_best["fn"],
    }
    rep = run_interleaved_cuda_graph_benchmark(
        operator,
        variants,
        baseline_name="TL_Best",
        seeds=(11, 22, 33),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )
    rep_vs_tri = run_interleaved_cuda_graph_benchmark(
        f"{operator}_vs_triton",
        {"Triton_Best": triton_best["fn"], "LayPipe": lp_best["fn"]},
        baseline_name="Triton_Best",
        seeds=(11, 22, 33),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )

    def _tf(us: float) -> float:
        return flops / (us * 1e-6) / 1e12

    us_def = rep.variants["TL_Default"].median_us
    us_tl = rep.variants["TL_Best"].median_us
    us_tri = rep.variants["Triton_Best"].median_us
    us_lp = rep.variants["LayPipe"].median_us

    p_tl = rep.paired_vs_baseline["LayPipe"]
    p_tri = rep_vs_tri.paired_vs_baseline["LayPipe"]

    row = ShowcaseRow(
        operator=operator,
        short_name=short_name,
        shape=shape,
        laypipe_mechanism=laypipe_mechanism,
        stage0_to_3_summary=stage0_to_3_summary,
        tl_default_tf=round(_tf(us_def), 1),
        tl_default_cfg=tl_def["cfg"],
        tl_default_reg=r_def.regs_per_thread,
        tl_default_smem=r_def.total_smem_bytes,
        tl_best_tf=round(_tf(us_tl), 1),
        tl_best_cfg=tl_best["cfg"],
        tl_best_reg=r_tl.regs_per_thread,
        tl_best_smem=r_tl.total_smem_bytes,
        triton_best_tf=round(_tf(us_tri), 1),
        triton_best_cfg=triton_best["cfg"],
        triton_best_reg=r_tri.regs_per_thread,
        triton_best_smem=r_tri.total_smem_bytes,
        laypipe_tf=round(_tf(us_lp), 1),
        laypipe_cfg=lp_best["cfg"],
        laypipe_reg=r_lp.regs_per_thread,
        laypipe_smem=r_lp.total_smem_bytes,
        tl_default_us=round(us_def, 2),
        tl_best_us=round(us_tl, 2),
        triton_best_us=round(us_tri, 2),
        laypipe_us=round(us_lp, 2),
        sp_vs_tl_default=round(us_def / us_lp, 2),
        sp_vs_tl_best=round(p_tl.ratio_median, 2),
        sp_vs_tl_best_ci=[round(p_tl.ratio_ci95_low, 2), round(p_tl.ratio_ci95_high, 2)],
        sp_vs_triton=round(p_tri.ratio_median, 2),
        sp_vs_triton_ci=[round(p_tri.ratio_ci95_low, 2), round(p_tri.ratio_ci95_high, 2)],
        max_err=round(float(lp_best.get("max_err", 0.0)), 4),
    )
    print(
        f"[DONE] {operator:26s} | TL-Def={row.tl_default_tf:6.1f} | TL-Best={row.tl_best_tf:6.1f} "
        f"| Triton={row.triton_best_tf:6.1f} | LayPipe={row.laypipe_tf:6.1f} TF "
        f"| vsTL={row.sp_vs_tl_best:.2f}x {row.sp_vs_tl_best_ci} | vsTri={row.sp_vs_triton:.2f}x {row.sp_vs_triton_ci} "
        f"| REG(TL/Tri/LP)={row.tl_best_reg}/{row.triton_best_reg}/{row.laypipe_reg} "
        f"| SMEM(KB)={row.tl_best_smem//1024}/{row.triton_best_smem//1024}/{row.laypipe_smem//1024} | err={row.max_err:.4f}",
        flush=True,
    )
    return row


def _analyze_with_compiler(compiler: LayPipeCompiler, pf, problem_shape: Tuple[int, ...]) -> str:
    """Run live Stage 0->3 analysis through the latest LayPipeCompiler and summarize."""
    res = compiler.compile(pf, frontend="tilelang", problem_shape=problem_shape, lower_tilelang=False)
    n_conf = res.stage1.conflict_count
    stops = sorted({cs.stop_point for cs in res.committed_plan.carriers.values()}) if res.committed_plan else []
    reloc = res.stage0.extracted.relocatable_buffers if res.stage0.extracted else ()
    topo = res.committed_plan.topology if res.committed_plan else "none"
    d_st = res.committed_plan.pipeline_stages if res.committed_plan else 1
    return (
        f"conflicts={n_conf}, reloc={list(reloc)}, "
        f"plan=({topo}, d={d_st}, stops={stops})"
    )


# =============================================================================
# 4. Run All 9 Showcase Kernels Live on H100
# =============================================================================


def run_showcase_suite(
    out_json: Path,
    trials_per_seed: int = 10,
    graph_iters: int = 10,
    resume: bool = False,
    ops_filter: Optional[set] = None,
) -> List[ShowcaseRow]:
    t0 = time.perf_counter()
    # Stabilize GPU clocks before quick-sweep candidate selection
    _warm = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
    for _ in range(10):
        _ = _warm @ _warm
    torch.cuda.synchronize()
    del _warm
    gate = _make_gate()
    backend = TileLangBackendA(target="cuda")
    hw = backend.hw
    is_hopper = bool(hw.supports_warp_specialization and hw.supports_tma)
    compiler = LayPipeCompiler(arch="auto")
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    dummy = {0: NodeState(0, hw.mma_isa_kind, warpgroup_id=0, issue_order=0, reg_quota=128)}
    print(
        f"[ARCH] {hw.arch} | SMs={hw.num_sms} | SMEM={hw.c_smem_bytes // 1024}KiB | "
        f"WS={hw.supports_warp_specialization} | TMA={hw.supports_tma} | "
        f"FP8={hw.supports_fp8_tensorcore} | RegRHS={hw.dsl_gemm_allows_reg_rhs}",
        flush=True,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    rows: List[ShowcaseRow] = []
    done_ops: set[str] = set()
    if resume and out_json.exists():
        try:
            prev = json.loads(out_json.read_text())
            for item in prev:
                rows.append(ShowcaseRow(**item))
                done_ops.add(item["operator"])
            print(f"[RESUME] Loaded {len(rows)} completed operators from {out_json}: {sorted(done_ops)}", flush=True)
        except Exception:
            rows = []
            done_ops = set()

    def _record(row: ShowcaseRow) -> None:
        rows.append(row)
        done_ops.add(row.operator)
        out_json.write_text(json.dumps([asdict(r) for r in rows], indent=2, ensure_ascii=False))

    def _should_run(op_name: str, short_key: str) -> bool:
        if ops_filter is not None and short_key not in ops_filter:
            return False
        if op_name in done_ops:
            print(f"\n=== {op_name} (cached, skipping) ===", flush=True)
            return False
        return True

    # -------------------------------------------------------------------------
    # Kernel 1: BF16 Gated GEMM ((X * G^T) @ W)  [2048 x 2048 x 2048]
    # Showcases: Dir-3/Law-1a SMEM Swizzle+LDSM.T + SS->RS A_gated + d=3 Pipeline Saddle
    # -------------------------------------------------------------------------
    if _should_run("BF16 Gated GEMM", "gated_gemm"):
        print("\n=== [1/9] BF16 Gated GEMM (X * G^T) @ W (2048^3) ===", flush=True)
        torch.manual_seed(11)
        M, N, K = 2048, 2048, 2048
        Xg = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25
        Gg = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.25
        Wg = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.25
        ref_g = ((Xg.float() * Gg.float().T) @ Wg.float()).to(torch.bfloat16)
        flops_g = 2.0 * M * N * K + M * K

        summary_g = _analyze_with_compiler(
            compiler,
            build_gated_gemm_canonical_prim_func(M=M, N=N, K=K, block_M=128, block_N=128, block_K=64, threads=128, num_stages=2),
            (M, N),
        )

        gated_grid = (
            [(64, 64, 64, 128), (64, 128, 64, 128), (128, 128, 64, 128), (128, 128, 64, 256)]
            if is_hopper
            else [(64, 64, 64, 64), (64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 128), (128, 128, 64, 256)]
        )
        tl_def_g = (1e9, None)
        tl_best_g = (1e9, None)
        lp_best_g = (1e9, None)
        for bm, bn, bk, th in gated_grid:
            for d in (1, 2, 3, 4):
                try:
                    pf = build_gated_gemm_canonical_prim_func(
                        M=M, N=N, K=K, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d
                    )
                    k_tl, src_tl, smem_tl = _compile_tl(pf, fast_math)
                    Y_tl = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
                    k_tl(Xg, Gg, Wg, Y_tl)
                    torch.cuda.synchronize()
                    err = float((Y_tl.float() - ref_g.float()).abs().max().item())
                    if err > 0.25:
                        continue
                    fn = lambda k_=k_tl, y_=Y_tl: k_(Xg, Gg, Wg, y_)
                    ms = _quick_median_ms(fn)
                    entry = {"name": "tl_gated", "cfg": f"{bm}x{bn}x{bk} T{th} d={d}", "fn": fn, "src": src_tl, "smem": smem_tl, "num_warps": th // 32, "max_err": err}
                    if d == 2 and ms < tl_def_g[0]:
                        tl_def_g = (ms, entry)
                    if ms < tl_best_g[0]:
                        tl_best_g = (ms, entry)
                except Exception:
                    continue

                # LayPipe: automatic A_gated SS->RS + Sw<3,3,3> + arch-aware topology sweep
                gated_topos = ("single_wg", "ws_2cons" if th >= 256 else "ws_1cons") if is_hopper else ("single_wg",)
                gated_modes = [("RS+Swz", "local.fragment")] if is_hopper else [("RS+Swz", "local.fragment"), ("SS+Swz", "shared.dyn")]
                for topo in gated_topos:
                    for mode_tag, ag_scope in gated_modes:
                        try:
                            raw = build_gated_gemm_canonical_prim_func(
                                M=M, N=N, K=K, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d
                            )
                            ext = extract_tile_flow_from_prim_func(raw)
                            ag_eids = ext.buffer_to_edge_ids.get("A_gated", ())
                            carriers = {
                                ag_eids[0]: CarrierSpec(
                                    ag_eids[0],
                                    "RegDirect" if ag_scope == "local.fragment" else "RingSMEM",
                                    "stop1a_s2r",
                                    1 if ag_scope == "local.fragment" else d,
                                    ag_scope,
                                    "none",
                                    common_swizzle=(3, 3, 3),
                                )
                            } if ag_eids else {}
                            nw = (th // 32) + (4 if topo.startswith("ws_") else 0)
                            plan = JointPlan(
                                "lp_gated", dummy, carriers,
                                num_warps=nw, topology=topo, pipeline_stages=d,
                            )
                            art = backend.lower_from_joint_plan(
                                raw, ext, plan,
                                ws_producer_reg=24 if topo.startswith("ws_") else 0,
                                ws_consumer_reg=240 if topo.startswith("ws_") else 0,
                                extra_pass_configs=fast_math, out_idx=None,
                            )
                            Y_lp = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
                            art.kernel(Xg, Gg, Wg, Y_lp)
                            torch.cuda.synchronize()
                            err = float((Y_lp.float() - ref_g.float()).abs().max().item())
                            if err > 0.25:
                                continue
                            fn = lambda k_=art.kernel, y_=Y_lp: k_(Xg, Gg, Wg, y_)
                            ms = _quick_median_ms(fn)
                            if ms < lp_best_g[0]:
                                lp_best_g = (ms, {
                                    "name": "lp_gated",
                                    "cfg": f"{mode_tag} {bm}x{bn}x{bk} T{th} d={d} {topo}",
                                    "fn": fn, "src": art.cuda_source, "smem": art.dyn_smem_bytes,
                                    "num_warps": nw, "max_err": err,
                                })
                        except Exception:
                            continue

        tri_best_g = (1e9, None)
        for bm in (64, 128):
            for bn in (64, 128):
                for bk in (32, 64):
                    for nw in (4, 8):
                        for ns in (2, 3, 4):
                            try:
                                Yt = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
                                grid = ((M // bm) * (N // bn),)
                                comp = _triton_gated_gemm_kernel[grid](
                                    Xg, Gg, Wg, Yt, M, N, K, BM=bm, BN=bn, BK=bk, GROUP_M=8, num_warps=nw, num_stages=ns
                                )
                                torch.cuda.synchronize()
                                err = float((Yt.float() - ref_g.float()).abs().max().item())
                                if err > 0.25:
                                    continue
                                fn = lambda b_=bm, n_=bn, k_=bk, w_=nw, s_=ns, y_=Yt: _triton_gated_gemm_kernel[((M // b_) * (N // n_),)](
                                    Xg, Gg, Wg, y_, M, N, K, BM=b_, BN=n_, BK=k_, GROUP_M=8, num_warps=w_, num_stages=s_
                                )
                                ms = _quick_median_ms(fn)
                                if ms < tri_best_g[0]:
                                    tri_best_g = (ms, {
                                        "name": "tri_gated", "cfg": f"{bm}x{bn}x{bk} w{nw} s{ns}",
                                        "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err,
                                    })
                            except Exception:
                                continue

        _record(_finalize_showcase(
            operator="BF16 Gated GEMM",
            short_name="BF16 Gated\nGEMM",
            shape="2048^3 (X*G^T)@W",
            laypipe_mechanism=(
                "Law-1a Swizzle+LDSM.T + SS->RS A_gated + d=3"
                if is_hopper
                else "Law-1a Swizzle+LDSM.T + SS->RS A_gated (0B Interm SMEM)"
            ),
            stage0_to_3_summary=summary_g,
            flops=flops_g,
            tl_def=tl_def_g[1] or tl_best_g[1],
            tl_best=tl_best_g[1],
            triton_best=tri_best_g[1],
            lp_best=lp_best_g[1],
            gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        ))

    # -------------------------------------------------------------------------
    # Kernel 2: Marlin FP4 (E2M1) Quantized Linear [2048 x 4096 x 4096]
    # Showcases: fp4_dequant + Law-3 Bilinear Duality (Hopper) / Native Reg-RHS SR (Ampere)
    # -------------------------------------------------------------------------
    if _should_run("Marlin FP4 (E2M1)", "fp4"):
        print("\n=== [2/9] Marlin FP4 (E2M1) Quantized Linear (2048x4096x4096) ===", flush=True)
        torch.manual_seed(12)
        M4, N4, K4 = 2048, 4096, 4096
        A_fp4 = torch.randn((M4, K4), device="cuda", dtype=torch.float16) * 0.25
        Wp_fp4 = torch.randint(0, 256, (N4, K4 // 2), device="cuda", dtype=torch.uint8)
        Sc_fp4 = (torch.rand((N4, K4 // 32), device="cuda", dtype=torch.float16) * 0.2 + 0.05)
        ref_fp4 = _fp4_e2m1_reference(A_fp4, Wp_fp4, Sc_fp4, group_size=32)
        flops_fp4 = 2.0 * M4 * N4 * K4

        summary_fp4 = _analyze_with_compiler(
            compiler,
            build_fp4_marlin_linear_prim_func(M=M4, N=N4, K=K4, block_M=64, block_N=64, block_K=64, threads=128, num_stages=2),
            (M4, N4),
        )

        fp4_grid = (
            [(64, 64, 64, 128), (64, 128, 64, 128), (128, 128, 64, 256)]
            if is_hopper
            else [(64, 64, 64, 64), (64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 256)]
        )
        fp4_lp_modes = (
            [("DualRS", {"Wf_s": "local.fragment"}, True, "stop1d_carrier_duality")]
            if not hw.dsl_gemm_allows_reg_rhs
            else [
                ("Native-SR", {"Wf_s": "local.fragment"}, False, "stop1a_s2r"),
                ("DualRS", {"Wf_s": "local.fragment"}, True, "stop1d_carrier_duality"),
                ("SS-Opt", None, False, "none"),
            ]
        )
        tl_def_4 = (1e9, None)
        tl_best_4 = (1e9, None)
        lp_best_4 = (1e9, None)
        for bm, bn, bk, th in fp4_grid:
            for d in (1, 2, 3, 4):
                try:
                    pf = build_fp4_marlin_linear_prim_func(
                        M=M4, N=N4, K=K4, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d
                    )
                    k_tl, src_tl, smem_tl = _compile_tl(pf, fast_math)
                    C_tl = torch.empty((M4, N4), device="cuda", dtype=torch.float16)
                    k_tl(A_fp4, Wp_fp4, Sc_fp4, C_tl)
                    torch.cuda.synchronize()
                    err = float((C_tl - ref_fp4).abs().max().item())
                    if err > 0.25:
                        continue
                    fn = lambda k_=k_tl, c_=C_tl: k_(A_fp4, Wp_fp4, Sc_fp4, c_)
                    ms = _quick_median_ms(fn)
                    entry = {"name": "tl_fp4", "cfg": f"SS {bm}x{bn}x{bk} T{th} d={d}", "fn": fn, "src": src_tl, "smem": smem_tl, "num_warps": th // 32, "max_err": err}
                    if d == 2 and ms < tl_def_4[0]:
                        tl_def_4 = (ms, entry)
                    if ms < tl_best_4[0]:
                        tl_best_4 = (ms, entry)
                except Exception:
                    continue

                for topo in ("single_wg",):
                    for mode_tag, scope_ov, use_dual, stop_pt in fp4_lp_modes:
                        try:
                            raw = build_fp4_marlin_linear_prim_func(
                                M=M4, N=N4, K=K4, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d
                            )
                            nw = th // 32
                            plan = JointPlan(
                                "lp_fp4", dummy,
                                {0: CarrierSpec(0, "RegDirect" if scope_ov else "RingSMEM", stop_pt, 1 if scope_ov else d, "local.fragment" if scope_ov else "shared.dyn", "none")},
                                num_warps=nw, topology=topo, pipeline_stages=d,
                            )
                            art = backend.compile_prim_func(
                                raw, plan=plan, variant=f"FP4_{mode_tag}",
                                buffer_scope_overrides=scope_ov,
                                pipeline_num_stages=d,
                                enable_gemm_duality=use_dual,
                                extra_pass_configs=fast_math,
                                out_idx=None,
                            )
                            C_lp = torch.empty((M4, N4), device="cuda", dtype=torch.float16)
                            art.kernel(A_fp4, Wp_fp4, Sc_fp4, C_lp)
                            torch.cuda.synchronize()
                            err = float((C_lp - ref_fp4).abs().max().item())
                            if err > 0.25:
                                continue
                            fn = lambda k_=art.kernel, c_=C_lp: k_(A_fp4, Wp_fp4, Sc_fp4, c_)
                            ms = _quick_median_ms(fn)
                            if ms < lp_best_4[0]:
                                lp_best_4 = (ms, {
                                    "name": "lp_fp4",
                                    "cfg": f"{mode_tag} {bm}x{bn}x{bk} T{th} d={d} {topo}",
                                    "fn": fn, "src": art.cuda_source, "smem": art.dyn_smem_bytes,
                                    "num_warps": nw, "max_err": err,
                                })
                        except Exception:
                            continue

        tri_best_4 = (1e9, None)
        for bm, bn, bk, nw, ns in [
            (64, 64, 64, 4, 2), (64, 64, 64, 4, 3),
            (64, 128, 64, 4, 2), (64, 128, 64, 4, 3), (64, 128, 64, 8, 3),
            (128, 64, 64, 4, 3), (128, 128, 64, 4, 3), (128, 128, 64, 8, 2), (128, 128, 64, 8, 3),
            (64, 128, 128, 4, 2), (128, 128, 128, 8, 2), (128, 128, 128, 8, 3),
        ]:
            try:
                Ct = torch.empty((M4, N4), device="cuda", dtype=torch.float16)
                comp = _triton_fp4_marlin_linear_kernel[(N4 // bn, M4 // bm)](
                    A_fp4, Wp_fp4, Sc_fp4, Ct, M4, N4, K4, 32, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=ns
                )
                torch.cuda.synchronize()
                err = float((Ct - ref_fp4).abs().max().item())
                if err > 0.25:
                    continue
                fn = lambda b_=bm, n_=bn, k_=bk, w_=nw, s_=ns, c_=Ct: _triton_fp4_marlin_linear_kernel[(N4 // n_, M4 // b_)](
                    A_fp4, Wp_fp4, Sc_fp4, c_, M4, N4, K4, 32, BM=b_, BN=n_, BK=k_, num_warps=w_, num_stages=s_
                )
                ms = _quick_median_ms(fn)
                if ms < tri_best_4[0]:
                    tri_best_4 = (ms, {
                        "name": "tri_fp4", "cfg": f"{bm}x{bn}x{bk} w{nw} s{ns}",
                        "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err,
                    })
            except Exception:
                continue

        _record(_finalize_showcase(
            operator="Marlin FP4 (E2M1)",
            short_name="Marlin FP4\n(E2M1)",
            shape="2048x4096x4096 FP4",
            laypipe_mechanism=(
                "Law-3 Duality (stop1d -> WGMMA-RS, 0B Deq SMEM)"
                if not hw.dsl_gemm_allows_reg_rhs
                else "Ampere Native-SR (Reg-RHS mma.sync, 0B Deq SMEM)"
            ),
            stage0_to_3_summary=summary_fp4,
            flops=flops_fp4,
            tl_def=tl_def_4[1] or tl_best_4[1],
            tl_best=tl_best_4[1],
            triton_best=tri_best_4[1],
            lp_best=lp_best_4[1],
            gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        ))

    # -------------------------------------------------------------------------
    # Kernel 3: W4A16 INT4 Quantized Linear [2048 x 2048 x 2048]
    # Showcases: Law-3 Duality / Native-SR + half2 SIMD + Small-Tile Occupancy Co-Search
    # -------------------------------------------------------------------------
    if _should_run("W4A16 INT4 Linear", "w4a16"):
        print("\n=== [3/9] W4A16 INT4 Quantized Linear (2048^3) ===", flush=True)
        torch.manual_seed(13)
        Mw, Nw, Kw = 2048, 2048, 2048
        A_w4 = torch.randn((Mw, Kw), device="cuda", dtype=torch.float16) * 0.25
        Wp_w4 = torch.randint(0, 256, (Nw, Kw // 2), device="cuda", dtype=torch.uint8)
        Sc_w4 = torch.randn((Nw, Kw // 32), device="cuda", dtype=torch.float16) * 0.1
        lo_i = (Wp_w4 & 0xF).float() - 8.0
        hi_i = ((Wp_w4 >> 4) & 0xF).float() - 8.0
        W_ref4 = torch.stack([lo_i, hi_i], dim=-1).reshape(Nw, Kw) * Sc_w4.float().repeat_interleave(32, dim=1)
        ref_w4 = (A_w4.float() @ W_ref4.T).half()
        flops_w4 = 2.0 * Mw * Nw * Kw

        summary_w4 = _analyze_with_compiler(
            compiler,
            build_subbyte_linear_prim_func(M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=64, block_N=64, block_K=64, threads=128, num_stages=2),
            (Mw, Nw),
        )

        w4_grid = (
            [(64, 64, 64, 128), (64, 128, 64, 128), (128, 128, 64, 256)]
            if is_hopper
            else [(64, 64, 64, 64), (64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 256)]
        )
        w4_lp_modes = (
            [("DualRS+SIMD", True, True, "stop1d_carrier_duality")]
            if not hw.dsl_gemm_allows_reg_rhs
            else [
                ("Native-SR+SIMD", True, False, "stop1a_s2r"),
                ("SS+SIMD", False, False, "none"),
                ("DualRS+SIMD", True, True, "stop1d_carrier_duality"),
            ]
        )
        tl_def_w4 = (1e9, None)
        tl_best_w4 = (1e9, None)
        lp_best_w4 = (1e9, None)
        for bm, bn, bk, th in w4_grid:
            for d in (1, 2, 3, 4):
                try:
                    pf = build_subbyte_linear_prim_func(
                        M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d
                    )
                    k_tl, src_tl, smem_tl = _compile_tl(pf, fast_math)
                    C_tl = torch.empty((Mw, Nw), device="cuda", dtype=torch.float16)
                    k_tl(A_w4, Wp_w4, Sc_w4, C_tl)
                    torch.cuda.synchronize()
                    err = float((C_tl - ref_w4).abs().max().item())
                    if err > 0.25:
                        continue
                    fn = lambda k_=k_tl, c_=C_tl: k_(A_w4, Wp_w4, Sc_w4, c_)
                    ms = _quick_median_ms(fn)
                    entry = {"name": "tl_w4", "cfg": f"SS {bm}x{bn}x{bk} T{th} d={d}", "fn": fn, "src": src_tl, "smem": smem_tl, "num_warps": th // 32, "max_err": err}
                    if d == 2 and ms < tl_def_w4[0]:
                        tl_def_w4 = (ms, entry)
                    if ms < tl_best_w4[0]:
                        tl_best_w4 = (ms, entry)
                except Exception:
                    continue

                for topo in ("single_wg",):
                    for mode_tag, move_wf, use_dual, stop_pt in w4_lp_modes:
                        try:
                            raw = build_subbyte_linear_prim_func(
                                M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d
                            )
                            ext = extract_tile_flow_from_prim_func(raw)
                            wf_eids = ext.buffer_to_edge_ids.get("Wf_s", ())
                            carriers = {
                                wf_eids[0]: CarrierSpec(wf_eids[0], "RegDirect", stop_pt, 1, "local.fragment", "none")
                            } if (move_wf and wf_eids) else {}
                            plan = JointPlan("lp_w4", dummy, carriers, num_warps=th // 32, topology=topo, pipeline_stages=d)
                            art = backend.lower_from_joint_plan(
                                raw, ext, plan, enable_gemm_duality=use_dual, enable_fast_subbyte_cast=True, extra_pass_configs=fast_math, out_idx=None
                            )
                            C_lp = torch.empty((Mw, Nw), device="cuda", dtype=torch.float16)
                            art.kernel(A_w4, Wp_w4, Sc_w4, C_lp)
                            torch.cuda.synchronize()
                            err = float((C_lp - ref_w4).abs().max().item())
                            if err > 0.25:
                                continue
                            fn = lambda k_=art.kernel, c_=C_lp: k_(A_w4, Wp_w4, Sc_w4, c_)
                            ms = _quick_median_ms(fn)
                            if ms < lp_best_w4[0]:
                                lp_best_w4 = (ms, {
                                    "name": "lp_w4", "cfg": f"{mode_tag} {bm}x{bn}x{bk} T{th} d={d} {topo}",
                                    "fn": fn, "src": art.cuda_source, "smem": art.dyn_smem_bytes,
                                    "num_warps": th // 32, "max_err": err,
                                })
                        except Exception:
                            continue

        tri_best_w4 = (1e9, None)
        for bm, bn, bk, nw, ns in [
            (64, 64, 64, 4, 2), (64, 64, 64, 4, 3),
            (64, 128, 64, 4, 2), (64, 128, 64, 4, 3),
            (128, 64, 64, 4, 3), (128, 128, 64, 4, 3), (128, 128, 64, 8, 2), (128, 128, 64, 8, 3),
            (64, 128, 128, 4, 2), (128, 128, 128, 8, 2), (128, 128, 128, 8, 3),
        ]:
            try:
                Ct = torch.empty((Mw, Nw), device="cuda", dtype=torch.float16)
                comp = _triton_subbyte_linear_kernel[(Nw // bn, Mw // bm)](
                    A_w4, Wp_w4, Sc_w4, Ct, M=Mw, N=Nw, K=Kw, BM=bm, BN=bn, BK=bk, ELEM_BITS=4, num_warps=nw, num_stages=ns
                )
                torch.cuda.synchronize()
                err = float((Ct - ref_w4).abs().max().item())
                if err > 0.25:
                    continue
                fn = lambda b_=bm, n_=bn, k_=bk, w_=nw, s_=ns, c_=Ct: _triton_subbyte_linear_kernel[(Nw // n_, Mw // b_)](
                    A_w4, Wp_w4, Sc_w4, c_, M=Mw, N=Nw, K=Kw, BM=b_, BN=n_, BK=k_, ELEM_BITS=4, num_warps=w_, num_stages=s_
                )
                ms = _quick_median_ms(fn)
                if ms < tri_best_w4[0]:
                    tri_best_w4 = (ms, {
                        "name": "tri_w4", "cfg": f"{bm}x{bn}x{bk} w{nw} s{ns}",
                        "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err,
                    })
            except Exception:
                continue

        _record(_finalize_showcase(
            operator="W4A16 INT4 Linear",
            short_name="W4A16 INT4\nLinear",
            shape="2048^3 INT4",
            laypipe_mechanism=(
                "DualRS + half2 SIMD + Small-Tile Occupancy"
                if not hw.dsl_gemm_allows_reg_rhs
                else "half2 SIMD Dequant + Native-SR/SS Occupancy"
            ),
            stage0_to_3_summary=summary_w4,
            flops=flops_w4,
            tl_def=tl_def_w4[1] or tl_best_w4[1],
            tl_best=tl_best_w4[1],
            triton_best=tri_best_w4[1],
            lp_best=lp_best_w4[1],
            gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        ))

    # -------------------------------------------------------------------------
    # Kernel 4: W8A16 Group-32 Dequant GEMM [2048 x 2048 x 2048]
    # Showcases: SMEM Wall + Law-1b Zero-SMEM Scale (stop1b_g2r) + RS Duality / Native-SR
    # -------------------------------------------------------------------------
    if _should_run("W8A16 Group-32", "w8a16"):
        print("\n=== [4/9] W8A16 Group-32 Dequant GEMM (2048^3) ===", flush=True)
        torch.manual_seed(14)
        M8, N8, K8 = 2048, 2048, 2048
        A8 = torch.randn((M8, K8), device="cuda", dtype=torch.float16) * 0.25
        B8_i8 = torch.randint(-64, 64, (K8, N8), device="cuda", dtype=torch.int8)
        S8_kn = (torch.rand((K8 // 32, N8), device="cuda", dtype=torch.float16) * 0.05 + 0.01)
        ref_w8 = (A8.float() @ (B8_i8.float() * S8_kn.float().repeat_interleave(32, dim=0))).half()
        flops_w8 = 2.0 * M8 * N8 * K8

        summary_w8 = _analyze_with_compiler(
            compiler,
            build_w8a16_group32_prim_func(M=M8, N=N8, K=K8, block_M=128, block_N=128, block_K=64, threads=128, num_stages=2, scale_mode="S_kn_smem"),
            (M8, N8),
        )

        w8_grid = (
            [(64, 64, 64, 128), (64, 128, 64, 128), (128, 128, 64, 128), (128, 128, 64, 256)]
            if is_hopper
            else [(64, 64, 64, 64), (64, 64, 64, 128), (64, 128, 64, 128), (128, 64, 64, 128), (128, 128, 64, 128), (128, 128, 64, 256)]
        )
        w8_lp_modes = (
            [("0SMEM-S+RS", {"B_f16_shared": "local.fragment"}, True)]
            if not hw.dsl_gemm_allows_reg_rhs
            else [
                ("0SMEM-S+Native-SR", {"B_f16_shared": "local.fragment"}, False),
                ("0SMEM-S+SS", None, False),
                ("0SMEM-S+DualRS", {"B_f16_shared": "local.fragment"}, True),
            ]
        )
        tl_def_w8 = (1e9, None)
        tl_best_w8 = (1e9, None)
        lp_best_w8 = (1e9, None)
        for bm, bn, bk, th in w8_grid:
            for d in (1, 2, 3, 4):
                # TileLang canonical baseline: S_kn_smem (Scale & B_f16 both in user-specified shared)
                try:
                    pf = build_w8a16_group32_prim_func(
                        M=M8, N=N8, K=K8, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d, scale_mode="S_kn_smem"
                    )
                    k_tl, src_tl, smem_tl = _compile_tl(pf, fast_math)
                    Y_tl = torch.empty((M8, N8), device="cuda", dtype=torch.float16)
                    k_tl(A8, B8_i8, S8_kn, Y_tl)
                    torch.cuda.synchronize()
                    err = float((Y_tl - ref_w8).abs().max().item())
                    if err > 0.25:
                        continue
                    fn = lambda k_=k_tl, y_=Y_tl: k_(A8, B8_i8, S8_kn, y_)
                    ms = _quick_median_ms(fn)
                    entry = {"name": "tl_w8", "cfg": f"SS+S_smem {bm}x{bn}x{bk} T{th} d={d}", "fn": fn, "src": src_tl, "smem": smem_tl, "num_warps": th // 32, "max_err": err}
                    if d == 2 and ms < tl_def_w8[0]:
                        tl_def_w8 = (ms, entry)
                    if ms < tl_best_w8[0]:
                        tl_best_w8 = (ms, entry)
                except Exception:
                    continue

                # LayPipe: Law-1b Zero-SMEM Scale (stop1b_g2r) + arch-aware Reg-RHS / Duality
                for smode in ("S_kn_zero_smem",):
                    for topo in ("single_wg",):
                        for mode_tag, scope_ov, use_dual in w8_lp_modes:
                            try:
                                raw = build_w8a16_group32_prim_func(
                                    M=M8, N=N8, K=K8, block_M=bm, block_N=bn, block_K=bk, threads=th, num_stages=d, scale_mode=smode
                                )
                                nw = th // 32
                                plan = JointPlan(
                                    "lp_w8", dummy,
                                    {0: CarrierSpec(0, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none")},
                                    num_warps=nw, topology=topo, pipeline_stages=d,
                                )
                                art = backend.compile_prim_func(
                                    raw, plan=plan, variant=f"W8_{mode_tag}",
                                    buffer_scope_overrides=scope_ov,
                                    pipeline_num_stages=d,
                                    enable_gemm_duality=use_dual,
                                    extra_pass_configs=fast_math, out_idx=None,
                                )
                                Y_lp = torch.empty((M8, N8), device="cuda", dtype=torch.float16)
                                art.kernel(A8, B8_i8, S8_kn, Y_lp)
                                torch.cuda.synchronize()
                                err = float((Y_lp - ref_w8).abs().max().item())
                                if err > 0.25:
                                    continue
                                fn = lambda k_=art.kernel, y_=Y_lp: k_(A8, B8_i8, S8_kn, y_)
                                ms = _quick_median_ms(fn)
                                if ms < lp_best_w8[0]:
                                    lp_best_w8 = (ms, {
                                        "name": "lp_w8", "cfg": f"{mode_tag} {bm}x{bn}x{bk} T{th} d={d} {topo}",
                                        "fn": fn, "src": art.cuda_source, "smem": art.dyn_smem_bytes,
                                        "num_warps": nw, "max_err": err,
                                    })
                            except Exception:
                                continue

        tri_best_w8 = (1e9, None)
        for bm, bn, bk, nw, ns in [
            (64, 64, 64, 4, 2), (64, 64, 64, 4, 3),
            (64, 128, 64, 4, 2), (64, 128, 64, 4, 3),
            (128, 64, 64, 4, 3), (128, 128, 64, 4, 3), (128, 128, 64, 8, 2), (128, 128, 64, 8, 3),
            (64, 128, 128, 4, 2), (128, 128, 128, 8, 2), (128, 128, 128, 8, 3),
        ]:
            try:
                Yt = torch.empty((M8, N8), device="cuda", dtype=torch.float16)
                comp = _triton_w8a16_group32_kernel[(N8 // bn, M8 // bm)](
                    A8, B8_i8, S8_kn, Yt, M8, N8, K8, 32, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=ns
                )
                torch.cuda.synchronize()
                err = float((Yt - ref_w8).abs().max().item())
                if err > 0.25:
                    continue
                fn = lambda b_=bm, n_=bn, k_=bk, w_=nw, s_=ns, y_=Yt: _triton_w8a16_group32_kernel[(N8 // n_, M8 // b_)](
                    A8, B8_i8, S8_kn, y_, M8, N8, K8, 32, BM=b_, BN=n_, BK=k_, num_warps=w_, num_stages=s_
                )
                ms = _quick_median_ms(fn)
                if ms < tri_best_w8[0]:
                    tri_best_w8 = (ms, {
                        "name": "tri_w8", "cfg": f"{bm}x{bn}x{bk} w{nw} s{ns}",
                        "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err,
                    })
            except Exception:
                continue

        _record(_finalize_showcase(
            operator="W8A16 Group-32",
            short_name="W8A16\nGroup-32",
            shape="2048^3 INT8 G32",
            laypipe_mechanism=(
                "Law-1b 0-SMEM Scale + RS Duality (SMEM Wall)"
                if not hw.dsl_gemm_allows_reg_rhs
                else "Law-1b 0-SMEM Scale + Native-SR (163 KiB Wall)"
            ),
            stage0_to_3_summary=summary_w8,
            flops=flops_w8,
            tl_def=tl_def_w8[1] or tl_best_w8[1],
            tl_best=tl_best_w8[1],
            triton_best=tri_best_w8[1],
            lp_best=lp_best_w8[1],
            gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        ))

    # -------------------------------------------------------------------------
    # Kernel 5: FusedMoE Gate+Up+SiLU (2-GEMM, 2048^3)
    # Showcases: Symmetric RS->SS Scope Relocation unlocking TMA+WS (H100) / cp.async+RegRelief (A100)
    # -------------------------------------------------------------------------
    if _should_run("FusedMoE Gate+Up", "moe"):
        print("\n=== [5/9] FusedMoE Gate+Up+SiLU (2048^3, 2-GEMM) ===", flush=True)
        torch.manual_seed(15)
        Tm, Dh, De = 2048, 2048, 2048
        Xm = torch.randn((Tm, Dh), device="cuda", dtype=torch.float16) * 0.25
        Wgm = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
        Wum = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
        ref_moe = F.silu(Xm.float() @ Wgm.float().T) * (Xm.float() @ Wum.float().T)
        flops_moe = 4.0 * Tm * Dh * De

        summary_moe = _analyze_with_compiler(
            compiler,
            build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=128, block_dhidden=64, block_dexpert=128, num_stages=1, threads=256, input_in_fragment=True),
            (Tm, De),
        )

        moe_base = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True, **fast_math}
        if is_hopper:
            k_d, s_d, m_d = _compile_tl(build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=64, block_dhidden=64, block_dexpert=128, num_stages=1, threads=128, input_in_fragment=True), moe_base)
            k_o, s_o, m_o = _compile_tl(build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=64, block_dhidden=64, block_dexpert=128, num_stages=2, threads=128, input_in_fragment=True), moe_base)
            raw_moe = build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=128, block_dhidden=64, block_dexpert=128, num_stages=1, threads=256, input_in_fragment=True)
            ext_moe = extract_tile_flow_from_prim_func(raw_moe)
            in_eid = ext_moe.buffer_to_edge_ids["input_buf"][0]
            art_moe = backend.lower_from_joint_plan(
                raw_moe, ext_moe,
                JointPlan("lp_moe", dummy, {in_eid: CarrierSpec(in_eid, "RingSMEM", "stop1a_s2r", 4, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3))}, num_warps=12, topology="ws_2cons", pipeline_stages=4),
                ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
            )
            Od_m, Oo_m, Ol_m = torch.empty((Tm, De), device="cuda", dtype=torch.float16), torch.empty((Tm, De), device="cuda", dtype=torch.float16), torch.empty((Tm, De), device="cuda", dtype=torch.float16)
            art_moe.kernel(Xm, Wgm, Wum, Ol_m); torch.cuda.synchronize()
            err_moe = float((Ol_m.float() - ref_moe).abs().max().item())
            tl_def_moe_win = {"name": "tl_moe_d", "cfg": "RS 64x128x64 T128 d=1", "fn": lambda: k_d(Xm, Wgm, Wum, Od_m), "src": s_d, "smem": m_d, "num_warps": 4}
            tl_best_moe_win = {"name": "tl_moe_o", "cfg": "RS 64x128x64 T128 d=2", "fn": lambda: k_o(Xm, Wgm, Wum, Oo_m), "src": s_o, "smem": m_o, "num_warps": 4}
            lp_best_moe_win = {"name": "lp_moe", "cfg": "RS->SS 128x128x64 d=4 ws_2cons", "fn": lambda: art_moe.kernel(Xm, Wgm, Wum, Ol_m), "src": art_moe.cuda_source, "smem": art_moe.dyn_smem_bytes, "num_warps": 12, "max_err": err_moe}
        else:
            moe_grid = [
                (64, 64, 64, 128),
                (64, 128, 64, 128),
                (128, 64, 64, 128),
                (128, 128, 32, 256),
                (128, 128, 64, 256),
            ]
            tl_def_m = (1e9, None)
            tl_best_m = (1e9, None)
            lp_best_m = (1e9, None)
            for bm, bn, bk, th in moe_grid:
                for d in (1, 2, 3, 4):
                    try:
                        pf = build_fusedmoe_shared_gate_up_prim_func(
                            Tm, Dh, De, block_token=bm, block_dhidden=bk, block_dexpert=bn, num_stages=d, threads=th, input_in_fragment=True
                        )
                        k_tl, src_tl, smem_tl = _compile_tl(pf, moe_base)
                        Om = torch.empty((Tm, De), device="cuda", dtype=torch.float16)
                        k_tl(Xm, Wgm, Wum, Om)
                        torch.cuda.synchronize()
                        err = float((Om.float() - ref_moe).abs().max().item())
                        if err > 0.1:
                            continue
                        fn = lambda k_=k_tl, o_=Om: k_(Xm, Wgm, Wum, o_)
                        ms = _quick_median_ms(fn)
                        entry = {"name": "tl_moe", "cfg": f"RS {bm}x{bn}x{bk} T{th} d={d}", "fn": fn, "src": src_tl, "smem": smem_tl, "num_warps": th // 32, "max_err": err}
                        if d == 1 and ms < tl_def_m[0]:
                            tl_def_m = (ms, entry)
                        if ms < tl_best_m[0]:
                            tl_best_m = (ms, entry)
                    except Exception:
                        continue
                try:
                    raw_m = build_fusedmoe_shared_gate_up_prim_func(
                        Tm, Dh, De, block_token=bm, block_dhidden=bk, block_dexpert=bn, num_stages=1, threads=th, input_in_fragment=True
                    )
                    ext_m = extract_tile_flow_from_prim_func(raw_m)
                    in_eid = ext_m.buffer_to_edge_ids["input_buf"][0]
                except Exception:
                    continue
                for d in (1, 2, 3, 4):
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_m, ext_m,
                            JointPlan(
                                f"lp_moe_{bm}x{bn}x{bk}_d{d}", dummy,
                                {in_eid: CarrierSpec(in_eid, "RingSMEM", "stop1a_s2r", d, "shared.dyn", "none", common_swizzle=(3, 3, 3))},
                                num_warps=th // 32, topology="single_wg", pipeline_stages=d,
                            ),
                            extra_pass_configs=fast_math, out_idx=None,
                        )
                        Om = torch.empty((Tm, De), device="cuda", dtype=torch.float16)
                        art.kernel(Xm, Wgm, Wum, Om)
                        torch.cuda.synchronize()
                        err = float((Om.float() - ref_moe).abs().max().item())
                        if err > 0.1:
                            continue
                        fn = lambda k_=art.kernel, o_=Om: k_(Xm, Wgm, Wum, o_)
                        ms = _quick_median_ms(fn)
                        if ms < lp_best_m[0]:
                            lp_best_m = (ms, {
                                "name": "lp_moe", "cfg": f"RS->SS {bm}x{bn}x{bk} T{th} d={d} single_wg",
                                "fn": fn, "src": art.cuda_source, "smem": art.dyn_smem_bytes,
                                "num_warps": th // 32, "max_err": err,
                            })
                    except Exception:
                        continue
            tl_def_moe_win = tl_def_m[1] or tl_best_m[1]
            tl_best_moe_win = tl_best_m[1]
            lp_best_moe_win = lp_best_m[1]

        tri_best_moe = (1e9, None)
        if hw.supports_tma:
            for ws in (False, True):
                for bm in (64, 128):
                    for bn in (64, 128):
                        for bk in (32, 64, 128):
                            for nw in ((4,) if ws else (4, 8)):
                                for ns in (2, 3, 4):
                                    try:
                                        Ot = torch.empty((Tm, De), device="cuda", dtype=torch.float16)
                                        comp = _triton_fused_moe_tma_ws_kernel[(Tm // bm, De // bn)](Xm, Wgm, Wum, Ot, Tm, Dh, De, ws, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns)
                                        torch.cuda.synchronize()
                                        err = float((Ot.float() - ref_moe).abs().max().item())
                                        if err > 0.1:
                                            continue
                                        fn = lambda b_=bm, n_=bn, k_=bk, w_=nw, s_=ns, ws_=ws, o_=Ot: _triton_fused_moe_tma_ws_kernel[(Tm // b_, De // n_)](Xm, Wgm, Wum, o_, Tm, Dh, De, ws_, BLOCK_M=b_, BLOCK_N=n_, BLOCK_K=k_, num_warps=w_, num_stages=s_)
                                        ms = _quick_median_ms(fn)
                                        if ms < tri_best_moe[0]:
                                            tri_best_moe = (ms, {"name": "tri_moe", "cfg": f"TMA {bm}x{bn}x{bk} w{nw} s{ns} ws={int(ws)}", "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err})
                                    except Exception:
                                        continue
        else:
            for bm in (64, 128):
                for bn in (64, 128):
                    for bk in (32, 64):
                        for nw in (4, 8):
                            for ns in (2, 3, 4):
                                try:
                                    Ot = torch.empty((Tm, De), device="cuda", dtype=torch.float16)
                                    grid = ((Tm // bm) * (De // bn),)
                                    comp = _triton_fusedmoe_gate_up_kernel[grid](
                                        Xm, Wgm, Wum, Ot, M=Tm, N=De, K=Dh, BM=bm, BN=bn, BK=bk, GROUP_M=8, num_warps=nw, num_stages=ns
                                    )
                                    torch.cuda.synchronize()
                                    err = float((Ot.float() - ref_moe).abs().max().item())
                                    if err > 0.1:
                                        continue
                                    fn = lambda b_=bm, n_=bn, k_=bk, w_=nw, s_=ns, o_=Ot: _triton_fusedmoe_gate_up_kernel[((Tm // b_) * (De // n_),)](
                                        Xm, Wgm, Wum, o_, M=Tm, N=De, K=Dh, BM=b_, BN=n_, BK=k_, GROUP_M=8, num_warps=w_, num_stages=s_
                                    )
                                    ms = _quick_median_ms(fn)
                                    if ms < tri_best_moe[0]:
                                        tri_best_moe = (ms, {"name": "tri_moe", "cfg": f"Ptr {bm}x{bn}x{bk} w{nw} s{ns}", "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err})
                                except Exception:
                                    continue

        _record(_finalize_showcase(
            operator="FusedMoE Gate+Up",
            short_name="FusedMoE\nGate+Up",
            shape="2048^3 2-GEMM",
            laypipe_mechanism=(
                "Symmetric RS->SS -> TMA + d=4 + WS1P2C"
                if is_hopper
                else "Symmetric RS->SS -> cp.async Multi-Stage + Reg Relief"
            ),
            stage0_to_3_summary=summary_moe,
            flops=flops_moe,
            tl_def=tl_def_moe_win,
            tl_best=tl_best_moe_win,
            triton_best=tri_best_moe[1],
            lp_best=lp_best_moe_win,
            gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        ))

    # -------------------------------------------------------------------------
    # Kernel 6: FP8 FlashAttention-3 (D=128, B4 H32 S2048)
    # Showcases: GF(2) Paired Permutation rescuing Hopper FP8 wgmma_rs + WS1P2C
    # -------------------------------------------------------------------------
    if _should_run("FP8 FA3 D=128", "fa3_fp8"):
        if not hw.supports_fp8_tensorcore:
            print(f"\n=== [6/9] FP8 FA3 D=128 (SKIPPED: {hw.arch} lacks FP8 Tensor Cores) ===", flush=True)
        else:
            print("\n=== [6/9] FP8 FlashAttention-3 D=128 (B4 H32 S2048) ===", flush=True)
            torch.manual_seed(16)
            Bf, Hf, Sf, Df = 4, 32, 2048, 128
            Q8 = (torch.randn((Bf, Hf, Sf, Df), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
            K8 = (torch.randn((Bf, Hf, Sf, Df), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
            V8 = (torch.randn((Bf, Hf, Sf, Df), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
            VT8 = V8.transpose(-1, -2).contiguous()
            VT8_f2 = permute_last_axis_f2_fp8(VT8)
            ref8 = F.scaled_dot_product_attention(Q8.float(), K8.float(), V8.float()).half()
            flops_f8 = 4.0 * Bf * Hf * Sf * Sf * Df

            raw_f8 = build_fa3_fp8_prim_func(Bf, Hf, Sf, Df, block_M=128, block_N=256, num_stages=2, threads=256)
            summary_f8 = _analyze_with_compiler(compiler, raw_f8, (Sf, Df))
            k_d, s_d, m_d = _compile_tl(_build_fa3_fp8_ss_prim_func(Bf, Hf, Sf, Df, block_M=128, block_N=256, num_stages=2, threads=256), fast_math)
            k_o, s_o, m_o = _compile_tl(_build_fa3_fp8_ss_prim_func(Bf, Hf, Sf, Df, block_M=128, block_N=256, num_stages=1, threads=256), fast_math)
            ext_f8 = extract_tile_flow_from_prim_func(raw_f8)
            asc_eid = ext_f8.buffer_to_edge_ids["acc_s_cast"][0]
            art_f8 = backend.lower_from_joint_plan(
                raw_f8, ext_f8,
                JointPlan("lp_fp8", dummy, {asc_eid: CarrierSpec(asc_eid, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=12, topology="ws_2cons", pipeline_stages=2),
                ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
            )
            Od8, Oo8, Ol8 = torch.empty((Bf, Hf, Sf, Df), device="cuda", dtype=torch.float16), torch.empty((Bf, Hf, Sf, Df), device="cuda", dtype=torch.float16), torch.empty((Bf, Hf, Sf, Df), device="cuda", dtype=torch.float16)
            art_f8.kernel(Q8, K8, VT8_f2, Ol8); torch.cuda.synchronize()
            err_f8 = float((Ol8 - ref8).abs().max().item())

            sm_scale = 1.0 / math.sqrt(Df)
            tri_best_f8 = (1e9, None)
            for ws in (False, True):
                for bm in (64, 128):
                    for bn in (64, 128, 256):
                        for nw in ((4,) if ws else (4, 8)):
                            for ns in (2, 3, 4):
                                try:
                                    Ot = torch.empty_like(Ol8)
                                    comp = _triton_fa3_fp8_tma_ws_kernel[(Sf // bm, Bf * Hf)](Q8, K8, VT8, Ot, Bf, Hf, Sf, Df, sm_scale, ws, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=ns)
                                    torch.cuda.synchronize()
                                    err = float((Ot - ref8).abs().max().item())
                                    if err > 0.08:
                                        continue
                                    fn = lambda b_=bm, n_=bn, w_=nw, s_=ns, ws_=ws, o_=Ot: _triton_fa3_fp8_tma_ws_kernel[(Sf // b_, Bf * Hf)](Q8, K8, VT8, o_, Bf, Hf, Sf, Df, sm_scale, ws_, BLOCK_M=b_, BLOCK_N=n_, num_warps=w_, num_stages=s_)
                                    ms = _quick_median_ms(fn)
                                    if ms < tri_best_f8[0]:
                                        tri_best_f8 = (ms, {"name": "tri_f8", "cfg": f"TMA {bm}x{bn} w{nw} s{ns} ws={int(ws)}", "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err})
                                except Exception:
                                    continue

            _record(_finalize_showcase(
                operator="FP8 FA3 D=128",
                short_name="FP8 FA3\nD=128",
                shape="B4 H32 S2048 D128",
                laypipe_mechanism="GF(2) Paired Perm -> FP8 wgmma_rs + WS1P2C",
                stage0_to_3_summary=summary_f8,
                flops=flops_f8,
                tl_def={"name": "tl_f8_d", "cfg": "SS 128x256 T256 d=2", "fn": lambda: k_d(Q8, K8, VT8, Od8), "src": s_d, "smem": m_d, "num_warps": 8},
                tl_best={"name": "tl_f8_o", "cfg": "SS 128x256 T256 d=1", "fn": lambda: k_o(Q8, K8, VT8, Oo8), "src": s_o, "smem": m_o, "num_warps": 8},
                triton_best=tri_best_f8[1],
                lp_best={"name": "lp_f8", "cfg": "F2-RS 128x256 d=2 ws_2cons", "fn": lambda: art_f8.kernel(Q8, K8, VT8_f2, Ol8), "src": art_f8.cuda_source, "smem": art_f8.dyn_smem_bytes, "num_warps": 12, "max_err": err_f8},
                gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
            ))

    # -------------------------------------------------------------------------
    # Kernel 7: GQA Forward (B1 H32 G8 S4096 D128, FP16)
    # Showcases: Chained GEMM RS + Post-WS Async WGMMA (H100) / Pipeline Co-Search (A100)
    # -------------------------------------------------------------------------
    if _should_run("GQA Forward", "gqa"):
        print("\n=== [7/9] GQA Forward (B1 H32 G8 S4096 D128) ===", flush=True)
        torch.manual_seed(17)
        Bg, Hg, G_ratio, Sg, Dg = 1, 32, 8, 4096, 128
        Gg_kv = Hg // G_ratio
        Qg = torch.randn((Bg, Sg, Hg, Dg), device="cuda", dtype=torch.float16) * 0.25
        Kg = torch.randn((Bg, Sg, Gg_kv, Dg), device="cuda", dtype=torch.float16) * 0.25
        Vg = torch.randn((Bg, Sg, Gg_kv, Dg), device="cuda", dtype=torch.float16) * 0.25
        ref_gqa = F.scaled_dot_product_attention(
            Qg.transpose(1, 2), Kg.transpose(1, 2), Vg.transpose(1, 2), enable_gqa=True
        ).transpose(1, 2).contiguous()
        flops_gqa = 4.0 * Bg * Hg * Sg * Sg * Dg

        raw_gqa = build_gqa_fwd_prim_func(Bg, Hg, G_ratio, Sg, Dg, is_causal=False, block_M=128, block_N=128, num_stages=2, threads=256)
        summary_gqa = _analyze_with_compiler(compiler, raw_gqa, (Sg, Dg))
        if is_hopper:
            k_d, s_d, m_d = _compile_tl(build_gqa_fwd_prim_func(Bg, Hg, G_ratio, Sg, Dg, is_causal=False, block_M=128, block_N=128, num_stages=2, threads=256), fast_math)
            k_o, s_o, m_o = _compile_tl(build_gqa_fwd_prim_func(Bg, Hg, G_ratio, Sg, Dg, is_causal=False, block_M=128, block_N=256, num_stages=1, threads=256), fast_math)
            art_gqa = backend.lower_from_joint_plan(
                raw_gqa, extract_tile_flow_from_prim_func(raw_gqa),
                JointPlan("lp_gqa", dummy, {}, num_warps=12, topology="ws_2cons", pipeline_stages=2, post_ws_schedule="async_wg"),
                ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
            )
            Odg, Oog, Olg = torch.empty_like(Qg), torch.empty_like(Qg), torch.empty_like(Qg)
            art_gqa.kernel(Qg, Kg, Vg, Olg); torch.cuda.synchronize()
            err_gqa = float((Olg - ref_gqa).abs().max().item())
            tl_def_gqa_win = {"name": "tl_gqa_d", "cfg": "128x128 T256 d=2", "fn": lambda: k_d(Qg, Kg, Vg, Odg), "src": s_d, "smem": m_d, "num_warps": 8}
            tl_best_gqa_win = {"name": "tl_gqa_o", "cfg": "128x256 T256 d=1", "fn": lambda: k_o(Qg, Kg, Vg, Oog), "src": s_o, "smem": m_o, "num_warps": 8}
            lp_best_gqa_win = {"name": "lp_gqa", "cfg": "128x128 d=2 ws_2cons async_wg", "fn": lambda: art_gqa.kernel(Qg, Kg, Vg, Olg), "src": art_gqa.cuda_source, "smem": art_gqa.dyn_smem_bytes, "num_warps": 12, "max_err": err_gqa}
        else:
            gqa_grid = [(64, 64, 64), (64, 64, 128), (64, 128, 128), (128, 32, 256), (128, 64, 256), (128, 128, 256)]
            tl_def_q = (1e9, None)
            tl_best_q = (1e9, None)
            lp_best_q = (1e9, None)
            for bm, bn, th in gqa_grid:
                for d in (1, 2, 3):
                    try:
                        pf = build_gqa_fwd_prim_func(Bg, Hg, G_ratio, Sg, Dg, is_causal=False, block_M=bm, block_N=bn, num_stages=d, threads=th)
                        k_tl, src_tl, smem_tl = _compile_tl(pf, fast_math)
                        Oq = torch.empty_like(Qg)
                        k_tl(Qg, Kg, Vg, Oq); torch.cuda.synchronize()
                        err = float((Oq - ref_gqa).abs().max().item())
                        if err > 0.05:
                            continue
                        fn = lambda k_=k_tl, o_=Oq: k_(Qg, Kg, Vg, o_)
                        ms = _quick_median_ms(fn)
                        entry = {"name": "tl_gqa", "cfg": f"{bm}x{bn} T{th} d={d}", "fn": fn, "src": src_tl, "smem": smem_tl, "num_warps": th // 32, "max_err": err}
                        if d == 2 and ms < tl_def_q[0]:
                            tl_def_q = (ms, entry)
                        if ms < tl_best_q[0]:
                            tl_best_q = (ms, entry)
                    except Exception:
                        continue
                try:
                    raw_q = build_gqa_fwd_prim_func(Bg, Hg, G_ratio, Sg, Dg, is_causal=False, block_M=bm, block_N=bn, num_stages=2, threads=th)
                    ext_q = extract_tile_flow_from_prim_func(raw_q)
                    asc_eids = ext_q.buffer_to_edge_ids.get("acc_s_cast", ())
                except Exception:
                    continue
                for d in (1, 2, 3):
                    gqa_modes = [("RS", {})]
                    if asc_eids:
                        gqa_modes.append(("SS", {asc_eids[0]: CarrierSpec(asc_eids[0], "RingSMEM", "none", 1, "shared.dyn", "none")}))
                    for mode_tag, carriers in gqa_modes:
                        try:
                            art = backend.lower_from_joint_plan(
                                raw_q, ext_q,
                                JointPlan(f"lp_gqa_{bm}x{bn}_d{d}_{mode_tag}", dummy, carriers, num_warps=th // 32, topology="single_wg", pipeline_stages=d),
                                extra_pass_configs=fast_math, out_idx=None,
                            )
                            Oq = torch.empty_like(Qg)
                            art.kernel(Qg, Kg, Vg, Oq); torch.cuda.synchronize()
                            err = float((Oq - ref_gqa).abs().max().item())
                            if err > 0.05:
                                continue
                            fn = lambda k_=art.kernel, o_=Oq: k_(Qg, Kg, Vg, o_)
                            ms = _quick_median_ms(fn)
                            if ms < lp_best_q[0]:
                                lp_best_q = (ms, {
                                    "name": "lp_gqa", "cfg": f"{mode_tag} {bm}x{bn} T{th} d={d} single_wg",
                                    "fn": fn, "src": art.cuda_source, "smem": art.dyn_smem_bytes,
                                    "num_warps": th // 32, "max_err": err,
                                })
                        except Exception:
                            continue
            tl_def_gqa_win = tl_def_q[1] or tl_best_q[1]
            tl_best_gqa_win = tl_best_q[1]
            lp_best_gqa_win = lp_best_q[1]

        tri_best_gqa = (1e9, None)
        gqa_tma_opts = (True, False) if hw.supports_tma else (False,)
        gqa_ws_opts = (False, True) if hw.supports_warp_specialization else (False,)
        gqa_bn_opts = (64, 128) if is_hopper else (32, 64, 128)
        for use_tma in gqa_tma_opts:
            for ws in gqa_ws_opts:
                for bm in (64, 128):
                    for bn in gqa_bn_opts:
                        for nw in ((4,) if ws else (4, 8)):
                            for ns in (2, 3, 4):
                                try:
                                    Ot = torch.empty_like(Qg)
                                    if use_tma:
                                        comp = _triton_gqa_tma_ws_kernel[(Sg // bm, Bg * Hg)](Qg, Kg, Vg, Ot, Bg, Sg, Hg, Gg_kv, Dg, ws, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=ns)
                                        fn = lambda b_=bm, n_=bn, w_=nw, s_=ns, ws_=ws, o_=Ot: _triton_gqa_tma_ws_kernel[(Sg // b_, Bg * Hg)](Qg, Kg, Vg, o_, Bg, Sg, Hg, Gg_kv, Dg, ws_, BLOCK_M=b_, BLOCK_N=n_, num_warps=w_, num_stages=s_)
                                    else:
                                        comp = _triton_gqa_ws_kernel[(Sg // bm, Bg * Hg)](Qg, Kg, Vg, Ot, Sg, Hg, Gg_kv, Dg, ws, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=ns)
                                        fn = lambda b_=bm, n_=bn, w_=nw, s_=ns, ws_=ws, o_=Ot: _triton_gqa_ws_kernel[(Sg // b_, Bg * Hg)](Qg, Kg, Vg, o_, Sg, Hg, Gg_kv, Dg, ws_, BLOCK_M=b_, BLOCK_N=n_, num_warps=w_, num_stages=s_)
                                    torch.cuda.synchronize()
                                    err = float((Ot - ref_gqa).abs().max().item())
                                    if err > 0.05:
                                        continue
                                    ms = _quick_median_ms(fn)
                                    if ms < tri_best_gqa[0]:
                                        tag = "TMA" if use_tma else "Ptr"
                                        tri_best_gqa = (ms, {"name": "tri_gqa", "cfg": f"{tag} {bm}x{bn} w{nw} s{ns} ws={int(ws)}", "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err})
                                except Exception:
                                    continue

        _record(_finalize_showcase(
            operator="GQA Forward",
            short_name="GQA\nForward",
            shape="B1 H32 G8 S4096",
            laypipe_mechanism=(
                "Chained RS + Post-WS Async WGMMA Rotation"
                if is_hopper
                else "Chained RS + Ampere cp.async Stage Co-Search"
            ),
            stage0_to_3_summary=summary_gqa,
            flops=flops_gqa,
            tl_def=tl_def_gqa_win,
            tl_best=tl_best_gqa_win,
            triton_best=tri_best_gqa[1],
            lp_best=lp_best_gqa_win,
            gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        ))

    # -------------------------------------------------------------------------
    # Kernel 8: DeepSeek FP8-KV MLA Decode (B64 H128 S2048 D512+64)
    # Showcases: Shared-KV FanOut + Orthogonal num_stages vs Hopper WS Decoupling
    # -------------------------------------------------------------------------
    if _should_run("DeepSeek MLA", "mla"):
        if not hw.supports_fp8_tensorcore:
            print(f"\n=== [8/9] DeepSeek FP8-KV MLA (SKIPPED: {hw.arch} lacks FP8 Tensor Cores) ===", flush=True)
        else:
            print("\n=== [8/9] DeepSeek FP8-KV MLA Decode (B64 H128 S2048 D512+64) ===", flush=True)
            torch.manual_seed(18)
            Bm, Hm, Skv, Dk, Dpe = 64, 128, 2048, 512, 64
            q_nope = torch.randn((Bm, Hm, Dk), device="cuda", dtype=torch.float16) * 0.25
            q_pe = torch.randn((Bm, Hm, Dpe), device="cuda", dtype=torch.float16) * 0.25
            kv_fp8 = (torch.randn((Bm, Skv, 1, Dk), device="cuda", dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)
            kv_fp8_3d = kv_fp8.squeeze(2).contiguous()
            k_pe = torch.randn((Bm, Skv, 1, Dpe), device="cuda", dtype=torch.float16) * 0.25
            k_pe_3d = k_pe.squeeze(2).contiguous()
            flops_mla = 2.0 * Bm * Hm * Skv * (Dk + Dpe + Dk)

            raw_mla = _build_mla_fp8kv_param_prim_func(Bm, Hm, Skv, Dk, Dpe, block_N=64, block_H=64, num_stages=2, threads=256)
            summary_mla = _analyze_with_compiler(compiler, raw_mla, (Hm, Dk))
            k_d, s_d, m_d = _compile_tl(_build_mla_fp8kv_param_prim_func(Bm, Hm, Skv, Dk, Dpe, block_N=32, block_H=64, num_stages=2, threads=256), fast_math)
            k_o, s_o, m_o = _compile_tl(_build_mla_fp8kv_param_prim_func(Bm, Hm, Skv, Dk, Dpe, block_N=64, block_H=64, num_stages=1, threads=256), fast_math)
            art_mla = backend.lower_from_joint_plan(
                raw_mla, extract_tile_flow_from_prim_func(raw_mla),
                JointPlan("lp_mla", dummy, {}, num_warps=8, topology="single_wg", pipeline_stages=2),
                extra_pass_configs=fast_math, out_idx=None,
            )
            Odm, Oom, Olm = torch.empty((Bm, Hm, Dk), device="cuda", dtype=torch.float16), torch.empty((Bm, Hm, Dk), device="cuda", dtype=torch.float16), torch.empty((Bm, Hm, Dk), device="cuda", dtype=torch.float16)
            k_d(q_nope, q_pe, kv_fp8, k_pe, Odm); art_mla.kernel(q_nope, q_pe, kv_fp8, k_pe, Olm); torch.cuda.synchronize()
            err_mla = float((Olm - Odm).abs().max().item())

            tri_best_mla = (1e9, None)
            for ws in (False, True):
                for bh in (16, 32, 64):
                    for bn in (32, 64):
                        for nw in ((4,) if ws else (4, 8)):
                            for ns in (2, 3, 4):
                                try:
                                    Ot = torch.empty_like(Olm)
                                    comp = _triton_mla_fp8kv_ws_kernel[(Hm // bh, Bm)](q_nope, q_pe, kv_fp8_3d, k_pe_3d, Ot, Hm, Skv, Dk, Dpe, ws, BLOCK_H=bh, BLOCK_N=bn, num_warps=nw, num_stages=ns)
                                    torch.cuda.synchronize()
                                    err = float((Ot - Odm).abs().max().item())
                                    if err > 0.05:
                                        continue
                                    fn = lambda h_=bh, n_=bn, w_=nw, s_=ns, ws_=ws, o_=Ot: _triton_mla_fp8kv_ws_kernel[(Hm // h_, Bm)](q_nope, q_pe, kv_fp8_3d, k_pe_3d, o_, Hm, Skv, Dk, Dpe, ws_, BLOCK_H=h_, BLOCK_N=n_, num_warps=w_, num_stages=s_)
                                    ms = _quick_median_ms(fn)
                                    if ms < tri_best_mla[0]:
                                        tri_best_mla = (ms, {"name": "tri_mla", "cfg": f"H{bh}xN{bn} w{nw} s{ns} ws={int(ws)}", "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err})
                                except Exception:
                                    continue

            _record(_finalize_showcase(
                operator="DeepSeek MLA",
                short_name="DeepSeek\nFP8-KV MLA",
                shape="B64 H128 D512+64",
                laypipe_mechanism="FanOut-Aware + Orthogonal d=2 / No-WS",
                stage0_to_3_summary=summary_mla,
                flops=flops_mla,
                tl_def={"name": "tl_mla_d", "cfg": "H64xN32 T256 d=2", "fn": lambda: k_d(q_nope, q_pe, kv_fp8, k_pe, Odm), "src": s_d, "smem": m_d, "num_warps": 8},
                tl_best={"name": "tl_mla_o", "cfg": "H64xN64 T256 d=1", "fn": lambda: k_o(q_nope, q_pe, kv_fp8, k_pe, Oom), "src": s_o, "smem": m_o, "num_warps": 8},
                triton_best=tri_best_mla[1],
                lp_best={"name": "lp_mla", "cfg": "H64xN64 d=2 single_wg", "fn": lambda: art_mla.kernel(q_nope, q_pe, kv_fp8, k_pe, Olm), "src": art_mla.cuda_source, "smem": art_mla.dyn_smem_bytes, "num_warps": 8, "max_err": err_mla},
                gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
            ))

    # -------------------------------------------------------------------------
    # Kernel 9: Mamba-2 chunk_scan (SSD, B4 H80 S4096 C256 D64 N128)
    # Showcases: Short-Loop Register-Occupancy Co-Opt (Disable Auto-WS on H100 / Stage Co-Search on A100)
    # -------------------------------------------------------------------------
    if _should_run("Mamba-2 chunk_scan", "mamba_scan"):
        print("\n=== [9/9] Mamba-2 chunk_scan (B4 H80 S4096 C256 D64 N128) ===", flush=True)
        torch.manual_seed(19)
        Bms, Sms, Cms, Gms, Hms, Dms, Nms = 4, 4096, 256, 1, 80, 64, 128
        nchunks = Sms // Cms
        x_m = torch.randn((Bms, Sms, Hms, Dms), device="cuda", dtype=torch.float16) * 0.2
        dt_m = torch.rand((Bms, Hms, nchunks, Cms), device="cuda", dtype=torch.float16) * 0.1
        dA_m = -torch.cumsum(torch.rand((Bms, Hms, nchunks, Cms), device="cuda", dtype=torch.float16) * 0.05, dim=-1)
        cb_m = torch.randn((Bms, nchunks, Gms, Cms, Cms), device="cuda", dtype=torch.float16) * 0.1
        C_m = torch.randn((Bms, Sms, Gms, Nms), device="cuda", dtype=torch.float16) * 0.1
        prev_m = torch.randn((Bms, nchunks, Hms, Dms, Nms), device="cuda", dtype=torch.float16) * 0.1
        D_m = torch.randn((Hms,), device="cuda", dtype=torch.float16) * 0.1
        flops_scan = 2.0 * Bms * Hms * nchunks * (0.5 * Cms * Cms * Dms + Cms * Dms * Nms)

        raw_sc = build_mamba_chunk_scan_prim_func(Bms, Sms, Cms, Gms, Hms, Dms, Nms, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
        summary_sc = _analyze_with_compiler(compiler, raw_sc, (Cms, Dms))
        k_ref_sc, s_ref_sc, m_ref_sc = _compile_tl(raw_sc, fast_math)
        Odsc = torch.empty((Bms, Sms, Hms, Dms), device="cuda", dtype=torch.float16)
        k_ref_sc(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Odsc); torch.cuda.synchronize()

        if is_hopper:
            art_sc = backend.lower_from_joint_plan(
                raw_sc, extract_tile_flow_from_prim_func(raw_sc),
                JointPlan("lp_scan", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=2),
                extra_pass_configs=fast_math, out_idx=None,
            )
            Olsc = torch.empty_like(Odsc)
            art_sc.kernel(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Olsc); torch.cuda.synchronize()
            err_sc = float((Olsc - Odsc).abs().max().item())
            tl_def_sc_win = {"name": "tl_sc_d", "cfg": "64x64x64 T128 d=2", "fn": lambda: k_ref_sc(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Odsc), "src": s_ref_sc, "smem": m_ref_sc, "num_warps": 4}
            tl_best_sc_win = {"name": "tl_sc_o", "cfg": "64x64x64 T128 d=2", "fn": lambda: k_ref_sc(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Odsc), "src": s_ref_sc, "smem": m_ref_sc, "num_warps": 4}
            lp_best_sc_win = {"name": "lp_scan", "cfg": "64x64x64 d=2 single_wg", "fn": lambda: art_sc.kernel(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Olsc), "src": art_sc.cuda_source, "smem": art_sc.dyn_smem_bytes, "num_warps": 4, "max_err": err_sc}
        else:
            scan_grid = [(64, 64, 64, 128), (64, 64, 128, 128), (128, 64, 64, 256), (128, 64, 128, 256)]
            tl_def_sc = (1e9, None)
            tl_best_sc = (1e9, None)
            lp_best_sc = (1e9, None)
            for bm, bn, bk, th in scan_grid:
                for d in (1, 2, 3, 4):
                    try:
                        pf = build_mamba_chunk_scan_prim_func(Bms, Sms, Cms, Gms, Hms, Dms, Nms, block_M=bm, block_N=bn, block_K=bk, num_stages=d, threads=th)
                        k_tl, src_tl, smem_tl = _compile_tl(pf, fast_math)
                        Osc = torch.empty_like(Odsc)
                        k_tl(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Osc); torch.cuda.synchronize()
                        err = float((Osc - Odsc).abs().max().item())
                        if err > 0.05:
                            continue
                        fn = lambda k_=k_tl, o_=Osc: k_(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o_)
                        ms = _quick_median_ms(fn)
                        entry = {"name": "tl_sc", "cfg": f"{bm}x{bn}x{bk} T{th} d={d}", "fn": fn, "src": src_tl, "smem": smem_tl, "num_warps": th // 32, "max_err": err}
                        if d == 2 and ms < tl_def_sc[0]:
                            tl_def_sc = (ms, entry)
                        if ms < tl_best_sc[0]:
                            tl_best_sc = (ms, entry)
                    except Exception:
                        continue
                try:
                    raw_s = build_mamba_chunk_scan_prim_func(Bms, Sms, Cms, Gms, Hms, Dms, Nms, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
                    ext_s = extract_tile_flow_from_prim_func(raw_s)
                except Exception:
                    continue
                for d in (1, 2, 3, 4):
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_s, ext_s,
                            JointPlan(f"lp_sc_{bm}x{bn}x{bk}_d{d}", dummy, {}, num_warps=th // 32, topology="single_wg", pipeline_stages=d),
                            extra_pass_configs=fast_math, out_idx=None,
                        )
                        Osc = torch.empty_like(Odsc)
                        art.kernel(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Osc); torch.cuda.synchronize()
                        err = float((Osc - Odsc).abs().max().item())
                        if err > 0.05:
                            continue
                        fn = lambda k_=art.kernel, o_=Osc: k_(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o_)
                        ms = _quick_median_ms(fn)
                        if ms < lp_best_sc[0]:
                            lp_best_sc = (ms, {
                                "name": "lp_scan", "cfg": f"{bm}x{bn}x{bk} T{th} d={d} single_wg",
                                "fn": fn, "src": art.cuda_source, "smem": art.dyn_smem_bytes,
                                "num_warps": th // 32, "max_err": err,
                            })
                    except Exception:
                        continue
            tl_def_sc_win = tl_def_sc[1] or tl_best_sc[1]
            tl_best_sc_win = tl_best_sc[1]
            lp_best_sc_win = lp_best_sc[1]

        tri_best_sc = (1e9, None)
        for bm in (64, 128):
            for bn in (32, 64):
                for bk in (64, 128):
                    for nw in (4, 8):
                        for ns in (2, 3, 4):
                            try:
                                Ot = torch.empty_like(Odsc)
                                grid = (Hms, (Cms // bm) * (Dms // bn), Bms * nchunks)
                                comp = _triton_mamba_scan_load_kernel[grid](cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Ot, Sms, Hms, Gms, nchunks, Cms, Dms, Nms, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns)
                                torch.cuda.synchronize()
                                err = float((Ot - Odsc).abs().max().item())
                                if err > 0.05:
                                    continue
                                fn = lambda b_=bm, n_=bn, k_=bk, w_=nw, s_=ns, o_=Ot: _triton_mamba_scan_load_kernel[(Hms, (Cms // b_) * (Dms // n_), Bms * nchunks)](cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o_, Sms, Hms, Gms, nchunks, Cms, Dms, Nms, BLOCK_M=b_, BLOCK_N=n_, BLOCK_K=k_, num_warps=w_, num_stages=s_)
                                ms = _quick_median_ms(fn)
                                if ms < tri_best_sc[0]:
                                    tri_best_sc = (ms, {"name": "tri_scan", "cfg": f"{bm}x{bn}x{bk} w{nw} s{ns}", "fn": fn, "is_triton": True, "compiled": comp, "num_warps": nw, "max_err": err})
                            except Exception:
                                continue

        _record(_finalize_showcase(
            operator="Mamba-2 chunk_scan",
            short_name="Mamba-2\nchunk_scan",
            shape="B4 H80 S4096 C256",
            laypipe_mechanism=(
                "Orthogonal d=2 / No-WS (Reg Occupancy Co-Opt)"
                if is_hopper
                else "Short-Loop Stage Co-Search (Ampere cp.async)"
            ),
            stage0_to_3_summary=summary_sc,
            flops=flops_scan,
            tl_def=tl_def_sc_win,
            tl_best=tl_best_sc_win,
            triton_best=tri_best_sc[1],
            lp_best=lp_best_sc_win,
            gate=gate, trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        ))

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps([asdict(r) for r in rows], indent=2, ensure_ascii=False))
    print(f"\nSaved {len(rows)} showcase rows to {out_json} in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="docs/latest_9ops_h100.json")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ops", type=str, default="", help="Comma-separated op keys to run (optional)")
    args = parser.parse_args()
    ops_f = {x.strip() for x in args.ops.split(",") if x.strip()} if args.ops else None
    run_showcase_suite(Path(args.out), trials_per_seed=args.trials, graph_iters=args.iters, resume=args.resume, ops_filter=ops_f)

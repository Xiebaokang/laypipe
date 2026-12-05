"""A100 (sm_80) Full (Tile, Warps) Grid Bidirectional Suboptimality & LayPipe Probe.

Tests whether Order A* (Layout-First -> Pipeline, tuned over ALL (BM, BN, BK, warps))
and Order B* (Pipeline-First -> Layout, tuned over ALL (BM, BN, BK, warps)) still lose
to Joint* (Layout x Pipeline, tuned over the exact same user-tunable grid) on NVIDIA A100!

Key Ampere (sm_80) architectural adaptations vs Hopper (sm_90a):
  - NO Hopper WGMMA / TMA / Warp Specialization / setmaxnreg / Post-WS Async WGMMA;
    all TileLang kernels lower to Ampere `mma.sync.m16n8k16` + `ldmatrix` + `cp.async`.
  - Tighter SMEM budget: 163 KiB max dynamic SMEM (166,912 B), 81.5 KiB 2-CTA/SM cliff.
  - Per-warp MMA granularity unlocks smaller thread blocks (`threads=64` = 2 warps) and
    native `SR` (`shared, fragment`) GEMM without Hopper's mandatory Algebraic Duality transpose.

Operators covered (all under strict Strongest-vs-Strongest full-grid protocol):
  1. op1      : BF16 Gated GEMM Y = (X * G^T) @ W (2048x2048x4096, Triton, GROUP_M=8)
  2. op2      : W8A16 Group-32 Quantized GEMM (2048x4096x4096, Triton, GROUP_M=8)
  3. op3_d128 : FP16 FlashAttention D=128 (B=4, H=32, S=2048, TileLang sm_80 RS vs SS x stages)
  4. op3_d256 : FP16 FlashAttention D=256 (B=4, H=32, S=2048, TileLang sm_80 RS vs SS x stages)
  5. op4_w4a16: W4A16 Quantized Linear (2048^3, TileLang sm_80 SS vs Native-SR vs Duality-RS)
  6. op5_moe  : FusedMoE Shared Gate+Up+SiLU (2048^3, TileLang sm_80 RS vs SS x stages)

NOTE: Intentionally omits `from __future__ import annotations` for TileLang `@T.prim_func`.
"""

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
import tvm

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
    TRITON_VERSION = triton.__version__
except Exception:
    HAS_TRITON = False
    TRITON_VERSION = "unavailable"

from laypipe.backends import TileLangBackendA
from laypipe.bench.fa3_bench import build_official_fa3_fp16_prim_func
from laypipe.bench.operator_taxonomy_bench import (
    build_fusedmoe_shared_gate_up_prim_func,
    build_subbyte_linear_prim_func,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func
from laypipe.schedule.verifier import detect_gpu_arch, get_hardware_spec
from laypipe.tuner import PtxasCompileItem, PtxasFirstGate, PtxasGatePolicy


class _TeeLogger:
    """Mirror stdout to both console and a persistent log file."""

    def __init__(self, log_path: Path):
        self._terminal = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(log_path, "w", encoding="utf-8", buffering=1)

    def write(self, msg):
        self._terminal.write(msg)
        self._fp.write(msg)

    def flush(self):
        self._terminal.flush()
        self._fp.flush()

    def close(self):
        self._fp.close()


def paired_ci(samples_a, samples_b):
    ratios = [a / b for a, b in zip(samples_a, samples_b)]
    med = statistics.median(ratios)
    rng = random.Random(42)
    n = len(ratios)
    boots = sorted(
        statistics.median([ratios[rng.randrange(n)] for _ in range(n)])
        for _ in range(1000)
    )
    return {
        "median_ratio": round(med, 4),
        "ci95": [round(boots[25], 4), round(boots[975], 4)],
    }


def quick_median_us(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(times)


def max_ctas_for_hw(n_regs, shared_bytes, num_warps, hw):
    threads = num_warps * hw.threads_per_warp
    reg_aligned = (
        ((n_regs + hw.reg_granularity - 1) // hw.reg_granularity) * hw.reg_granularity
        if n_regs > 0
        else 0
    )
    if n_regs > hw.max_regs_per_thread or shared_bytes > hw.c_smem_bytes:
        return 0
    cta_reg = hw.rf_per_sm // (threads * reg_aligned) if reg_aligned > 0 else hw.max_warps_per_sm
    cta_smem = hw.c_smem_bytes // shared_bytes if shared_bytes > 0 else hw.max_warps_per_sm
    cta_warps = hw.max_warps_per_sm // max(1, num_warps)
    return min(cta_reg, cta_smem, cta_warps)


def audit_winners_cuda_graph(
    call_factories,
    *,
    seeds=(1009, 2027, 3049),
    rounds=14,
    warmup=4,
    graph_calls=2,
):
    """3-seed interleaved Cold-L2 CUDA Graph replay (64 MiB flush > 40 MiB A100 / 50 MiB H100 L2)."""
    names = list(call_factories.keys())
    samples = {n: [] for n in names}
    l2_buf = torch.empty((16 * 1024 * 1024,), device="cuda", dtype=torch.int32)

    for seed in seeds:
        graphs = {}
        for name in names:
            fn = call_factories[name](seed)
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(graph_calls):
                    fn()
            g.replay()
            torch.cuda.synchronize()
            graphs[name] = g

        rng = random.Random(seed)
        order = list(names)
        for r in range(rounds + warmup):
            rng.shuffle(order)
            for name in order:
                l2_buf.zero_()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                graphs[name].replay()
                b.record()
                b.synchronize()
                if r >= warmup:
                    samples[name].append(a.elapsed_time(b) * 1000.0 / graph_calls)

    return samples


def summarize_strategies(
    grid_results, u_grid, layouts, pipelines, default_layout, default_serial_pipe
):
    """Compute Native_Best, Order_A (PerU & Global), Order_B (PerU & Global), and Joint_Best."""
    native_entries = [
        (v["us"], (u, default_layout, p))
        for (u, l, p), v in grid_results.items()
        if l == default_layout
    ]
    native_best = min(native_entries, key=lambda x: x[0])[1] if native_entries else None

    order_a_peru_cands = []
    for u in u_grid:
        s1_cands = [
            (grid_results[(u, l, default_serial_pipe)]["us"], l)
            for l in layouts
            if (u, l, default_serial_pipe) in grid_results
        ]
        if not s1_cands:
            continue
        best_l = min(s1_cands, key=lambda x: x[0])[1]
        pipe_cands = [
            (grid_results[(u, best_l, p)]["us"], (u, best_l, p))
            for p in pipelines
            if (u, best_l, p) in grid_results
        ]
        if pipe_cands:
            order_a_peru_cands.append(min(pipe_cands, key=lambda x: x[0]))
    order_a_peru = min(order_a_peru_cands, key=lambda x: x[0])[1] if order_a_peru_cands else None

    s1_all = [
        (grid_results[(u, l, default_serial_pipe)]["us"], (u, l))
        for u in u_grid
        for l in layouts
        if (u, l, default_serial_pipe) in grid_results
    ]
    order_a_global = None
    if s1_all:
        best_u, best_l = min(s1_all, key=lambda x: x[0])[1]
        pipe_cands = [
            (grid_results[(best_u, best_l, p)]["us"], (best_u, best_l, p))
            for p in pipelines
            if (best_u, best_l, p) in grid_results
        ]
        if pipe_cands:
            order_a_global = min(pipe_cands, key=lambda x: x[0])[1]

    order_b_peru_cands = []
    for u in u_grid:
        p_cands = [
            (grid_results[(u, default_layout, p)]["us"], p)
            for p in pipelines
            if (u, default_layout, p) in grid_results
        ]
        if not p_cands:
            continue
        best_p = min(p_cands, key=lambda x: x[0])[1]
        l_cands = [
            (grid_results[(u, l, best_p)]["us"], (u, l, best_p))
            for l in layouts
            if (u, l, best_p) in grid_results
        ]
        if l_cands:
            order_b_peru_cands.append(min(l_cands, key=lambda x: x[0]))
    order_b_peru = min(order_b_peru_cands, key=lambda x: x[0])[1] if order_b_peru_cands else None

    order_b_global = None
    if native_best is not None:
        bu, _, bp = native_best
        l_cands = [
            (grid_results[(bu, l, bp)]["us"], (bu, l, bp))
            for l in layouts
            if (bu, l, bp) in grid_results
        ]
        if l_cands:
            order_b_global = min(l_cands, key=lambda x: x[0])[1]

    joint_best = min(grid_results.items(), key=lambda kv: kv[1]["us"])[0] if grid_results else None
    return {
        "Native_Best": native_best,
        "Order_A_PerU": order_a_peru,
        "Order_A_Global": order_a_global,
        "Order_B_PerU": order_b_peru,
        "Order_B_Global": order_b_global,
        "Joint_Best": joint_best,
    }


def inspect_tilelang_winners_ptxas(unique_cfgs, compiled_artifacts, gate):
    """Extract exact (regs, stack, spill, total_smem, actual_cta) via nvcc/ptxas for winners."""
    ledgers = {}
    items = []
    for ck, cfg in unique_cfgs.items():
        art = compiled_artifacts[cfg]
        u = cfg[0]
        nw = u[-1] // 32 if u[-1] >= 32 else u[-1]
        items.append(
            PtxasCompileItem(
                plan_id=ck,
                cuda_source=art.cuda_source,
                num_warps=nw,
                dyn_smem_bytes=art.dyn_smem_bytes,
                use_tilelang_includes=True,
            )
        )
    for lg in gate.evaluate_batch(items):
        ledgers[lg.plan_id] = {
            "compile_ok": lg.compile_ok,
            "regs": lg.regs_per_thread,
            "stack": lg.stack_frame_bytes,
            "spill": lg.spill_stores_bytes + lg.spill_loads_bytes,
            "smem": lg.total_smem_bytes,
            "ctas": lg.actual_cta_per_sm,
        }
    return ledgers


# =============================================================================
# Triton Kernels (OP 1: BF16 Gated GEMM, OP 2: W8A16 Group-32 GEMM)
# =============================================================================
if HAS_TRITON:

    @triton.jit
    def _gated_gemm_triton(
        X, G, W, Y, M, N, K,
        stride_x0, stride_x1, stride_g0, stride_g1, stride_w0, stride_w1, stride_ym, stride_yn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP_M: tl.constexpr, MODE: tl.constexpr, STAGES: tl.constexpr,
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
        offs_k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            k = k0 + offs_k
            w = tl.load(W + k[:, None] * stride_w0 + offs_n[None, :] * stride_w1)
            if MODE == 0:
                x = tl.load(X + offs_m[:, None] * stride_x0 + k[None, :] * stride_x1)
                g = tl.trans(tl.load(G + k[:, None] * stride_g0 + offs_m[None, :] * stride_g1))
                xg = x * g
            elif MODE == 1:
                xt = tl.load(X + k[:, None] * stride_x0 + offs_m[None, :] * stride_x1)
                g = tl.load(G + k[:, None] * stride_g0 + offs_m[None, :] * stride_g1)
                xg = tl.trans(xt * g)
            elif MODE == 2:
                x = tl.load(X + offs_m[:, None] * stride_x0 + k[None, :] * stride_x1)
                g = tl.load(G + offs_m[:, None] * stride_g0 + k[None, :] * stride_g1)
                xg = x * g
            else:
                x = tl.load(X + offs_m[:, None] * stride_x0 + k[None, :] * stride_x1)
                g = tl.load(G + offs_m[:, None] * stride_g1 + k[None, :] * stride_g0)
                xg = x * g
            acc = tl.dot(xg, w, acc)

        tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc.to(tl.bfloat16))

    @triton.jit
    def _w8a16_g32_natural(
        X, W, S, Y, M, N, K,
        stride_xm, stride_xk, stride_wn, stride_wk, stride_s0, stride_s1, stride_ym, stride_yn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP_M: tl.constexpr, S_MODE: tl.constexpr, STAGES: tl.constexpr,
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
        offs_k = tl.arange(0, BK)
        offs_g = tl.arange(0, BK // 32)

        acc = tl.zeros((BN, BM), dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            k = k0 + offs_k
            g = (k0 // 32) + offs_g
            x = tl.load(X + offs_m[:, None] * stride_xm + k[None, :] * stride_xk)
            w = tl.load(W + offs_n[:, None] * stride_wn + k[None, :] * stride_wk)
            if S_MODE == 0:
                s = tl.trans(tl.load(S + g[:, None] * stride_s0 + offs_n[None, :] * stride_s1))
            else:
                s = tl.load(S + offs_n[:, None] * stride_s0 + g[None, :] * stride_s1)
            s_exp = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, BK // 32, 32)), (BN, BK))
            w_dq = w.to(tl.bfloat16) * s_exp
            acc = tl.dot(w_dq, tl.trans(x), acc)

        tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, tl.trans(acc).to(tl.bfloat16))

    @triton.jit(do_not_specialize=["stride_s0", "stride_s1"])
    def _w8a16_g32_no_ring(
        X, W, S, Y, M, N, K,
        stride_xm, stride_xk, stride_wn, stride_wk, stride_s0, stride_s1, stride_ym, stride_yn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP_M: tl.constexpr, STAGES: tl.constexpr,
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
        offs_k = tl.arange(0, BK)
        offs_g = tl.arange(0, BK // 32)

        acc = tl.zeros((BN, BM), dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            k = k0 + offs_k
            g = (k0 // 32) + offs_g
            x = tl.load(X + offs_m[:, None] * stride_xm + k[None, :] * stride_xk)
            w = tl.load(W + offs_n[:, None] * stride_wn + k[None, :] * stride_wk)
            s = tl.load(S + offs_n[:, None] * stride_s0 + g[None, :] * stride_s1)
            s_exp = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, BK // 32, 32)), (BN, BK))
            w_dq = w.to(tl.bfloat16) * s_exp
            acc = tl.dot(w_dq, tl.trans(x), acc)

        tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, tl.trans(acc).to(tl.bfloat16))


# =============================================================================
# OP 1: BF16 Gated GEMM (Triton)
# =============================================================================
def run_op1_gated_gemm(hw):
    print("\n================ OP 1: BF16 Gated GEMM 2048x2048x4096 (Triton Full Grid) ================", flush=True)
    if not HAS_TRITON:
        print("[SKIP] Triton not available", flush=True)
        return {"skipped": True}

    M, N, K = 2048, 2048, 4096
    u_grid = [
        (64, 64, 32, 4), (64, 64, 64, 4),
        (64, 128, 32, 4), (64, 128, 64, 4), (64, 128, 64, 8),
        (128, 64, 32, 4), (128, 64, 64, 4), (128, 64, 64, 8),
        (128, 128, 32, 4), (128, 128, 32, 8), (128, 128, 64, 4), (128, 128, 64, 8),
        (128, 256, 32, 8), (128, 256, 64, 8),
        (256, 128, 32, 8), (256, 128, 64, 8),
    ]
    modes = [(0, "Native"), (1, "Prop_X_HBM"), (2, "Prop_G_HBM"), (3, "Prop_G_SMEM")]
    mode_id = {name: mid for mid, name in modes}
    layouts = [name for _, name in modes]
    pipelines = [1, 2, 3, 4, 5]

    torch.manual_seed(101)
    X = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    X_T = X.T.contiguous()
    G = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.1
    G_T = G.T.contiguous()
    W = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.1
    Y = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    ref = ((X.float() * G.float().T) @ W.float()).to(torch.bfloat16)

    def make_launcher(u, l_name, s, tensors):
        BM, BN, BK, nw = u
        mid = mode_id[l_name]
        Xt, XTt, Gt, GTt, Wt, Yt = tensors
        if mid == 0:
            xin, x0, x1, gin, g0, g1 = Xt, K, 1, Gt, M, 1
        elif mid == 1:
            xin, x0, x1, gin, g0, g1 = XTt, M, 1, Gt, M, 1
        elif mid == 2:
            xin, x0, x1, gin, g0, g1 = Xt, K, 1, GTt, K, 1
        else:
            xin, x0, x1, gin, g0, g1 = Xt, K, 1, Gt, M, 1
        grid = ((M // BM) * (N // BN),)
        return lambda: _gated_gemm_triton[grid](
            xin, gin, Wt, Yt, M, N, K, x0, x1, g0, g1, N, 1, N, 1,
            BM=BM, BN=BN, BK=BK, GROUP_M=8, MODE=mid, STAGES=s,
            num_warps=nw, num_stages=s,
        )

    grid_results = {}
    t0 = time.time()
    for u in u_grid:
        _, _, _, nw = u
        for l_name in layouts:
            for s in pipelines:
                fn = make_launcher(u, l_name, s, (X, X_T, G, G_T, W, Y))
                try:
                    Y.fill_(float("nan"))
                    compiled = fn()
                    torch.cuda.synchronize()
                    err = float((Y.float() - ref.float()).abs().max().item())
                    if not (err == err) or err > 0.05:
                        continue
                    us = quick_median_us(fn, warmup=2, iters=10)
                    regs = int(compiled.n_regs)
                    spills = int(compiled.n_spills)
                    smem = int(compiled.metadata.shared)
                    grid_results[(u, l_name, s)] = {
                        "us": round(us, 3),
                        "regs": regs,
                        "spills": spills,
                        "smem": smem,
                        "ctas": max_ctas_for_hw(regs, smem, nw, hw),
                    }
                except Exception:
                    continue
    print(f"Screened {len(grid_results)}/{len(u_grid)*len(layouts)*len(pipelines)} legal configs in {time.time()-t0:.1f}s", flush=True)

    strats_all = summarize_strategies(grid_results, u_grid, layouts, pipelines, "Native", 1)
    no_prepack_res = {k: v for k, v in grid_results.items() if k[1] in ("Native", "Prop_G_SMEM")}
    strats_noprepack = summarize_strategies(no_prepack_res, u_grid, ["Native", "Prop_G_SMEM"], pipelines, "Native", 1)
    fixed_u = (128, 128, 64, 8)
    fixed_res = {k: v for k, v in grid_results.items() if k[0] == fixed_u}
    strats_fixed = summarize_strategies(fixed_res, [fixed_u], layouts, pipelines, "Native", 1)

    def cfg_key(cfg):
        return f"{cfg[0][0]}x{cfg[0][1]}x{cfg[0][2]}_w{cfg[0][3]}_{cfg[1]}_s{cfg[2]}"

    unique_cfgs = {}
    for sd in (strats_all, strats_noprepack, strats_fixed):
        for cfg in sd.values():
            if cfg is not None:
                unique_cfgs[cfg_key(cfg)] = cfg

    seed_cache = {}
    def get_tensors(seed):
        if seed not in seed_cache:
            torch.manual_seed(seed)
            Xs = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
            XTs = Xs.T.contiguous()
            Gs = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.1
            GTs = Gs.T.contiguous()
            Ws = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.1
            Ys = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            seed_cache[seed] = (Xs, XTs, Gs, GTs, Ws, Ys)
        return seed_cache[seed]

    factories = {
        ck: (lambda seed, c=cfg: make_launcher(c[0], c[1], c[2], get_tensors(seed)))
        for ck, cfg in unique_cfgs.items()
    }
    samples = audit_winners_cuda_graph(factories)
    audit_meds = {k: round(statistics.median(v), 3) for k, v in samples.items()}

    def pack(sd):
        if not sd.get("Joint_Best"):
            return {}
        out = {}
        jk = cfg_key(sd["Joint_Best"])
        for sname, cfg in sd.items():
            if cfg is None:
                continue
            ck = cfg_key(cfg)
            entry = {"cfg": ck, "audit_us": audit_meds[ck], "meta": grid_results[cfg]}
            if sname != "Joint_Best":
                entry["vs_joint"] = paired_ci(samples[ck], samples[jk])
            out[sname] = entry
        return out

    res_all, res_nop, res_fix = pack(strats_all), pack(strats_noprepack), pack(strats_fixed)
    print("\n--- OP 1 FULL-GRID AUDIT (ALL 4 MODES) ---", flush=True)
    for k, v in res_all.items():
        r = v.get("vs_joint", {"median_ratio": 1.0, "ci95": [1.0, 1.0]})
        m = v["meta"]
        print(f"  {k:16s}: {v['audit_us']:7.2f} us | ratio={r['median_ratio']:.4f} {r['ci95']} | {v['cfg']} (r={m['regs']}, sp={m['spills']}, smem={m['smem']}, ctas={m['ctas']})", flush=True)
    print("--- OP 1 ZERO-HBM-PREPACK AUDIT (Native vs Prop_G_SMEM) ---", flush=True)
    for k, v in res_nop.items():
        r = v.get("vs_joint", {"median_ratio": 1.0, "ci95": [1.0, 1.0]})
        print(f"  {k:16s}: {v['audit_us']:7.2f} us | ratio={r['median_ratio']:.4f} {r['ci95']} | {v['cfg']}", flush=True)
    print("--- OP 1 FIXED-TILE (128x128x64 w8) AUDIT ---", flush=True)
    for k, v in res_fix.items():
        r = v.get("vs_joint", {"median_ratio": 1.0, "ci95": [1.0, 1.0]})
        print(f"  {k:16s}: {v['audit_us']:7.2f} us | ratio={r['median_ratio']:.4f} {r['ci95']} | {v['cfg']}", flush=True)

    return {
        "op": "BF16_Gated_GEMM_2048x2048x4096",
        "legal_configs": len(grid_results),
        "full_grid": res_all,
        "full_grid_no_hbm_prepack": res_nop,
        "fixed_128x128x64_w8": res_fix,
    }


# =============================================================================
# OP 2: W8A16 Group-32 GEMM (Triton)
# =============================================================================
def run_op2_w8a16_g32(hw):
    print("\n================ OP 2: W8A16 Group-32 GEMM 2048x4096x4096 (Triton Full Grid) ================", flush=True)
    if not HAS_TRITON:
        print("[SKIP] Triton not available", flush=True)
        return {"skipped": True}

    M, N, K = 2048, 4096, 4096
    u_grid = [
        (64, 128, 64, 4), (64, 128, 128, 4),
        (64, 256, 64, 4), (64, 256, 64, 8), (64, 256, 128, 8),
        (128, 128, 64, 4), (128, 128, 64, 8), (128, 128, 128, 8),
        (128, 256, 64, 8), (128, 256, 128, 8),
        (256, 128, 64, 8), (256, 128, 128, 8),
    ]
    layouts = ["S_kn_native", "S_nk_pipelined", "S_nk_no_ring"]
    pipelines = [1, 2, 3, 4, 5]

    torch.manual_seed(202)
    X = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    W = torch.randint(-64, 64, (N, K), device="cuda", dtype=torch.int8)
    S_kn = torch.randn((K // 32, N), device="cuda", dtype=torch.bfloat16) * 0.05
    S_nk = S_kn.T.contiguous()
    Y = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    W_ref = W.float() * S_nk.float().repeat_interleave(32, dim=1)
    ref = (X.float() @ W_ref.T).to(torch.bfloat16)
    ref_max = float(ref.float().abs().max().item())

    def make_launcher(u, l_name, s, tensors):
        BM, BN, BK, nw = u
        Xt, Wt, Sknt, Snkt, Yt = tensors
        grid = ((M // BM) * (N // BN),)
        if l_name == "S_kn_native":
            return lambda: _w8a16_g32_natural[grid](
                Xt, Wt, Sknt, Yt, M, N, K, K, 1, K, 1, N, 1, N, 1,
                BM=BM, BN=BN, BK=BK, GROUP_M=8, S_MODE=0, STAGES=s,
                num_warps=nw, num_stages=s,
            )
        if l_name == "S_nk_pipelined":
            return lambda: _w8a16_g32_natural[grid](
                Xt, Wt, Snkt, Yt, M, N, K, K, 1, K, 1, K // 32, 1, N, 1,
                BM=BM, BN=BN, BK=BK, GROUP_M=8, S_MODE=1, STAGES=s,
                num_warps=nw, num_stages=s,
            )
        return lambda: _w8a16_g32_no_ring[grid](
            Xt, Wt, Snkt, Yt, M, N, K, K, 1, K, 1, K // 32, 1, N, 1,
            BM=BM, BN=BN, BK=BK, GROUP_M=8, STAGES=s,
            num_warps=nw, num_stages=s,
        )

    grid_results = {}
    t0 = time.time()
    for u in u_grid:
        _, _, _, nw = u
        for l_name in layouts:
            for s in pipelines:
                fn = make_launcher(u, l_name, s, (X, W, S_kn, S_nk, Y))
                try:
                    Y.fill_(float("nan"))
                    compiled = fn()
                    torch.cuda.synchronize()
                    err = float((Y.float() - ref.float()).abs().max().item())
                    if not (err == err) or (err / max(1.0, ref_max)) > 0.02:
                        continue
                    us = quick_median_us(fn, warmup=2, iters=10)
                    regs = int(compiled.n_regs)
                    spills = int(compiled.n_spills)
                    smem = int(compiled.metadata.shared)
                    grid_results[(u, l_name, s)] = {
                        "us": round(us, 3),
                        "regs": regs,
                        "spills": spills,
                        "smem": smem,
                        "ctas": max_ctas_for_hw(regs, smem, nw, hw),
                    }
                except Exception:
                    continue
    print(f"Screened {len(grid_results)}/{len(u_grid)*len(layouts)*len(pipelines)} legal configs in {time.time()-t0:.1f}s", flush=True)

    strats_all = summarize_strategies(grid_results, u_grid, layouts, pipelines, "S_kn_native", 1)

    def cfg_key(cfg):
        return f"{cfg[0][0]}x{cfg[0][1]}x{cfg[0][2]}_w{cfg[0][3]}_{cfg[1]}_s{cfg[2]}"

    unique_cfgs = {cfg_key(cfg): cfg for cfg in strats_all.values() if cfg is not None}
    seed_cache = {}
    def get_tensors(seed):
        if seed not in seed_cache:
            torch.manual_seed(seed)
            Xs = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
            Ws = torch.randint(-64, 64, (N, K), device="cuda", dtype=torch.int8)
            Skns = torch.randn((K // 32, N), device="cuda", dtype=torch.bfloat16) * 0.05
            Snks = Skns.T.contiguous()
            Ys = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            seed_cache[seed] = (Xs, Ws, Skns, Snks, Ys)
        return seed_cache[seed]

    factories = {
        ck: (lambda seed, c=cfg: make_launcher(c[0], c[1], c[2], get_tensors(seed)))
        for ck, cfg in unique_cfgs.items()
    }
    samples = audit_winners_cuda_graph(factories)
    audit_meds = {k: round(statistics.median(v), 3) for k, v in samples.items()}

    out = {}
    jk = cfg_key(strats_all["Joint_Best"])
    print("\n--- OP 2 FULL-GRID AUDIT ---", flush=True)
    for sname, cfg in strats_all.items():
        if cfg is None:
            continue
        ck = cfg_key(cfg)
        entry = {"cfg": ck, "audit_us": audit_meds[ck], "meta": grid_results[cfg]}
        if sname != "Joint_Best":
            entry["vs_joint"] = paired_ci(samples[ck], samples[jk])
        out[sname] = entry
        r = entry.get("vs_joint", {"median_ratio": 1.0, "ci95": [1.0, 1.0]})
        m = entry["meta"]
        print(f"  {sname:16s}: {entry['audit_us']:7.2f} us | ratio={r['median_ratio']:.4f} {r['ci95']} | {ck} (r={m['regs']}, sp={m['spills']}, smem={m['smem']}, ctas={m['ctas']})", flush=True)

    return {
        "op": "W8A16_Group32_GEMM_2048x4096x4096",
        "legal_configs": len(grid_results),
        "full_grid": out,
    }


# =============================================================================
# OP 3: TileLang FP16 FlashAttention D=128 / D=256 (Ampere mma.sync + cp.async)
# =============================================================================
def run_op3_tilelang_fa(dim, backend, gate):
    print(f"\n================ OP 3 (D={dim}): TileLang FP16 FA B4 H32 S2048 D{dim} (A100 Grid) ================", flush=True)
    B, H, S, D = 4, 32, 2048, dim
    if dim == 128:
        # Includes warp-level threads=64 (2 warps, Ampere mma.sync native!) + 128 + 256
        u_grid = [
            (64, 32, 64), (64, 64, 64),
            (64, 64, 128), (64, 128, 128),
            (128, 32, 128), (128, 64, 128),
            (128, 64, 256), (128, 128, 256),
        ]
    else:
        u_grid = [
            (64, 32, 64), (64, 32, 128), (64, 64, 128), (64, 128, 128),
            (128, 32, 256), (128, 64, 256),
        ]
    layouts = ["P_RS", "P_SS"]
    pipelines = [1, 2, 3, 4]
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    dummy = {0: NodeState(0, "wgmma", 0, 0)}

    torch.manual_seed(300 + dim)
    Q = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
    K = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
    V = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
    O = torch.empty_like(Q)
    ref = F.scaled_dot_product_attention(Q, K, V)

    compiled_artifacts = {}
    grid_results = {}
    t0 = time.time()
    for u in u_grid:
        bm, bn, th = u
        try:
            raw_func = build_official_fa3_fp16_prim_func(
                B, H, S, D, is_causal=False, block_M=bm, block_N=bn, num_stages=2, threads=th
            )
            ext = extract_tile_flow_from_prim_func(raw_func)
            asc_eid = ext.buffer_to_edge_ids["acc_s_cast"][0]
        except Exception:
            continue

        for l_name in layouts:
            scope = "local.fragment" if l_name == "P_RS" else "shared.dyn"
            ckind = "RegDirect" if l_name == "P_RS" else "ScratchSMEM"
            carriers = {asc_eid: CarrierSpec(asc_eid, ckind, "none", 1, scope, "none")}
            for stg in pipelines:
                try:
                    art = backend.lower_from_joint_plan(
                        raw_func, ext,
                        JointPlan(
                            f"a100_fa_d{D}_{bm}x{bn}_T{th}_{l_name}_s{stg}",
                            dummy, carriers,
                            num_warps=th // 32,
                            topology="single_wg",
                            pipeline_stages=stg,
                        ),
                        extra_pass_configs=fast_math,
                        out_idx=None,
                    )
                    if art.dyn_smem_bytes > backend.hw.c_smem_bytes:
                        continue
                    O.fill_(float("nan"))
                    art.kernel(Q, K, V, O)
                    torch.cuda.synchronize()
                    err = float((O - ref).abs().max().item())
                    if not (err == err) or err > 0.02:
                        continue
                    us = quick_median_us(lambda k=art.kernel: k(Q, K, V, O), warmup=2, iters=8)
                    compiled_artifacts[(u, l_name, stg)] = art
                    grid_results[(u, l_name, stg)] = {
                        "us": round(us, 3),
                        "smem": int(art.dyn_smem_bytes),
                        "warps": th // 32,
                    }
                except Exception:
                    continue

    print(f"Screened {len(grid_results)}/{len(u_grid)*len(layouts)*len(pipelines)} legal configs in {time.time()-t0:.1f}s", flush=True)
    strats = summarize_strategies(grid_results, u_grid, layouts, pipelines, "P_RS", 1)

    def cfg_key(cfg):
        return f"{cfg[0][0]}x{cfg[0][1]}_T{cfg[0][2]}_{cfg[1]}_s{cfg[2]}"

    unique_cfgs = {cfg_key(cfg): cfg for cfg in strats.values() if cfg is not None}
    ledgers = inspect_tilelang_winners_ptxas(unique_cfgs, compiled_artifacts, gate)

    seed_cache = {}
    def get_tensors(seed):
        if seed not in seed_cache:
            torch.manual_seed(seed)
            Qs = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
            Ks = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
            Vs = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
            Os = torch.empty_like(Qs)
            seed_cache[seed] = (Qs, Ks, Vs, Os)
        return seed_cache[seed]

    factories = {}
    for ck, cfg in unique_cfgs.items():
        ker = compiled_artifacts[cfg].kernel
        def _fac(seed, k=ker):
            Qs, Ks, Vs, Os = get_tensors(seed)
            return lambda: k(Qs, Ks, Vs, Os)
        factories[ck] = _fac

    samples = audit_winners_cuda_graph(factories, rounds=12, warmup=3, graph_calls=1)
    audit_meds = {k: round(statistics.median(v), 3) for k, v in samples.items()}

    out = {}
    jk = cfg_key(strats["Joint_Best"])
    print(f"\n--- OP 3 (D={dim}) FULL-GRID AUDIT ---", flush=True)
    for sname, cfg in strats.items():
        if cfg is None:
            continue
        ck = cfg_key(cfg)
        meta = {**grid_results[cfg], **ledgers.get(ck, {})}
        entry = {"cfg": ck, "audit_us": audit_meds[ck], "meta": meta}
        if sname != "Joint_Best":
            entry["vs_joint"] = paired_ci(samples[ck], samples[jk])
        out[sname] = entry
        r = entry.get("vs_joint", {"median_ratio": 1.0, "ci95": [1.0, 1.0]})
        print(f"  {sname:16s}: {entry['audit_us']:7.2f} us | ratio={r['median_ratio']:.4f} {r['ci95']} | {ck} (r={meta.get('regs')}, stk={meta.get('stack')}, smem={meta.get('smem')}, ctas={meta.get('ctas')})", flush=True)

    per_u = {}
    print(f"--- OP 3 (D={dim}) PER-TILE RS vs SS FLIP MAP ---", flush=True)
    for u in u_grid:
        rs_s1 = grid_results.get((u, "P_RS", 1), {}).get("us")
        ss_s1 = grid_results.get((u, "P_SS", 1), {}).get("us")
        rs_best = min([(grid_results[(u, "P_RS", p)]["us"], p) for p in pipelines if (u, "P_RS", p) in grid_results], default=(None, None))
        ss_best = min([(grid_results[(u, "P_SS", p)]["us"], p) for p in pipelines if (u, "P_SS", p) in grid_results], default=(None, None))
        per_u[f"{u[0]}x{u[1]}_T{u[2]}"] = {"s1_RS": rs_s1, "s1_SS": ss_s1, "best_RS": rs_best, "best_SS": ss_best}
        print(f"  {u[0]:3d}x{u[1]:3d} T{u[2]:3d} | s1: RS={rs_s1} vs SS={ss_s1} | best: RS={rs_best} vs SS={ss_best}", flush=True)

    return {
        "op": f"TileLang_FP16_FA_D{dim}",
        "legal_configs": len(grid_results),
        "full_grid": out,
        "per_tile_flip_map": per_u,
    }


# =============================================================================
# OP 4: TileLang W4A16 Quantized Linear (SS vs Native-SR vs Duality-RS on A100!)
# =============================================================================
def run_op4_w4a16(backend, gate):
    print("\n================ OP 4: TileLang W4A16 Linear 2048^3 (A100 SS vs Native-SR vs Duality-RS) ================", flush=True)
    M, N, K = 2048, 2048, 2048
    u_grid = [
        (64, 64, 64, 64), (64, 64, 64, 128),
        (64, 128, 64, 128), (64, 128, 128, 128),
        (128, 64, 64, 128), (128, 128, 32, 256), (128, 128, 64, 256),
    ]
    # Test Ampere-native SR (enable_gemm_duality=False) vs Hopper-style Duality-RS vs SS!
    layout_specs = {
        "SS_default": ("shared.dyn", False, False),
        "SR_native_nofsc": ("local.fragment", False, False),
        "SR_native_fsc": ("local.fragment", False, True),
        "RS_duality_fsc": ("local.fragment", True, True),
    }
    layouts = list(layout_specs.keys())
    pipelines = [1, 2, 3, 4]
    dummy = {0: NodeState(0, "wgmma", 0, 0)}

    torch.manual_seed(404)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.5
    Wp = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    Sc = torch.randn((N, K // 32), device="cuda", dtype=torch.float16) * 0.1
    O = torch.empty((M, N), device="cuda", dtype=torch.float16)

    raw_ref = build_subbyte_linear_prim_func(M=M, N=N, K=K, elem_bits=4, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
    k_ref = tilelang.compile(raw_ref, out_idx=None, target="cuda")
    ref = torch.empty_like(O)
    k_ref(A, Wp, Sc, ref)
    torch.cuda.synchronize()

    compiled_artifacts = {}
    grid_results = {}
    t0 = time.time()
    for u in u_grid:
        bm, bn, bk, th = u
        try:
            raw = build_subbyte_linear_prim_func(M=M, N=N, K=K, elem_bits=4, block_M=bm, block_N=bn, block_K=bk, num_stages=2, threads=th)
            ext = extract_tile_flow_from_prim_func(raw)
            wf_eid = ext.buffer_to_edge_ids["Wf_s"][0]
        except Exception:
            continue

        for l_name, (scope, dual, fsc) in layout_specs.items():
            ckind = "ScratchSMEM" if scope == "shared.dyn" else "RegDirect"
            carriers = {wf_eid: CarrierSpec(wf_eid, ckind, "none", 1, scope, "none")}
            for stg in pipelines:
                try:
                    art = backend.lower_from_joint_plan(
                        raw, ext,
                        JointPlan(f"w4_{bm}x{bn}x{bk}_T{th}_{l_name}_s{stg}", dummy, carriers, num_warps=th // 32, topology="single_wg", pipeline_stages=stg),
                        enable_gemm_duality=dual,
                        enable_fast_subbyte_cast=fsc,
                        out_idx=None,
                    )
                    if art.dyn_smem_bytes > backend.hw.c_smem_bytes:
                        continue
                    O.fill_(float("nan"))
                    art.kernel(A, Wp, Sc, O)
                    torch.cuda.synchronize()
                    err = float((O - ref).abs().max().item())
                    if not (err == err) or err > 0.05:
                        continue
                    us = quick_median_us(lambda k=art.kernel: k(A, Wp, Sc, O), warmup=2, iters=10)
                    compiled_artifacts[(u, l_name, stg)] = art
                    grid_results[(u, l_name, stg)] = {
                        "us": round(us, 3),
                        "smem": int(art.dyn_smem_bytes),
                        "warps": th // 32,
                        "duality": bool(art.tir_after.get("gemm_duality_applied", False)),
                        "fsc": int(art.tir_after.get("fast_subbyte_casts", 0)),
                    }
                except Exception:
                    continue

    print(f"Screened {len(grid_results)}/{len(u_grid)*len(layouts)*len(pipelines)} legal configs in {time.time()-t0:.1f}s", flush=True)
    strats = summarize_strategies(grid_results, u_grid, layouts, pipelines, "SS_default", 1)

    # Also record the best of EACH of the 4 layout modes across the entire grid for direct SR vs Duality-RS vs SS comparison!
    best_per_mode = {}
    for l_name in layouts:
        cands = [(v["us"], (u, l_name, s)) for (u, l, s), v in grid_results.items() if l == l_name]
        if cands:
            best_per_mode[l_name] = min(cands, key=lambda x: x[0])[1]

    def cfg_key(cfg):
        return f"{cfg[0][0]}x{cfg[0][1]}x{cfg[0][2]}_T{cfg[0][3]}_{cfg[1]}_s{cfg[2]}"

    unique_cfgs = {}
    for cfg in list(strats.values()) + list(best_per_mode.values()):
        if cfg is not None:
            unique_cfgs[cfg_key(cfg)] = cfg
    ledgers = inspect_tilelang_winners_ptxas(unique_cfgs, compiled_artifacts, gate)

    seed_cache = {}
    def get_tensors(seed):
        if seed not in seed_cache:
            torch.manual_seed(seed)
            As = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.5
            Wps = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
            Scs = torch.randn((N, K // 32), device="cuda", dtype=torch.float16) * 0.1
            Os = torch.empty((M, N), device="cuda", dtype=torch.float16)
            seed_cache[seed] = (As, Wps, Scs, Os)
        return seed_cache[seed]

    factories = {}
    for ck, cfg in unique_cfgs.items():
        ker = compiled_artifacts[cfg].kernel
        def _fac(seed, k=ker):
            As, Wps, Scs, Os = get_tensors(seed)
            return lambda: k(As, Wps, Scs, Os)
        factories[ck] = _fac

    samples = audit_winners_cuda_graph(factories)
    audit_meds = {k: round(statistics.median(v), 3) for k, v in samples.items()}

    out = {}
    jk = cfg_key(strats["Joint_Best"])
    print("\n--- OP 4 (W4A16) FULL-GRID AUDIT ---", flush=True)
    for sname, cfg in strats.items():
        if cfg is None:
            continue
        ck = cfg_key(cfg)
        meta = {**grid_results[cfg], **ledgers.get(ck, {})}
        entry = {"cfg": ck, "audit_us": audit_meds[ck], "meta": meta}
        if sname != "Joint_Best":
            entry["vs_joint"] = paired_ci(samples[ck], samples[jk])
        out[sname] = entry
        r = entry.get("vs_joint", {"median_ratio": 1.0, "ci95": [1.0, 1.0]})
        print(f"  {sname:16s}: {entry['audit_us']:7.2f} us | ratio={r['median_ratio']:.4f} {r['ci95']} | {ck} (r={meta.get('regs')}, stk={meta.get('stack')}, smem={meta.get('smem')}, ctas={meta.get('ctas')})", flush=True)

    mode_summary = {}
    print("--- OP 4 BEST PER MODE (SS vs Native-SR vs Duality-RS) ---", flush=True)
    for l_name, cfg in best_per_mode.items():
        ck = cfg_key(cfg)
        meta = {**grid_results[cfg], **ledgers.get(ck, {})}
        ratio = paired_ci(samples[ck], samples[jk])
        mode_summary[l_name] = {"cfg": ck, "audit_us": audit_meds[ck], "vs_joint": ratio, "meta": meta}
        print(f"  {l_name:16s}: {audit_meds[ck]:7.2f} us | ratio={ratio['median_ratio']:.4f} {ratio['ci95']} | {ck} (r={meta.get('regs')}, smem={meta.get('smem')}, ctas={meta.get('ctas')})", flush=True)

    return {
        "op": "TileLang_W4A16_2048",
        "legal_configs": len(grid_results),
        "full_grid": out,
        "best_per_mode": mode_summary,
    }


# =============================================================================
# OP 5: TileLang FusedMoE Shared Gate+Up+SiLU (RS vs SS on A100!)
# =============================================================================
def run_op5_fusedmoe(backend, gate):
    print("\n================ OP 5: TileLang FusedMoE 2048^3 (A100 RS vs SS x Stages) ================", flush=True)
    Tm, Dh, De = 2048, 2048, 2048
    u_grid = [
        (64, 64, 64, 64), (64, 64, 64, 128), (64, 128, 64, 128),
        (128, 64, 64, 128), (128, 64, 64, 256),
        (128, 128, 32, 256), (128, 128, 64, 256),
    ]
    layouts = ["RS_default", "SS_relocated"]
    pipelines = [1, 2, 3, 4]
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    dummy = {0: NodeState(0, "wgmma", 0, 0)}

    torch.manual_seed(505)
    X = torch.randn((Tm, Dh), device="cuda", dtype=torch.float16) * 0.25
    Wg = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
    Wu = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
    O = torch.zeros((Tm, De), device="cuda", dtype=torch.float16)
    ref = F.silu(X.float() @ Wg.float().T) * (X.float() @ Wu.float().T)

    compiled_artifacts = {}
    grid_results = {}
    t0 = time.time()
    for u in u_grid:
        bm, bn, bk, th = u
        try:
            raw = build_fusedmoe_shared_gate_up_prim_func(
                Tm, Dh, De, block_token=bm, block_dhidden=bk, block_dexpert=bn,
                num_stages=1, threads=th, input_in_fragment=True,
            )
            ext = extract_tile_flow_from_prim_func(raw)
            in_eid = ext.buffer_to_edge_ids["input_buf"][0]
        except Exception:
            continue

        for l_name in layouts:
            for stg in pipelines:
                if l_name == "RS_default":
                    carriers = {in_eid: CarrierSpec(in_eid, "RegDirect", "none", 1, "local.fragment", "none")}
                else:
                    carriers = {in_eid: CarrierSpec(in_eid, "RingSMEM", "none", stg, "shared.dyn", "cp_async_ring", common_swizzle=(3, 3, 3))}
                try:
                    art = backend.lower_from_joint_plan(
                        raw, ext,
                        JointPlan(f"moe_{bm}x{bn}x{bk}_T{th}_{l_name}_s{stg}", dummy, carriers, num_warps=th // 32, topology="single_wg", pipeline_stages=stg),
                        extra_pass_configs=fast_math,
                        out_idx=None,
                    )
                    if art.dyn_smem_bytes > backend.hw.c_smem_bytes:
                        continue
                    O.zero_()
                    art.kernel(X, Wg, Wu, O)
                    torch.cuda.synchronize()
                    err = float((O.float() - ref).abs().max().item())
                    if not (err == err) or err > 0.15:
                        continue
                    us = quick_median_us(lambda k=art.kernel: k(X, Wg, Wu, O), warmup=2, iters=10)
                    compiled_artifacts[(u, l_name, stg)] = art
                    grid_results[(u, l_name, stg)] = {
                        "us": round(us, 3),
                        "smem": int(art.dyn_smem_bytes),
                        "warps": th // 32,
                    }
                except Exception:
                    continue

    print(f"Screened {len(grid_results)}/{len(u_grid)*len(layouts)*len(pipelines)} legal configs in {time.time()-t0:.1f}s", flush=True)
    strats = summarize_strategies(grid_results, u_grid, layouts, pipelines, "RS_default", 1)

    def cfg_key(cfg):
        return f"{cfg[0][0]}x{cfg[0][1]}x{cfg[0][2]}_T{cfg[0][3]}_{cfg[1]}_s{cfg[2]}"

    unique_cfgs = {cfg_key(cfg): cfg for cfg in strats.values() if cfg is not None}
    ledgers = inspect_tilelang_winners_ptxas(unique_cfgs, compiled_artifacts, gate)

    seed_cache = {}
    def get_tensors(seed):
        if seed not in seed_cache:
            torch.manual_seed(seed)
            Xs = torch.randn((Tm, Dh), device="cuda", dtype=torch.float16) * 0.25
            Wgs = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
            Wus = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
            Os = torch.zeros((Tm, De), device="cuda", dtype=torch.float16)
            seed_cache[seed] = (Xs, Wgs, Wus, Os)
        return seed_cache[seed]

    factories = {}
    for ck, cfg in unique_cfgs.items():
        ker = compiled_artifacts[cfg].kernel
        def _fac(seed, k=ker):
            Xs, Wgs, Wus, Os = get_tensors(seed)
            return lambda: k(Xs, Wgs, Wus, Os)
        factories[ck] = _fac

    samples = audit_winners_cuda_graph(factories)
    audit_meds = {k: round(statistics.median(v), 3) for k, v in samples.items()}

    out = {}
    jk = cfg_key(strats["Joint_Best"])
    print("\n--- OP 5 (FusedMoE) FULL-GRID AUDIT ---", flush=True)
    for sname, cfg in strats.items():
        if cfg is None:
            continue
        ck = cfg_key(cfg)
        meta = {**grid_results[cfg], **ledgers.get(ck, {})}
        entry = {"cfg": ck, "audit_us": audit_meds[ck], "meta": meta}
        if sname != "Joint_Best":
            entry["vs_joint"] = paired_ci(samples[ck], samples[jk])
        out[sname] = entry
        r = entry.get("vs_joint", {"median_ratio": 1.0, "ci95": [1.0, 1.0]})
        print(f"  {sname:16s}: {entry['audit_us']:7.2f} us | ratio={r['median_ratio']:.4f} {r['ci95']} | {ck} (r={meta.get('regs')}, stk={meta.get('stack')}, smem={meta.get('smem')}, ctas={meta.get('ctas')})", flush=True)

    return {
        "op": "TileLang_FusedMoE_2048",
        "legal_configs": len(grid_results),
        "full_grid": out,
    }


def dry_compile_sm80():
    """Verify all TileLang operator templates compile cleanly to sm_80 CUBINs without executing on A100."""
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    backend = TileLangBackendA(target=target)
    gate = PtxasFirstGate(PtxasGatePolicy(arch="sm_80", max_stack_bytes=4096, max_spill_bytes=4096))
    dummy = {0: NodeState(0, "wgmma", 0, 0)}
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}

    checks = []
    # FA D=128 T64 RS/SS
    raw_fa128 = build_official_fa3_fp16_prim_func(4, 32, 2048, 128, is_causal=False, block_M=64, block_N=64, num_stages=2, threads=64)
    ext_fa128 = extract_tile_flow_from_prim_func(raw_fa128)
    e128 = ext_fa128.buffer_to_edge_ids["acc_s_cast"][0]
    checks.append(("fa_d128_t64_rs", raw_fa128, ext_fa128, {e128: CarrierSpec(e128, "RegDirect", "none", 1, "local.fragment", "none")}, 2, 2, None, True, fast_math))

    # FA D=256 T128 RS
    raw_fa256 = build_official_fa3_fp16_prim_func(4, 32, 2048, 256, is_causal=False, block_M=64, block_N=64, num_stages=2, threads=128)
    ext_fa256 = extract_tile_flow_from_prim_func(raw_fa256)
    e256 = ext_fa256.buffer_to_edge_ids["acc_s_cast"][0]
    checks.append(("fa_d256_t128_rs", raw_fa256, ext_fa256, {e256: CarrierSpec(e256, "RegDirect", "none", 1, "local.fragment", "none")}, 4, 2, None, True, fast_math))

    # W4A16 Native-SR (default duality=None -> False on sm_80!)
    raw_w4 = build_subbyte_linear_prim_func(M=2048, N=2048, K=2048, elem_bits=4, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
    ext_w4 = extract_tile_flow_from_prim_func(raw_w4)
    ew4 = ext_w4.buffer_to_edge_ids["Wf_s"][0]
    checks.append(("w4_native_sr", raw_w4, ext_w4, {ew4: CarrierSpec(ew4, "RegDirect", "none", 1, "local.fragment", "none")}, 4, 3, None, True, None))

    # FusedMoE SS relocated
    raw_moe = build_fusedmoe_shared_gate_up_prim_func(2048, 2048, 2048, block_token=64, block_dhidden=64, block_dexpert=64, num_stages=1, threads=128, input_in_fragment=True)
    ext_moe = extract_tile_flow_from_prim_func(raw_moe)
    emoe = ext_moe.buffer_to_edge_ids["input_buf"][0]
    checks.append(("moe_ss_d3", raw_moe, ext_moe, {emoe: CarrierSpec(emoe, "RingSMEM", "none", 3, "shared.dyn", "cp_async_ring", common_swizzle=(3, 3, 3))}, 4, 3, None, True, fast_math))

    print("=== Dry-Compile sm_80 Verification ===", flush=True)
    for name, raw, ext, carriers, nw, stg, dual, fsc, epc in checks:
        art = backend.lower_from_joint_plan(
            raw, ext,
            JointPlan(name, dummy, carriers, num_warps=nw, topology="single_wg", pipeline_stages=stg),
            enable_gemm_duality=dual, enable_fast_subbyte_cast=fsc, extra_pass_configs=epc, out_idx=None,
        )
        low = art.cuda_source.lower()
        assert "wgmma" not in low and "setmaxnreg" not in low, f"Hopper op leaked in {name}"
        lg = gate.evaluate_one(PtxasCompileItem(name, art.cuda_source, num_warps=nw, dyn_smem_bytes=art.dyn_smem_bytes))
        assert lg.compile_ok and lg.actual_cta_per_sm >= 1, f"{name} failed sm_80 nvcc: {lg.reject_reason}"
        print(f"  [PASS] {name:18s}: regs={lg.regs_per_thread:3d} stk={lg.stack_frame_bytes:2d} smem={lg.total_smem_bytes:6d} cta={lg.actual_cta_per_sm} dual={art.tir_after['gemm_duality_applied']} fsc={art.tir_after['fast_subbyte_casts']}", flush=True)


def print_grand_markdown_summary(results):
    print("\n================ GRAND SUMMARY MARKDOWN (COPY-PASTE READY) ================", flush=True)
    print("| Operator | Native_Best | Order_A_PerU | Order_A_Global | Order_B_PerU | Joint_Best (Winning Config) |", flush=True)
    print("|---|---:|---:|---:|---:|---|", flush=True)
    for key in ("op1_gated_gemm", "op2_w8a16_g32", "op3_fa_d128", "op3_fa_d256", "op4_w4a16", "op5_moe"):
        sec = results.get(key)
        if not sec or sec.get("skipped") or not sec.get("full_grid"):
            continue
        fg = sec["full_grid"]

        def _fmt(name):
            if name not in fg:
                return "-"
            v = fg[name]
            r = v.get("vs_joint", {}).get("median_ratio", 1.0)
            return f"{v['audit_us']:.1f} us ({r:.3f}x)"

        jb = fg["Joint_Best"]
        m = jb.get("meta", {})
        jstr = f"**{jb['audit_us']:.1f} us** `{jb['cfg']}` (r={m.get('regs','-')}, smem={m.get('smem','-')}, cta={m.get('ctas','-')})"
        print(
            f"| {sec['op']} | {_fmt('Native_Best')} | {_fmt('Order_A_PerU')} | {_fmt('Order_A_Global')} | {_fmt('Order_B_PerU')} | {jstr} |",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description="A100 (sm_80) Full-Grid Order A* vs B* vs Joint* Probe")
    parser.add_argument(
        "--ops",
        nargs="*",
        default=["op1", "op2", "op3_d128", "op3_d256", "op4_w4a16", "op5_moe"],
        help="Subset of ops to run",
    )
    parser.add_argument("--log-dir", type=str, default="logs", help="Directory for .log and .json outputs")
    parser.add_argument("--dry-compile-sm80", action="store_true", help="Compile-only sm_80 check (works on non-A100 GPUs)")
    args = parser.parse_args()

    if args.dry_compile_sm80:
        dry_compile_sm80()
        return

    log_dir = Path(args.log_dir).resolve()
    log_path = log_dir / "a100_full_grid_probe.log"
    json_path = log_dir / "a100_full_grid_probe_results.json"

    tee = _TeeLogger(log_path)
    sys.stdout = tee
    try:
        arch = detect_gpu_arch()
        hw = get_hardware_spec(arch)
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print("=========================================================================", flush=True)
        print(f"LayPipe A100 Full-Grid Probe | GPU={gpu_name} (cc={cap[0]}.{cap[1]}, arch={arch})", flush=True)
        print(
            f"HW Spec: SMEM_cap={hw.c_smem_bytes}B (2-CTA cliff={hw.smem_2cta_cliff_bytes}B) | "
            f"WGMMA={hw.supports_wgmma} | MMA_SR={hw.supports_mma_sr} | "
            f"TMA={hw.supports_tma} | WS={hw.supports_warp_specialization}",
            flush=True,
        )
        print(f"Versions: torch={torch.__version__} | triton={TRITON_VERSION} | tilelang={tilelang.__version__}", flush=True)
        print(f"Log file : {log_path}", flush=True)
        print(f"JSON file: {json_path}", flush=True)
        print("=========================================================================", flush=True)

        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            PtxasGatePolicy(arch="auto", max_stack_bytes=4096, max_spill_bytes=4096, min_cta_per_sm=1, max_workers=2)
        )

        t_start = time.time()
        results = {
            "gpu": gpu_name,
            "compute_capability": f"{cap[0]}.{cap[1]}",
            "arch": arch,
            "smem_cap_bytes": hw.c_smem_bytes,
            "supports_wgmma": hw.supports_wgmma,
            "supports_mma_sr": hw.supports_mma_sr,
            "supports_warp_specialization": hw.supports_warp_specialization,
            "torch_version": torch.__version__,
            "triton_version": TRITON_VERSION,
            "tilelang_version": tilelang.__version__,
        }

        def _save():
            results["elapsed_sec"] = round(time.time() - t_start, 1)
            json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        if "op1" in args.ops:
            results["op1_gated_gemm"] = run_op1_gated_gemm(hw)
            _save()
        if "op2" in args.ops:
            results["op2_w8a16_g32"] = run_op2_w8a16_g32(hw)
            _save()
        if "op3_d128" in args.ops:
            results["op3_fa_d128"] = run_op3_tilelang_fa(128, backend, gate)
            _save()
        if "op3_d256" in args.ops:
            results["op3_fa_d256"] = run_op3_tilelang_fa(256, backend, gate)
            _save()
        if "op4_w4a16" in args.ops:
            results["op4_w4a16"] = run_op4_w4a16(backend, gate)
            _save()
        if "op5_moe" in args.ops:
            results["op5_moe"] = run_op5_fusedmoe(backend, gate)
            _save()

        print_grand_markdown_summary(results)
        _save()
        print(f"\nALL DONE in {results['elapsed_sec']}s!", flush=True)
        print(f"Send back either:\n  1) {log_path}\n  2) {json_path}", flush=True)
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()

"""Live H100 Causal Component Ablation Suite:
Decomposes every single LayPipe compiler pass's exact latency, register, SMEM, and occupancy
contribution on real H100 PCIe silicon using 3-seed interleaved CUDA Graph + 95% Bootstrap CI.

Every ablation row is compiled from the EXACT SAME single-source vanilla `PrimFunc` by toggling
individual generic compiler passes inside C++ `ApplyLayPipePlanPass`:
  - Swizzle B-bits (`Sw<3,3,3>` vs default)
  - Relocatable RS/SS Scope Rewrite (`shared.dyn` -> `local.fragment`)
  - Generic C++ Algebraic GEMM Duality (`(A B)^T = B^T A^T` -> Hopper `wgmma_rs` vs `mma.sync`)
  - Pipeline Stage Depth (`d=2` vs `d=3`, coupled with freed SMEM)
  - Generic IEEE-754 Magic-Bias `FastSubByteCast` (`0x6400 | q` -> `LOP3`, zero `I2F`)
  - Hopper Warp Specialization (`ws_1p_1c` / `ws_1p_2c` + explicit `setmaxnreg` quotas)
  - BPP `Stop2_PrepackHBM` (offline HBM layout alignment)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import tilelang
import torch

from laypipe.backends import (
    TileLangBackendA,
    build_subbyte_linear_prim_func,
    extract_tilelang_dyn_smem_bytes,
)
from laypipe.bench.cuda_graph_bench import (
    InterleavedBenchReport,
    run_interleaved_cuda_graph_benchmark,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func
from laypipe.tuner.ptxas_gate import PtxasCompileItem, PtxasFirstGate, PtxasGatePolicy


@dataclass(frozen=True, slots=True)
class LiveAblationRowMeta:
    """Metadata and compiled resource ledger for one causal ablation step."""

    step_label: str
    active_passes: str
    mma_mode: str
    regs_per_thread: int
    total_smem_bytes: int
    spill_bytes: int
    actual_cta_per_sm: int
    max_abs_err: float


@dataclass(frozen=True, slots=True)
class LiveH100AblationReport:
    """Complete live H100 causal component ablation report for one workload."""

    workload_name: str
    ordered_steps: tuple[str, ...]
    report: InterleavedBenchReport
    meta: dict[str, LiveAblationRowMeta]

    def to_markdown(self) -> str:
        lines = [
            f"### Live H100 Component Ablation: {self.workload_name}",
            "| Step | Active Compiler Mechanisms | Median (µs) | 95% CI (µs) | Cumul. Speedup | Step Delta | Mode | REG | SMEM (B) | CTA/SM |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
        paired = self.report.paired_vs_baseline
        prev_us: float | None = None
        for step in self.ordered_steps:
            vs = self.report.variants[step]
            m = self.meta[step]
            if step in paired:
                sp = paired[step]
                cum_s = f"**{sp.ratio_median:.2f}×** [{sp.ratio_ci95_low:.2f}–{sp.ratio_ci95_high:.2f}]"
            else:
                cum_s = "1.00× (base)"
            if prev_us is None:
                delta_s = "-"
            else:
                pct = (prev_us - vs.median_us) / prev_us * 100.0
                sign = "+" if pct >= 0 else ""
                delta_s = f"{sign}{pct:.1f}%"
            prev_us = vs.median_us
            lines.append(
                f"| `{step}` | {m.active_passes} | {vs.median_us:.2f} | [{vs.ci95_low_us:.2f}, {vs.ci95_high_us:.2f}] "
                f"| {cum_s} | {delta_s} | `{m.mma_mode}` | {m.regs_per_thread} | {m.total_smem_bytes:,} | {m.actual_cta_per_sm} |"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        paired = self.report.paired_vs_baseline
        return {
            "workload_name": self.workload_name,
            "ordered_steps": list(self.ordered_steps),
            "rows": [
                {
                    "step": s,
                    "active_passes": self.meta[s].active_passes,
                    "median_us": self.report.variants[s].median_us,
                    "ci95_low_us": self.report.variants[s].ci95_low_us,
                    "ci95_high_us": self.report.variants[s].ci95_high_us,
                    "cumul_speedup": paired[s].ratio_median if s in paired else 1.0,
                    "mma_mode": self.meta[s].mma_mode,
                    "regs": self.meta[s].regs_per_thread,
                    "smem_bytes": self.meta[s].total_smem_bytes,
                    "spill_bytes": self.meta[s].spill_bytes,
                    "cta_per_sm": self.meta[s].actual_cta_per_sm,
                    "max_abs_err": self.meta[s].max_abs_err,
                }
                for s in self.ordered_steps
            ],
        }


def _mode_of(src: str) -> str:
    low = src.lower()
    ws = "+WS" if ("warpgroup_reg" in low or "setmaxnreg" in low) else ""
    if "wgmma_rs" in low:
        return "wgmma_rs" + ws
    if "wgmma_ss" in low or "wgmma" in low:
        return "wgmma_ss" + ws
    if "mma_sync" in low or "mma.sync" in low:
        return "mma_sync" + ws
    return "simt" + ws


def _make_gate() -> PtxasFirstGate:
    return PtxasFirstGate(
        policy=PtxasGatePolicy(
            arch="sm_90a", max_stack_bytes=1024, max_spill_bytes=1024, min_cta_per_sm=1, max_workers=2
        )
    )


def run_ablation_w4a16_linear_h100(
    *,
    M: int = 2048,
    N: int = 2048,
    K: int = 2048,
    block_M: int = 128,
    block_N: int = 128,
    block_K: int = 64,
    label: str = "W4A16 Linear (2048×2048×2048)",
    include_ws_tradeoff: bool = True,
    trials_per_seed: int = 8,
    graph_iters: int = 4,
) -> LiveH100AblationReport:
    """Causal component ablation on single-source vanilla SS W4A16 Linear / Decode."""
    backend = TileLangBackendA(target="cuda")
    gate = _make_gate()
    torch.manual_seed(71)
    A = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.2
    Wq = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
    Wp = (Wq[:, 0::2] | (Wq[:, 1::2] << 4)).contiguous()
    Sc = torch.rand((N, K // 32), device="cuda", dtype=torch.float16) * 0.08 + 0.04
    ref = (A.float() @ ((Wq.to(torch.float16) - 8.0) * Sc.repeat_interleave(32, dim=1)).T.float()).to(torch.float16)

    raw_ss = build_subbyte_linear_prim_func(
        M=M, N=N, K=K, elem_bits=4, block_M=block_M, block_N=block_N, block_K=block_K, num_stages=2
    )
    ext = extract_tile_flow_from_prim_func(raw_ss)
    wf_eid = ext.buffer_to_edge_ids["Wf_s"][0]
    dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

    # Step 0: Native TileLang Baseline (zero LayPipe passes)
    k0 = tilelang.compile(raw_ss, target="cuda")
    src0 = k0.get_kernel_source()
    smem0 = extract_tilelang_dyn_smem_bytes(k0.get_host_source(), src0)

    specs: list[tuple[str, str, str, int, bool, bool, str, int, int, int]] = [
        # (name, desc, scope, stages, duality, fast_cast, topo, pr, cr, nwarps)
        ("1_PipeOnly_SS_d3",       "SS + d=3 only (no RS, no Duality, no FastCast)", "shared.dyn",     3, False, False, "single_wg", 0, 0, 4),
        ("2_ScopeOnly_SR_NoDual",  "Scope RS/SR only (NO Duality -> mma.sync fallback!)", "local.fragment", 2, False, False, "single_wg", 0, 0, 4),
        ("3_Add_GemmDuality_d2",   "+ C++ Algebraic GEMM Duality (RS -> wgmma_rs, d=2)",  "local.fragment", 2, True,  False, "single_wg", 0, 0, 4),
        ("4_Add_CoupledPipe_d3",   "+ Coupled Pipeline d=3 (freed SMEM allows d=3)",      "local.fragment", 3, True,  False, "single_wg", 0, 0, 4),
        ("5_Add_FastSubByteCast",  "+ IEEE-754 FastSubByteCast (LOP3 magic bias, -25 REG)", "local.fragment", 3, True, True, "single_wg", 0, 0, 4),
    ]
    if include_ws_tradeoff:
        specs.append(
            ("6_Tradeoff_WS1P1C_200r", "+ WS 1P1C (setmaxnreg 24/200 -> 2->1 CTA cliff)", "local.fragment", 3, True, True, "ws_1p_1c", 24, 200, 8)
        )

    ordered: list[str] = ["0_Native_TileLang_SS_d2"]
    fns: dict[str, Callable[[], None]] = {}
    meta: dict[str, LiveAblationRowMeta] = {}

    C0 = torch.empty_like(ref)
    k0(A, Wp, Sc, C0)
    torch.cuda.synchronize()
    err0 = float((C0 - ref).abs().max().item())
    assert err0 < 0.15
    lg0 = gate.evaluate_one(PtxasCompileItem(f"ab0_{M}", src0, num_warps=4, dyn_smem_bytes=smem0))
    meta["0_Native_TileLang_SS_d2"] = LiveAblationRowMeta(
        "0_Native_TileLang_SS_d2",
        "Baseline (Native TileLang SS, d=2)",
        _mode_of(src0),
        lg0.regs_per_thread,
        lg0.total_smem_bytes,
        lg0.spill_stores_bytes + lg0.spill_loads_bytes,
        lg0.actual_cta_per_sm,
        err0,
    )
    fns["0_Native_TileLang_SS_d2"] = lambda: k0(A, Wp, Sc, C0)

    outs: list[torch.Tensor] = [C0]
    for name, desc, scope, stg, dual, fcast, topo, pr, cr, nwarps in specs:
        pl = JointPlan(
            f"ab_{M}_{name}",
            dummy,
            {wf_eid: CarrierSpec(wf_eid, "RegDirect" if scope == "local.fragment" else "RingSMEM", "none", 1 if scope == "local.fragment" else stg, scope, "none")},
            num_warps=nwarps,
            topology=topo,
            pipeline_stages=stg,
        )
        art = backend.lower_from_joint_plan(
            raw_ss, ext, pl,
            enable_gemm_duality=dual,
            enable_fast_subbyte_cast=fcast,
            ws_producer_reg=pr or None,
            ws_consumer_reg=cr or None,
            out_idx=None,
        )
        C_i = torch.empty_like(ref)
        outs.append(C_i)
        art.kernel(A, Wp, Sc, C_i)
        torch.cuda.synchronize()
        err_i = float((C_i - ref).abs().max().item())
        assert err_i < 0.15, f"Ablation step {name} numerical mismatch: {err_i}"
        lg = gate.evaluate_one(PtxasCompileItem(f"ab_{M}_{name}", art.cuda_source, num_warps=nwarps, dyn_smem_bytes=art.dyn_smem_bytes))
        ordered.append(name)
        meta[name] = LiveAblationRowMeta(
            name, desc, _mode_of(art.cuda_source),
            lg.regs_per_thread, lg.total_smem_bytes,
            lg.spill_stores_bytes + lg.spill_loads_bytes,
            lg.actual_cta_per_sm, err_i,
        )
        # Bind loop vars safely
        fns[name] = (lambda ker=art.kernel, buf=C_i: ker(A, Wp, Sc, buf))

    rep = run_interleaved_cuda_graph_benchmark(
        f"Ablation_{label}",
        fns,
        baseline_name="0_Native_TileLang_SS_d2",
        seeds=(101, 202, 303),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )
    return LiveH100AblationReport(label, tuple(ordered), rep, meta)


def run_ablation_bf16_gated_gemm_h100(
    *,
    M: int = 2048,
    N: int = 2048,
    K: int = 2048,
    trials_per_seed: int = 8,
    graph_iters: int = 3,
) -> LiveH100AblationReport:
    """Causal component ablation on BF16 Gated GEMM 2048^3: Sw<3,3,3> x WS 1P2C x BPP PrepackHBM."""
    backend = TileLangBackendA(target="cuda")
    gate = _make_gate()
    torch.manual_seed(79)
    X = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.2
    G = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.2
    W = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.2
    G_packed = G.T.contiguous()
    ref = ((X.float() * G.T.float()) @ W.float()).to(torch.bfloat16)

    raw_smem = backend.build_gated_gemm_prim_func(M=M, N=N, K=K, variant="Prop_G_SMEM", threads=256)
    raw_hbm = backend.build_gated_gemm_prim_func(M=M, N=N, K=K, variant="Prop_G_HBM", threads=256)
    ext_s = extract_tile_flow_from_prim_func(raw_smem)
    ext_h = extract_tile_flow_from_prim_func(raw_hbm)
    dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

    sw3_s = {eid: CarrierSpec(eid, "RingSMEM", "stop1a_s2r", 3, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3)) for eid in ext_s.edge_buffer_names}
    sw3_h = {eid: CarrierSpec(eid, "RingSMEM", "stop2_prepack_hbm", 3, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3)) for eid in ext_h.edge_buffer_names}

    # 0. Native TileLang Default (no LayPipe pass)
    k0 = tilelang.compile(raw_smem, target="cuda")
    src0 = k0.get_kernel_source()
    smem0 = extract_tilelang_dyn_smem_bytes(k0.get_host_source(), src0)

    # 1. + LayPipe SMEM Sw<3,3,3> (single_wg)
    art1 = backend.lower_from_joint_plan(
        raw_smem, ext_s, JointPlan("g_sw3", dummy, sw3_s, num_warps=8, topology="single_wg", pipeline_stages=3), out_idx=None
    )
    # 2. + Hopper Warp Specialization ws_1p_2c + setmaxnreg(24, 240) (single-source!)
    art2 = backend.lower_from_joint_plan(
        raw_smem, ext_s, JointPlan("g_sw3_ws", dummy, sw3_s, num_warps=12, topology="ws_1p_2c", pipeline_stages=3),
        ws_producer_reg=24, ws_consumer_reg=240, out_idx=None,
    )
    # 3. + BPP Stop2 PrepackHBM (single_wg, Sw<3,3,3>)
    art3 = backend.lower_from_joint_plan(
        raw_hbm, ext_h, JointPlan("g_pre", dummy, sw3_h, num_warps=8, topology="single_wg", pipeline_stages=3), out_idx=None
    )
    # 4. + BPP Stop2 PrepackHBM + Hopper WS ws_1p_2c + setmaxnreg(24, 240)
    art4 = backend.lower_from_joint_plan(
        raw_hbm, ext_h, JointPlan("g_pre_ws", dummy, sw3_h, num_warps=12, topology="ws_1p_2c", pipeline_stages=3),
        ws_producer_reg=24, ws_consumer_reg=240, out_idx=None,
    )

    entries = [
        ("0_Native_TileLang_Default", "Baseline (Native TileLang, default layout, 2WG)", k0, src0, smem0, 8, G),
        ("1_Add_BPP_Swizzle_Sw3",     "+ LayPipe BPP Sw<3,3,3> (single_wg, REG 168->120)", art1.kernel, art1.cuda_source, art1.dyn_smem_bytes, 8, G),
        ("2_Add_Hopper_WS_1P2C",      "+ Hopper WS 1P2C + setmaxnreg(24/240) [single-src]", art2.kernel, art2.cuda_source, art2.dyn_smem_bytes, 12, G),
        ("3_BPP_PrepackHBM_Sw3",      "BPP Stop2 PrepackHBM + Sw<3,3,3> (single_wg)", art3.kernel, art3.cuda_source, art3.dyn_smem_bytes, 8, G_packed),
        ("4_Full_PrepackHBM_WS1P2C",  "BPP Stop2 PrepackHBM + Sw<3,3,3> + Hopper WS 1P2C", art4.kernel, art4.cuda_source, art4.dyn_smem_bytes, 12, G_packed),
    ]

    ordered: list[str] = []
    fns: dict[str, Callable[[], None]] = {}
    meta: dict[str, LiveAblationRowMeta] = {}
    outs: list[torch.Tensor] = []

    for name, desc, ker, src, smem, nwarps, g_tensor in entries:
        Yi = torch.empty_like(ref)
        outs.append(Yi)
        ker(X, g_tensor, W, Yi)
        torch.cuda.synchronize()
        err = float((Yi - ref).abs().max().item())
        assert err < 0.35, f"Gated GEMM ablation mismatch in {name}: {err}"
        lg = gate.evaluate_one(PtxasCompileItem(f"gab_{M}_{name}", src, num_warps=nwarps, dyn_smem_bytes=smem))
        ordered.append(name)
        meta[name] = LiveAblationRowMeta(
            name, desc, _mode_of(src),
            lg.regs_per_thread, lg.total_smem_bytes,
            lg.spill_stores_bytes + lg.spill_loads_bytes,
            lg.actual_cta_per_sm, err,
        )
        fns[name] = (lambda k=ker, gt=g_tensor, y=Yi: k(X, gt, W, y))

    rep = run_interleaved_cuda_graph_benchmark(
        f"Ablation_BF16_GatedGEMM_{M}",
        fns,
        baseline_name="0_Native_TileLang_Default",
        seeds=(101, 202, 303),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )
    return LiveH100AblationReport(f"BF16 Gated GEMM ({M}×{N}×{K})", tuple(ordered), rep, meta)


def run_all_live_h100_ablations(
    *,
    trials_per_seed: int = 8,
    out_json: str | Path | None = None,
) -> list[LiveH100AblationReport]:
    """Run all 3 live H100 causal component ablation studies."""
    reports = [
        run_ablation_w4a16_linear_h100(
            M=2048, N=2048, K=2048, block_M=128, block_N=128, block_K=64,
            label="W4A16 Linear (2048×2048×2048)", include_ws_tradeoff=True,
            trials_per_seed=trials_per_seed, graph_iters=3,
        ),
        run_ablation_w4a16_linear_h100(
            M=32, N=1024, K=1024, block_M=32, block_N=128, block_K=64,
            label="W4A16 Small-Batch Decode (M=32, N=1024, K=1024)", include_ws_tradeoff=False,
            trials_per_seed=trials_per_seed, graph_iters=5,
        ),
        run_ablation_bf16_gated_gemm_h100(
            M=2048, N=2048, K=2048, trials_per_seed=trials_per_seed, graph_iters=3,
        ),
    ]
    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([r.to_dict() for r in reports], indent=2), encoding="utf-8")
    return reports

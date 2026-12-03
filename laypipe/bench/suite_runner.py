"""End-to-end LayPipe H100 benchmark suite runner & Markdown/JSON report exporter."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from laypipe.backends import TileLangBackendA
from laypipe.bench.cuda_graph_bench import (
    InterleavedBenchReport,
    run_interleaved_cuda_graph_benchmark,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState
from laypipe.tuner import PtxasCompileItem, PtxasFirstGate, PtxasGatePolicy, PtxasResourceLedger


@dataclass(frozen=True, slots=True)
class SuiteBenchmarkResult:
    """Combines 3-seed CUDA Graph CI timings with real nvcc/cuobjdump resource ledgers."""

    bench_report: InterleavedBenchReport
    ledgers: dict[str, PtxasResourceLedger]
    max_abs_errors: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "bench_report": self.bench_report.to_dict(),
            "ledgers": {
                k: {
                    "compile_ok": v.compile_ok,
                    "regs_per_thread": v.regs_per_thread,
                    "stack_frame_bytes": v.stack_frame_bytes,
                    "spill_stores_bytes": v.spill_stores_bytes,
                    "static_smem_bytes": v.static_smem_bytes,
                    "total_smem_bytes": v.total_smem_bytes,
                    "actual_cta_per_sm": v.actual_cta_per_sm,
                    "passed_gate": v.passed_gate,
                }
                for k, v in self.ledgers.items()
            },
            "max_abs_errors": dict(self.max_abs_errors),
        }

    def to_markdown(self) -> str:
        br = self.bench_report
        lines = [
            f"### {br.bench_name} (`{br.device_name}`)",
            f"- Seeds: `{list(br.seeds)}`, trials/seed: `{br.trials_per_seed}`, bootstrap: `{br.n_bootstrap}`",
            "",
            "| Variant | Median (µs) | 95% CI (µs) | Speedup vs Baseline (95% CI) | Graph | REG | STACK (B) | SMEM (B) | CTA/SM | MaxAbsErr |",
            "|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|",
        ]
        for name, vt in br.variants.items():
            ps = br.paired_vs_baseline[name]
            lg = self.ledgers.get(name)
            err = self.max_abs_errors.get(name, 0.0)
            reg_s = str(lg.regs_per_thread) if lg and lg.compile_ok else "-"
            stk_s = str(lg.stack_frame_bytes) if lg and lg.compile_ok else "-"
            smem_s = str(lg.total_smem_bytes) if lg and lg.compile_ok else "-"
            cta_s = str(lg.actual_cta_per_sm) if lg and lg.compile_ok else "-"
            graph_s = "✓" if vt.used_cuda_graph else "✗"
            sp_s = f"{ps.ratio_median:.3f}x [{ps.ratio_ci95_low:.3f}, {ps.ratio_ci95_high:.3f}]"
            lines.append(
                f"| `{name}` | {vt.median_us:.2f} | [{vt.ci95_low_us:.2f}, {vt.ci95_high_us:.2f}] "
                f"| {sp_s} | {graph_s} | {reg_s} | {stk_s} | {smem_s} | {cta_s} | {err:.4f} |"
            )
        return "\n".join(lines)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def run_gated_gemm_h100_suite(
    *,
    M: int = 1024,
    N: int = 1024,
    K: int = 1024,
    seeds: tuple[int, ...] = (101, 202, 303),
    trials_per_seed: int = 10,
    graph_iters: int = 5,
    flush_l2: bool = True,
) -> SuiteBenchmarkResult:
    """Run real 3-seed interleaved CUDA Graph + ptxas audit for BF16 Gated GEMM variants."""
    backend = TileLangBackendA(target="cuda")
    gate = PtxasFirstGate(
        policy=PtxasGatePolicy(
            arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1, max_workers=4
        )
    )

    torch.manual_seed(2026)
    X = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.2
    G = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.2
    W = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.2
    ref_y = ((X.float() * G.T.float()) @ W.float()).to(torch.bfloat16)
    G_packed = G.T.contiguous()
    X_packed = X.T.contiguous()

    dummy_nodes = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}
    variant_specs = [
        ("StopAtLoad_DirectReg_s1", "StopAtLoad_DirectReg", 1),
        ("Prop_G_SMEM_s1", "Prop_G_SMEM", 1),
        ("Prop_G_SMEM_s3", "Prop_G_SMEM", 3),
        ("Prop_G_HBM_s3", "Prop_G_HBM", 3),
        ("Prop_X_HBM_s3", "Prop_X_HBM", 3),
    ]

    callables = {}
    ptxas_items = []
    max_errs: dict[str, float] = {}
    y_buffers: dict[str, torch.Tensor] = {}

    for label, var, stages in variant_specs:
        slots = 1 if stages <= 1 else (stages - 1)
        plan = JointPlan(
            graph_name=f"bench_gated_{label}",
            node_states=dummy_nodes,
            carriers={
                0: CarrierSpec(
                    0,
                    "RingSMEM" if stages >= 2 else "RegDirect",
                    "stop1a_s2r",
                    slots,
                    "shared.dyn" if stages >= 2 else "local.fragment",
                    "merged_ring_mbarrier" if stages >= 2 else "none",
                    common_swizzle=(3, 3, 3),
                )
            },
            num_warps=8,
            topology="single_wg",
            pipeline_stages=stages,
            plan_tag=label,
        )
        # out_idx=None uses pre-allocated Y buffer so torch.cuda.CUDAGraph captures with zero allocs!
        art = backend.compile_gated_gemm_from_plan(
            plan, M=M, N=N, K=K, variant=var, out_idx=None
        )
        Y_buf = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        y_buffers[label] = Y_buf

        if var == "Prop_G_HBM":
            args = (X, G_packed, W, Y_buf)
        elif var == "Prop_X_HBM":
            args = (X_packed, G, W, Y_buf)
        else:
            args = (X, G, W, Y_buf)

        # Numerical verification before timing
        art.kernel(*args)
        torch.cuda.synchronize()
        max_err = (Y_buf.float() - ref_y.float()).abs().max().item()
        if not torch.allclose(Y_buf.float(), ref_y.float(), atol=8e-2, rtol=5e-2):
            raise AssertionError(f"{label} failed numerical verification (max_abs_err={max_err:.5f})")
        max_errs[label] = max_err

        callables[label] = (lambda k=art.kernel, a=args: k(*a))
        ptxas_items.append(
            PtxasCompileItem(
                plan_id=label,
                cuda_source=art.cuda_source,
                num_warps=8,
                dyn_smem_bytes=art.dyn_smem_bytes,
                use_tilelang_includes=True,
            )
        )

    ledgers = {lg.plan_id: lg for lg in gate.evaluate_batch(ptxas_items)}
    bench_report = run_interleaved_cuda_graph_benchmark(
        bench_name=f"BF16 Gated GEMM ({M}x{N}x{K})",
        variants=callables,
        baseline_name="StopAtLoad_DirectReg_s1",
        seeds=seeds,
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=flush_l2,
        use_cuda_graph=True,
    )
    return SuiteBenchmarkResult(
        bench_report=bench_report,
        ledgers=ledgers,
        max_abs_errors=max_errs,
    )


def run_dual_gemm_rs_ss_h100_suite(
    *,
    M: int = 512,
    K: int = 512,
    D: int = 64,
    seeds: tuple[int, ...] = (101, 202, 303),
    trials_per_seed: int = 10,
    graph_iters: int = 5,
    flush_l2: bool = True,
) -> SuiteBenchmarkResult:
    """Run real 3-seed interleaved CUDA Graph + ptxas audit comparing RS vs SS DualGEMM."""
    backend = TileLangBackendA(target="cuda")
    gate = PtxasFirstGate(
        policy=PtxasGatePolicy(
            arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1, max_workers=2
        )
    )
    torch.manual_seed(2026)
    Q = torch.randn((M, D), device="cuda", dtype=torch.float16) * 0.15
    Km = torch.randn((K, D), device="cuda", dtype=torch.float16) * 0.15
    Vm = torch.randn((K, D), device="cuda", dtype=torch.float16) * 0.15
    ref_o = ((Q.float() @ Km.T.float()) @ Vm.float()).to(torch.float16)

    dummy_nodes = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}
    callables = {}
    ptxas_items = []
    max_errs: dict[str, float] = {}

    for mode in ("RS", "SS"):
        label = f"DualGEMM_{mode}_d2"
        func = backend.build_dual_gemm_rs_ss_prim_func(M=M, K=K, D=D, p_storage=mode)
        plan = JointPlan(label, dummy_nodes, {}, num_warps=4, topology="single_wg", pipeline_stages=2)
        art = backend.compile_prim_func(
            func,
            plan=plan,
            variant=mode,
            buffer_swizzle_b={"Q_shared": 3, "K_shared": 3, "V_shared": 3},
            out_idx=None,
        )
        O_buf = torch.empty((M, D), device="cuda", dtype=torch.float16)
        art.kernel(Q, Km, Vm, O_buf)
        torch.cuda.synchronize()
        max_err = (O_buf.float() - ref_o.float()).abs().max().item()
        if not torch.allclose(O_buf.float(), ref_o.float(), atol=5e-2, rtol=5e-2):
            raise AssertionError(f"{label} failed numerical verification (max_abs_err={max_err:.5f})")
        max_errs[label] = max_err
        callables[label] = (lambda k=art.kernel, o=O_buf: k(Q, Km, Vm, o))
        ptxas_items.append(
            PtxasCompileItem(
                plan_id=label,
                cuda_source=art.cuda_source,
                num_warps=4,
                dyn_smem_bytes=art.dyn_smem_bytes,
                use_tilelang_includes=True,
            )
        )

    ledgers = {lg.plan_id: lg for lg in gate.evaluate_batch(ptxas_items)}
    bench_report = run_interleaved_cuda_graph_benchmark(
        bench_name=f"FP16 DualGEMM RS vs SS ({M}x{K}x{D})",
        variants=callables,
        baseline_name="DualGEMM_SS_d2",
        seeds=seeds,
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=flush_l2,
        use_cuda_graph=True,
    )
    return SuiteBenchmarkResult(
        bench_report=bench_report,
        ledgers=ledgers,
        max_abs_errors=max_errs,
    )

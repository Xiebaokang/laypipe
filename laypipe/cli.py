"""Unified CLI entrypoint for LayPipe (`python -m laypipe.cli ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from laypipe.bench import (
    OPERATOR_REGISTRY_17,
    audit_python_script,
    run_all_cross_framework_benchmarks,
    run_all_fa3_and_mla_benchmarks,
    run_all_live_h100_ablations,
    run_dual_gemm_rs_ss_h100_suite,
    run_gated_gemm_h100_suite,
)
from laypipe.bpp import BoundedPermPropagator
from laypipe.schedule import SymmetricScheduleConstructor
from laypipe.tuner import IntervalMaxPlusPruner


def cmd_list_ops(_args: argparse.Namespace) -> int:
    print(f"{'#':>2}  {'op_id':<28} {'category':<14} {'live_h100':<9} {'expected_stop':<18} description")
    print("-" * 110)
    for spec in OPERATOR_REGISTRY_17:
        live = "yes" if spec.has_live_h100_kernel else "graph"
        print(
            f"{spec.op_index:>2}  {spec.op_id:<28} {spec.category:<14} "
            f"{live:<9} {spec.expected_stop_point:<18} {spec.description}"
        )
    return 0


def cmd_audit_all_17(args: argparse.Namespace) -> int:
    prop = BoundedPermPropagator()
    ctor = SymmetricScheduleConstructor()
    pruner = IntervalMaxPlusPruner(eps=args.eps)
    rows = []
    for spec in OPERATOR_REGISTRY_17:
        bpp = prop.run(spec.graph)
        pool = ctor.construct(spec.graph, bpp_bundle=bpp, config=spec.schedule_cfg)
        pruned = pruner.prune(spec.graph, pool.legal_plans, keep_bucket_seeds=False)
        prune_ratio = (
            (1.0 - len(pruned.kept_candidates) / max(1, len(pool.legal_plans))) * 100.0
            if pool.legal_plans
            else 0.0
        )
        rows.append(
            {
                "op_index": spec.op_index,
                "op_id": spec.op_id,
                "conflicts": len(bpp.conflict_results),
                "fanouts": len(bpp.fanout_results),
                "legal": len(pool.legal_plans),
                "rejected": len(pool.rejected_plans),
                "pareto_kept": len(pruned.kept_candidates),
                "prune_pct": round(prune_ratio, 1),
                "elapsed_ms": round(pruned.elapsed_ms, 2),
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(
            f"{'#':>2}  {'op_id':<28} {'conf':>4} {'fo':>2} {'legal':>6} {'rej':>5} {'pareto':>6} {'prune%':>7} {'ms':>6}"
        )
        print("-" * 80)
        for r in rows:
            print(
                f"{r['op_index']:>2}  {r['op_id']:<28} {r['conflicts']:>4} {r['fanouts']:>2} "
                f"{r['legal']:>6} {r['rejected']:>5} {r['pareto_kept']:>6} {r['prune_pct']:>6.1f}% {r['elapsed_ms']:>6.2f}"
            )
    return 0


def cmd_bench_h100(args: argparse.Namespace) -> int:
    if args.suite in ("all", "gated_gemm"):
        res = run_gated_gemm_h100_suite(
            M=args.size,
            N=args.size,
            K=args.size,
            trials_per_seed=args.trials,
        )
        print(res.to_markdown())
        if args.out_dir:
            res.save_json(Path(args.out_dir) / "gated_gemm.json")
    if args.suite in ("all", "dual_gemm"):
        res2 = run_dual_gemm_rs_ss_h100_suite(
            M=min(512, args.size),
            K=min(512, args.size),
            D=64,
            trials_per_seed=args.trials,
        )
        print("\n" + res2.to_markdown())
        if args.out_dir:
            res2.save_json(Path(args.out_dir) / "dual_gemm_rs_ss.json")
    return 0


def cmd_cross_bench(args: argparse.Namespace) -> int:
    results = run_all_cross_framework_benchmarks(
        trials_per_seed=args.trials,
        out_json=args.out_json or None,
    )
    for res in results:
        print(res.to_markdown())
        print()
    return 0


def cmd_fa3_bench(args: argparse.Namespace) -> int:
    results = run_all_fa3_and_mla_benchmarks(
        trials_per_seed=args.trials,
        out_json=args.out_json or None,
    )
    for res in results:
        print(res.to_markdown())
        print()
    return 0


def cmd_live_ablation(args: argparse.Namespace) -> int:
    reports = run_all_live_h100_ablations(
        trials_per_seed=args.trials,
        out_json=args.out_json or None,
    )
    for rep in reports:
        print(rep.to_markdown())
        print()
    return 0


def cmd_sanitize(args: argparse.Namespace) -> int:
    worker = Path(__file__).resolve().parent / "bench" / "audit_worker.py"
    audit = audit_python_script(str(worker), tool=args.tool, timeout_sec=180.0)
    print(f"tool={audit.tool} passed={audit.passed} errors={audit.error_count} elapsed={audit.elapsed_s:.2f}s")
    if audit.summary_line:
        print(audit.summary_line)
    return 0 if audit.passed else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="laypipe", description="LayPipe Symmetric Layout x Pipeline Compiler CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-ops", help="List all 17 registered benchmark operators")
    p_list.set_defaults(func=cmd_list_ops)

    p_17 = sub.add_parser("audit-17", help="Run BPP + Verifier + 6-Regime Max-Plus pruning on all 17 operators")
    p_17.add_argument("--eps", type=float, default=0.08)
    p_17.add_argument("--json", action="store_true")
    p_17.set_defaults(func=cmd_audit_all_17)

    p_bench = sub.add_parser("bench-h100", help="Run 3-seed CUDA Graph + ptxas H100 benchmarks")
    p_bench.add_argument("--suite", choices=("all", "gated_gemm", "dual_gemm"), default="all")
    p_bench.add_argument("--size", type=int, default=1024)
    p_bench.add_argument("--trials", type=int, default=8)
    p_bench.add_argument("--out-dir", type=str, default="")
    p_bench.set_defaults(func=cmd_bench_h100)

    p_cross = sub.add_parser(
        "cross-bench",
        help="Run H100 head-to-head 95% CI benchmark: Triton 3.7 vs Native TileLang vs LayPipe",
    )
    p_cross.add_argument("--trials", type=int, default=8)
    p_cross.add_argument("--out-json", type=str, default="")
    p_cross.set_defaults(func=cmd_cross_bench)

    p_fa3 = sub.add_parser(
        "fa3-bench",
        help="Run Official FA3 (FP16 D=128/256, FP8 D=128) & DeepSeek FP8-KV MLA 95% CI H100 benchmarks",
    )
    p_fa3.add_argument("--trials", type=int, default=6)
    p_fa3.add_argument("--out-json", type=str, default="")
    p_fa3.set_defaults(func=cmd_fa3_bench)

    p_abl = sub.add_parser(
        "live-ablation",
        help="Run live H100 causal component ablation study (95% CI + ptxas ledgers)",
    )
    p_abl.add_argument("--trials", type=int, default=8)
    p_abl.add_argument("--out-json", type=str, default="")
    p_abl.set_defaults(func=cmd_live_ablation)

    p_san = sub.add_parser("sanitize", help="Run NVIDIA compute-sanitizer audit across LayPipe kernels")
    p_san.add_argument("--tool", choices=("memcheck", "racecheck", "initcheck", "synccheck"), default="memcheck")
    p_san.set_defaults(func=cmd_sanitize)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

"""7-Axis Strict Ablation Comparator (Order A, Order B, Static-Tau, Pure Black-Box, Full LayPipe)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from laypipe.ir import JointPlan, TileFlowGraph
from laypipe.schedule import VerificationReport, VerifiedPlan
from laypipe.tuner import (
    EvalOutcome,
    GrayBoxJointTuner,
    HardwareRegime,
    IntervalMaxPlusPruner,
    Matern52ArdGP,
    ValidityClassifier,
    expected_improvement_min,
    extract_joint_features,
)


@dataclass(frozen=True, slots=True)
class AblationAxisResult:
    """Measured outcome of one ablation axis under identical GPU evaluation budget."""

    axis_name: str
    best_plan_tag: str
    best_latency_us: float
    best_eval_step: int
    total_evals: int
    regret_vs_oracle_pct: float


@dataclass(frozen=True, slots=True)
class AblationComparisonReport:
    """Side-by-side comparison across all isolated ablation axes on one workload."""

    benchmark_name: str
    oracle_latency_us: float
    oracle_tag: str
    budget: int
    axes: tuple[AblationAxisResult, ...]

    def to_markdown(self) -> str:
        lines = [
            f"### Ablation Report: `{self.benchmark_name}` (Oracle = `{self.oracle_tag}` @ `{self.oracle_latency_us:.2f} µs`, budget=`{self.budget}`)",
            "",
            "| Axis | Best Plan | Latency (µs) | Gap vs Oracle (%) | Evals Used | Best @ Step |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for ax in self.axes:
            lines.append(
                f"| `{ax.axis_name}` | `{ax.best_plan_tag}` | {ax.best_latency_us:.2f} | "
                f"+{ax.regret_vs_oracle_pct:.2f}% | {ax.total_evals} | {ax.best_eval_step} |"
            )
        return "\n".join(lines)


def _layout_key(plan: JointPlan) -> tuple:
    """Structural layout signature independent of pipeline_stages & ring slot counts."""
    return tuple(
        (eid, plan.carriers[eid].stop_point, plan.carriers[eid].storage_scope)
        for eid in sorted(plan.carriers)
    )


def _run_order_a_layout_then_pipeline(
    vps: Sequence[VerifiedPlan],
    eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome],
    budget: int,
) -> AblationAxisResult:
    """Order A (Triton-style): pick best layout at minimum stage (d=1), lock layout, then sweep pipeline."""
    min_stage = min(vp.plan.pipeline_stages for vp in vps)
    d1_pool = [vp for vp in vps if vp.plan.pipeline_stages == min_stage]
    evals = 0
    best_d1_lat = float("inf")
    best_d1_layout = None
    best_tag = ""
    best_lat = float("inf")
    best_step = -1

    # Phase 1: evaluate all distinct layouts at d=min_stage
    seen_lay: set[tuple] = set()
    for vp in d1_pool:
        lk = _layout_key(vp.plan)
        if lk in seen_lay or evals >= budget:
            continue
        seen_lay.add(lk)
        out = eval_fn(vp.plan, vp.report)
        if out.ok and out.latency_us is not None:
            if out.latency_us < best_d1_lat:
                best_d1_lat = out.latency_us
                best_d1_layout = lk
            if out.latency_us < best_lat:
                best_lat = out.latency_us
                best_tag = vp.plan.plan_tag
                best_step = evals
        evals += 1

    # Phase 2: freeze best_d1_layout and sweep pipeline stages / topologies
    for vp in vps:
        if evals >= budget:
            break
        if vp.plan.pipeline_stages == min_stage:
            continue
        if _layout_key(vp.plan) != best_d1_layout:
            continue
        out = eval_fn(vp.plan, vp.report)
        if out.ok and out.latency_us is not None and out.latency_us < best_lat:
            best_lat = out.latency_us
            best_tag = vp.plan.plan_tag
            best_step = evals
        evals += 1

    return AblationAxisResult("OrderA_LayoutThenPipe", best_tag, best_lat, best_step, evals, 0.0)


def _run_order_b_pipeline_then_layout(
    vps: Sequence[VerifiedPlan],
    eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome],
    budget: int,
    default_layout_key: tuple | None = None,
) -> AblationAxisResult:
    """Order B (TileLang/OverlapPlaner-style): tune pipeline on default layout, lock pipeline, then sweep layout."""
    if default_layout_key is None:
        # Pick the layout with highest stop0_cvt / lowest prepack as native default
        default_vp = max(
            vps,
            key=lambda vp: sum(1 for cs in vp.plan.carriers.values() if cs.stop_point == "stop0_cvt"),
        )
        default_layout_key = _layout_key(default_vp.plan)

    evals = 0
    best_stage = vps[0].plan.pipeline_stages
    best_pipe_lat = float("inf")
    best_tag = ""
    best_lat = float("inf")
    best_step = -1

    # Phase 1: sweep pipeline on default layout
    for vp in vps:
        if evals >= budget:
            break
        if _layout_key(vp.plan) != default_layout_key:
            continue
        out = eval_fn(vp.plan, vp.report)
        if out.ok and out.latency_us is not None:
            if out.latency_us < best_pipe_lat:
                best_pipe_lat = out.latency_us
                best_stage = vp.plan.pipeline_stages
            if out.latency_us < best_lat:
                best_lat = out.latency_us
                best_tag = vp.plan.plan_tag
                best_step = evals
        evals += 1

    # Phase 2: lock best_stage and sweep remaining layouts
    for vp in vps:
        if evals >= budget:
            break
        if vp.plan.pipeline_stages != best_stage or _layout_key(vp.plan) == default_layout_key:
            continue
        out = eval_fn(vp.plan, vp.report)
        if out.ok and out.latency_us is not None and out.latency_us < best_lat:
            best_lat = out.latency_us
            best_tag = vp.plan.plan_tag
            best_step = evals
        evals += 1

    return AblationAxisResult("OrderB_PipeThenLayout", best_tag, best_lat, best_step, evals, 0.0)


def _run_static_single_point_tau400(
    fg: TileFlowGraph,
    vps: Sequence[VerifiedPlan],
    eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome],
    budget: int,
) -> AblationAxisResult:
    """Ablation: Single-point static tau_tma=400 pruning (demonstrates risk of false-kill under TMA variance)."""
    static_regime = (
        HardwareRegime(
            name="static_tau400",
            tma_base_cyc=400.0,
            hbm_bytes_per_cyc=128.0,
            simt_issue_cyc=16.0,
            wgmma_cyc=220.0,
            bar_cyc=24.0,
            alu_cyc=4.0,
        ),
    )
    pruner = IntervalMaxPlusPruner(regimes=static_regime, eps=0.05)
    tuner = GrayBoxJointTuner(pruner=pruner)
    res = tuner.tune(
        fg, vps, eval_fn, budget=budget, init_batch_size=min(4, budget), prune_initial_pool=True, keep_bucket_seeds=False
    )
    return AblationAxisResult(
        "StaticSinglePoint_Tau400",
        res.best_plan.plan_tag if res.best_plan else "",
        res.best_latency_us if res.best_latency_us is not None else float("inf"),
        res.best_eval_step,
        res.total_evals,
        0.0,
    )


def _run_pure_blackbox_gp(
    fg: TileFlowGraph,
    vps: Sequence[VerifiedPlan],
    eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome],
    budget: int,
    seed: int = 42,
) -> AblationAxisResult:
    """Ablation: Pure black-box Matern-5/2 GP (no calibrated physics prior, random init)."""
    rng = np.random.default_rng(seed)
    feats = [extract_joint_features(fg, vp.plan, vp.report) for vp in vps]
    n = len(vps)
    order = rng.permutation(n)
    n_init = min(4, budget, n)

    measured: set[int] = set()
    ok_x: list[np.ndarray] = []
    ok_y: list[float] = []
    all_x: list[np.ndarray] = []
    all_v: list[bool] = []
    best_lat = float("inf")
    best_tag = ""
    best_step = -1
    step = 0

    for idx in order[:n_init]:
        i = int(idx)
        measured.add(i)
        out = eval_fn(vps[i].plan, vps[i].report)
        all_x.append(feats[i].vector)
        ok = bool(out.ok and out.latency_us is not None and out.latency_us > 0)
        all_v.append(ok)
        if ok and out.latency_us is not None:
            ok_x.append(feats[i].vector)
            ok_y.append(math.log(out.latency_us))
            if out.latency_us < best_lat:
                best_lat = out.latency_us
                best_tag = vps[i].plan.plan_tag
                best_step = step
        step += 1

    gp = Matern52ArdGP()
    vclf = ValidityClassifier()
    while step < budget and len(measured) < n:
        if ok_x:
            y_mean = float(np.mean(ok_y))
            gp.fit(ok_x, [y - y_mean for y in ok_y])
        else:
            y_mean = 0.0
        vclf.fit(all_x, all_v)
        y_best = min(ok_y) if ok_y else 0.0

        best_i = -1
        best_score = -1.0
        for i in range(n):
            if i in measured:
                continue
            pv = vclf.predict_proba(feats[i].vector)
            if ok_x:
                mu, sd = gp.predict(feats[i].vector)
                sc = pv * expected_improvement_min(y_mean + mu, sd, y_best)
            else:
                sc = pv
            if sc > best_score:
                best_score = sc
                best_i = i
        if best_i < 0:
            break
        measured.add(best_i)
        out = eval_fn(vps[best_i].plan, vps[best_i].report)
        all_x.append(feats[best_i].vector)
        ok = bool(out.ok and out.latency_us is not None and out.latency_us > 0)
        all_v.append(ok)
        if ok and out.latency_us is not None:
            ok_x.append(feats[best_i].vector)
            ok_y.append(math.log(out.latency_us))
            if out.latency_us < best_lat:
                best_lat = out.latency_us
                best_tag = vps[best_i].plan.plan_tag
                best_step = step
        step += 1

    return AblationAxisResult("PureBlackBox_GP", best_tag, best_lat, best_step, step, 0.0)


def run_ablation_suite(
    benchmark_name: str,
    fg: TileFlowGraph,
    vps: Sequence[VerifiedPlan],
    eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome],
    *,
    budget: int = 10,
    order_b_default_layout_key: tuple | None = None,
) -> AblationComparisonReport:
    """Run all isolated ablation axes against full LayPipe under identical evaluation budget."""
    # Determine exact oracle across the pool (for regret calculation only, never shown to tuners)
    oracle_lat = float("inf")
    oracle_tag = ""
    for vp in vps:
        out = eval_fn(vp.plan, vp.report)
        if out.ok and out.latency_us is not None and out.latency_us < oracle_lat:
            oracle_lat = out.latency_us
            oracle_tag = vp.plan.plan_tag

    raw_axes = [
        _run_order_a_layout_then_pipeline(vps, eval_fn, budget),
        _run_order_b_pipeline_then_layout(vps, eval_fn, budget, default_layout_key=order_b_default_layout_key),
        _run_static_single_point_tau400(fg, vps, eval_fn, budget),
        _run_pure_blackbox_gp(fg, vps, eval_fn, budget),
    ]

    full_res = GrayBoxJointTuner().tune(
        fg,
        vps,
        eval_fn,
        budget=budget,
        init_batch_size=min(4, budget),
        prune_initial_pool=True,
        keep_bucket_seeds=True,
    )
    raw_axes.append(
        AblationAxisResult(
            "LayPipe_Full_GrayBoxBO",
            full_res.best_plan.plan_tag if full_res.best_plan else "",
            full_res.best_latency_us if full_res.best_latency_us is not None else float("inf"),
            full_res.best_eval_step,
            full_res.total_evals,
            0.0,
        )
    )

    final_axes = []
    for ax in raw_axes:
        regret = (
            ((ax.best_latency_us - oracle_lat) / oracle_lat) * 100.0
            if (math.isfinite(ax.best_latency_us) and oracle_lat > 0 and math.isfinite(oracle_lat))
            else float("inf")
        )
        final_axes.append(
            AblationAxisResult(
                axis_name=ax.axis_name,
                best_plan_tag=ax.best_plan_tag,
                best_latency_us=ax.best_latency_us,
                best_eval_step=ax.best_eval_step,
                total_evals=ax.total_evals,
                regret_vs_oracle_pct=regret,
            )
        )

    return AblationComparisonReport(
        benchmark_name=benchmark_name,
        oracle_latency_us=oracle_lat,
        oracle_tag=oracle_tag,
        budget=budget,
        axes=tuple(final_axes),
    )

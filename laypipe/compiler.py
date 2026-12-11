"""Unified 5-Stage LayPipe Compiler Orchestrator (Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 -> Stage 4).

Single acyclic compiler pipeline matching the finalized architecture:
  Stage 0: Hardware Profile H + Default Domain Init + Unified ELL (TileLang TIR & Triton TTIR)
  Stage 1: Same-Domain Anchor Orbit Intersection (eliminates fake conflicts; extracts exact (e*, T))
  Stage 2: Bidirectional Perm Propagation & Carrier Materialization (Stops 0 / 1a / 1b / 1c / 1d / 2)
  Stage 3: Ternary Joint Decision U(Tile, Warps) x L(Stops) x P(Stages, WS) with Wave/MIO/Short-SB
           prior, +/-16r soft register wall, Top-3 Tile cross-carrier init, & real-time ptxas(async_cp)
  Stage 4: One-Shot Deterministic Lowering (TileLang Backend A / Triton Backend C / PTX Backend B)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from laypipe.backends import (
    LoweredTileLangArtifact,
    LoweredTritonArtifact,
    TileLangBackendA,
    TritonBackendC,
)
from laypipe.bpp import (
    BoundedPermPropagator,
    BppPlanBundle,
    InitResult,
    OrbitLayoutInference,
)
from laypipe.ir import (
    ExtractedTileFlow,
    JointPlan,
    TileFlowGraph,
    extract_tile_flow_from_prim_func,
    extract_tile_flow_from_triton,
)
from laypipe.schedule import (
    ConstructedSchedulePool,
    GpuHardwareSpec,
    ScheduleSpaceConfig,
    SymmetricScheduleConstructor,
    VerificationReport,
    get_hardware_spec,
)
from laypipe.tuner import (
    EvalOutcome,
    GrayBoxJointTuner,
    IntervalMaxPlusPruner,
    PrunedCandidatePool,
    PtxasResourceLedger,
    TileShapeTuningResult,
    TuningResult,
)


@dataclass(frozen=True, slots=True)
class Stage0Output:
    """Stage 0 result: Hardware Profile H + Unified ELL + Default Domain Graph."""

    hw: GpuHardwareSpec
    frontend: str  # "tilelang_tir" | "triton_ttir" | "flow_graph"
    extracted: ExtractedTileFlow
    graph: TileFlowGraph
    domain_summary: dict[str, int]


@dataclass(frozen=True, slots=True)
class Stage1Output:
    """Stage 1 result: Same-Domain Orbit Intersection & Exact Irreducible Conflict Cut-Set."""

    init_result: InitResult
    eliminated_fake_count: int
    irreducible_conflict_count: int
    fanout_conflict_count: int


@dataclass(frozen=True, slots=True)
class Stage2Output:
    """Stage 2 result: Bidirectional Propagation & Stop 0/1a/1b/1c/1d/2 Materialization."""

    bpp_bundle: BppPlanBundle
    schedule_pool: ConstructedSchedulePool
    stop_point_histogram: dict[str, int]


@dataclass(frozen=True, slots=True)
class CompilationResult:
    """End-to-end 5-Stage LayPipe Compilation Output."""

    stage0: Stage0Output
    stage1: Stage1Output
    stage2: Stage2Output
    pruned_pool: PrunedCandidatePool
    tuning_result: TuningResult | TileShapeTuningResult | None
    committed_plan: JointPlan | None
    committed_report: VerificationReport | None
    lowered_artifact: LoweredTileLangArtifact | LoweredTritonArtifact | None


class LayPipeCompiler:
    """Acyclic 5-Stage Layout x Pipeline Co-Optimizing Compiler."""

    def __init__(self, arch: str = "auto", hw: GpuHardwareSpec | None = None) -> None:
        self.hw: GpuHardwareSpec = hw if hw is not None else get_hardware_spec(arch)
        self.arch: str = self.hw.arch
        self.propagator = BoundedPermPropagator(hw=self.hw, enable_filtration_shfl=True)
        self.constructor = SymmetricScheduleConstructor(hw=self.hw, propagator=self.propagator)
        self.tuner = GrayBoxJointTuner(pruner=IntervalMaxPlusPruner(arch=self.arch, hw=self.hw))

    # ------------------------------------------------------------------
    # Stage 0: Hardware Profile + Default Domain Init + Unified ELL
    # ------------------------------------------------------------------
    def stage0_profile_and_lift(
        self,
        ir_input: Any,
        *,
        frontend: str = "auto",
        mutability_hints: Mapping[str, str] | None = None,
        reuse_hints: Mapping[str, int] | None = None,
        triton_signature: Mapping[str, str] | None = None,
        triton_constants: Mapping[str, Any] | None = None,
        num_warps: int = 4,
        num_stages: int = 1,
    ) -> Stage0Output:
        """Stage 0: Read target hardware profile H, lift IR to unified ELL, and init default domains."""
        if isinstance(ir_input, TileFlowGraph):
            fg = ir_input
            fg.initialize_default_domains(hw=self.hw)
            ext = ExtractedTileFlow(
                graph=fg,
                edge_buffer_names={eid: f"edge_{eid}" for eid in fg.edges},
                buffer_to_edge_ids={},
                relocatable_buffers=(),
                transposed_edges=tuple(eid for eid, e in fg.edges.items() if e.is_transposed),
                fanout_buffers=(),
                num_warps=num_warps,
                default_stages=num_stages,
                raw_tir_flow={"frontend": "flow_graph"},
            )
            fe = "flow_graph"
        elif frontend == "triton" or (
            frontend == "auto"
            and (isinstance(ir_input, str) or hasattr(ir_input, "fn") or callable(ir_input))
            and not hasattr(ir_input, "buffer_map")
        ):
            ext = extract_tile_flow_from_triton(
                ir_input,
                signature=triton_signature,
                constants=triton_constants,
                num_warps=num_warps,
                num_stages=num_stages,
                mutability_hints=mutability_hints,
                reuse_hints=reuse_hints,
                hw=self.hw,
            )
            fg = ext.graph
            fe = "triton_ttir"
        else:
            ext = extract_tile_flow_from_prim_func(
                ir_input,
                mutability_hints=mutability_hints,
                reuse_hints=reuse_hints,
                hw=self.hw,
            )
            fg = ext.graph
            fe = "tilelang_tir"

        dom_counts: dict[str, int] = {"reg": 0, "smem_fixed": 0, "dual_mode": 0}
        for e in fg.edges.values():
            dom_counts[e.domain] = dom_counts.get(e.domain, 0) + 1

        return Stage0Output(
            hw=self.hw,
            frontend=fe,
            extracted=ext,
            graph=fg,
            domain_summary=dom_counts,
        )

    # ------------------------------------------------------------------
    # Stage 1: Same-Domain Anchor Orbit Intersection
    # ------------------------------------------------------------------
    def stage1_orbit_infer(
        self,
        fg: TileFlowGraph,
        *,
        suppress_paired_contraction: bool = True,
    ) -> Stage1Output:
        """Stage 1: Intersect anchor orbits within same domain to eliminate fake conflicts."""
        init_res = OrbitLayoutInference.infer(
            fg, suppress_paired_contraction=suppress_paired_contraction
        )
        return Stage1Output(
            init_result=init_res,
            eliminated_fake_count=len(init_res.eliminated_fake_conflicts),
            irreducible_conflict_count=len(init_res.conflicts),
            fanout_conflict_count=len(init_res.fanout_conflicts),
        )

    # ------------------------------------------------------------------
    # Stage 2: Bidirectional Perm Propagation & Carrier Materialization
    # ------------------------------------------------------------------
    def stage2_propagate_and_materialize(
        self,
        fg: TileFlowGraph,
        *,
        config: ScheduleSpaceConfig | None = None,
        backend: str = "tilelang",
    ) -> Stage2Output:
        """Stage 2: Bidirectional propagation + Stop 0/1a/1b/1c/1d/2 carrier materialization."""
        cfg = config or ScheduleSpaceConfig.for_arch(self.arch, backend=backend)
        bundle = self.propagator.run(fg)
        pool = self.constructor.construct(fg, bpp_bundle=bundle, config=cfg)

        hist: dict[str, int] = {}
        for cres in bundle.conflict_results:
            for sc in cres.candidates:
                hist[sc.stop_point] = hist.get(sc.stop_point, 0) + 1
        for _ in bundle.fanout_results:
            hist["fanout_decouple"] = hist.get("fanout_decouple", 0) + 1

        return Stage2Output(
            bpp_bundle=bundle,
            schedule_pool=pool,
            stop_point_histogram=hist,
        )

    # ------------------------------------------------------------------
    # Stage 3: Ternary Joint Decision U(Tile, Warps) x L x P
    # ------------------------------------------------------------------
    def stage3_prune_and_decide(
        self,
        fg: TileFlowGraph,
        stage2: Stage2Output,
        *,
        eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome] | None = None,
        ptxas_prefilter_fn: Callable[[JointPlan, VerificationReport], PtxasResourceLedger | None] | None = None,
        problem_shape: tuple[int, ...] | None = None,
        budget: int = 12,
    ) -> tuple[PrunedCandidatePool, TuningResult | None, JointPlan | None, VerificationReport | None]:
        """Stage 3: Wave/MIO/Short-SB Pruner + Online Gray-Box BO + real-time ptxas feedback."""
        pruner = IntervalMaxPlusPruner(
            arch=self.arch, problem_shape=problem_shape, hw=self.hw
        )
        pruned = pruner.prune(fg, stage2.schedule_pool.legal_plans)
        if not pruned.kept_candidates:
            return pruned, None, None, None

        if eval_fn is None:
            # Pure analytical ranking fallback when no GPU evaluator is supplied
            best_sc = min(pruned.kept_candidates, key=lambda sc: sum(sc.regime_cycles))
            return pruned, None, best_sc.plan, best_sc.report

        tuner = GrayBoxJointTuner(pruner=pruner)
        tres = tuner.tune(
            fg,
            stage2.schedule_pool.legal_plans,
            eval_fn,
            budget=budget,
            ptxas_prefilter_fn=ptxas_prefilter_fn,
        )
        return pruned, tres, tres.best_plan, tres.best_report

    def stage3_ternary_co_search(
        self,
        prim_func_builder: Callable[[tuple[int, ...]], object],
        tile_shapes: Sequence[tuple[int, ...]],
        warp_choices: Sequence[int],
        eval_fn: Callable[[object, object, JointPlan, VerificationReport], EvalOutcome],
        *,
        base_config: ScheduleSpaceConfig | None = None,
        problem_shape: tuple[int, ...] | None = None,
        budget: int = 12,
        ptxas_prefilter_fn: Callable[[object, object, JointPlan, VerificationReport], PtxasResourceLedger | None] | None = None,
    ) -> TileShapeTuningResult:
        """Stage 3 Full Ternary Decision over U(Tile, Warps) x L(Stops) x P(Stages, WS)."""
        cfg = base_config or ScheduleSpaceConfig.for_arch(self.arch)
        return self.tuner.co_search_ternary(
            prim_func_builder=prim_func_builder,
            tile_shapes=tile_shapes,
            warp_choices=warp_choices,
            base_config=cfg,
            eval_fn=eval_fn,
            problem_shape=problem_shape,
            budget=budget,
            hw=self.hw,
            ptxas_prefilter_fn=ptxas_prefilter_fn,
        )

    # ------------------------------------------------------------------
    # Stage 4: One-Shot Deterministic Lowering
    # ------------------------------------------------------------------
    def stage4_lower_tilelang(
        self,
        prim_func: Any,
        extracted: ExtractedTileFlow,
        committed_plan: JointPlan,
        *,
        target: Any = "cuda",
        out_idx: list[int] | None = None,
    ) -> LoweredTileLangArtifact:
        """Stage 4: Commit single optimal (u*, L*, P*) once onto clean upstream TileLang."""
        backend = TileLangBackendA(target=target)
        return backend.lower_from_joint_plan(
            prim_func,
            extracted,
            committed_plan,
            out_idx=out_idx,
        )

    def stage4_lower_triton(
        self,
        kernel_dispatch: Mapping[str, Any] | Callable[[str], Any],
        committed_plan: JointPlan,
        *,
        signature: Mapping[str, str],
        constexprs: Mapping[str, Any] | None = None,
    ) -> LoweredTritonArtifact:
        """Stage 4: Commit single optimal (u*, L*, P*) once onto Triton Backend C."""
        backend = TritonBackendC(arch=self.arch, hw=self.hw)
        return backend.lower_from_joint_plan(
            kernel_dispatch,
            plan=committed_plan,
            signature=signature,
            constexprs=constexprs,
        )

    def compile(
        self,
        ir_input: Any,
        *,
        frontend: str = "auto",
        config: ScheduleSpaceConfig | None = None,
        eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome] | None = None,
        ptxas_prefilter_fn: Callable[[JointPlan, VerificationReport], PtxasResourceLedger | None] | None = None,
        problem_shape: tuple[int, ...] | None = None,
        budget: int = 12,
        lower_tilelang: bool = False,
        out_idx: list[int] | None = None,
        mutability_hints: Mapping[str, str] | None = None,
        reuse_hints: Mapping[str, int] | None = None,
        triton_signature: Mapping[str, str] | None = None,
        triton_constants: Mapping[str, Any] | None = None,
        num_warps: int = 4,
    ) -> CompilationResult:
        """Run full acyclic Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 pipeline."""
        s0 = self.stage0_profile_and_lift(
            ir_input,
            frontend=frontend,
            mutability_hints=mutability_hints,
            reuse_hints=reuse_hints,
            triton_signature=triton_signature,
            triton_constants=triton_constants,
            num_warps=num_warps,
        )
        s1 = self.stage1_orbit_infer(s0.graph, suppress_paired_contraction=True)
        backend_tag = "triton" if s0.frontend == "triton_ttir" else "tilelang"
        s2 = self.stage2_propagate_and_materialize(s0.graph, config=config, backend=backend_tag)
        pruned, tres, best_plan, best_rep = self.stage3_prune_and_decide(
            s0.graph,
            s2,
            eval_fn=eval_fn,
            ptxas_prefilter_fn=ptxas_prefilter_fn,
            problem_shape=problem_shape,
            budget=budget,
        )
        artifact = None
        if lower_tilelang and best_plan is not None and s0.frontend == "tilelang_tir":
            artifact = self.stage4_lower_tilelang(
                ir_input, s0.extracted, best_plan, out_idx=out_idx
            )
        return CompilationResult(
            stage0=s0,
            stage1=s1,
            stage2=s2,
            pruned_pool=pruned,
            tuning_result=tres,
            committed_plan=best_plan,
            committed_report=best_rep,
            lowered_artifact=artifact,
        )

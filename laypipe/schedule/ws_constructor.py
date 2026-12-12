"""Symmetric Layout x Pipeline schedule constructor for LayPipe JointPlans."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from laypipe.algebra import F2Matrix, HierarchicalCopyAnalyzer
from laypipe.bpp import BoundedPermPropagator, BppPlanBundle, StopCandidate
from laypipe.ir import CarrierSpec, FlowEdge, JointPlan, NodeState, RepackSpec, TileFlowGraph
from laypipe.schedule.verifier import (
    DEFAULT_HOPPER_SPEC,
    HopperHardwareSpec,
    UnifiedVerifier,
    VerificationReport,
    get_hardware_spec,
)


@dataclass(frozen=True, slots=True)
class VerifiedPlan:
    """Pairs a constructed JointPlan with its UnifiedVerifier physical ledger."""

    plan: JointPlan
    report: VerificationReport


@dataclass(frozen=True, slots=True)
class ConstructedSchedulePool:
    """Output of SymmetricScheduleConstructor: legal verified plans + rejection audit."""

    graph_name: str
    legal_plans: tuple[VerifiedPlan, ...]
    rejected_plans: tuple[VerifiedPlan, ...]
    stats: dict[str, int]


@dataclass(frozen=True, slots=True)
class ScheduleSpaceConfig:
    """Declarative search-space controls for SymmetricScheduleConstructor."""

    stage_depths: tuple[int, ...] = (1, 2, 3, 4)
    topologies: tuple[str, ...] = ("single_wg", "overlap", "ws_1cons")
    num_warps: int = 8
    # Hopper WS (producer_reg_quota, consumer_reg_quota) pairs
    ws_reg_profiles: tuple[tuple[int, int], ...] = (
        (40, 232),
        (40, 160),
        (24, 240),
        (24, 160),
    )
    # "cp_async_minus_one" maps num_stages=s -> max(1, s-1) physical slots;
    # "full_stages" maps num_stages=s -> s physical slots (Hopper TMA WS).
    ring_slot_policy: str = "cp_async_minus_one"
    scratch_smem_bytes: int = 0
    base_regs_per_thread: int = 48
    allow_relocatable_toggle: bool = True
    allow_early_rs_release: bool = True
    post_ws_schedules: tuple[str, ...] = ("none",)
    tile_shape: tuple[int, ...] = ()
    max_candidates: int = 512

    @classmethod
    def for_backend(cls, backend: str = "tilelang", **kwargs) -> "ScheduleSpaceConfig":
        """Bind ring-slot accounting convention cleanly to target backend semantics."""
        policy = "full_stages" if backend.lower() == "tilelang" else "cp_async_minus_one"
        kwargs.setdefault("ring_slot_policy", policy)
        return cls(**kwargs)

    @classmethod
    def for_arch(
        cls,
        arch: str = "auto",
        backend: str = "tilelang",
        **kwargs,
    ) -> "ScheduleSpaceConfig":
        """Build an architecture-aware schedule search space (Hopper sm_90a vs Ampere sm_80).

        On architectures without Hopper Warp Specialization (e.g. A100 `sm_80`), this
        automatically excludes `ws_*` topologies, `setmaxnreg` profiles, and Post-WS async
        WGMMA schedules, focusing the search budget on `single_wg`/`overlap` `cp.async`
        multi-stage pipelines and algebraic layout/scope transformations.
        """
        hw = get_hardware_spec(arch)
        if not hw.supports_warp_specialization:
            kwargs.setdefault("topologies", ("single_wg", "overlap"))
            kwargs.setdefault("stage_depths", (1, 2, 3, 4, 5))
            kwargs.setdefault("ws_reg_profiles", ())
            kwargs.setdefault("post_ws_schedules", ("none",))
            kwargs.setdefault("ring_slot_policy", hw.default_ring_slot_policy)
        else:
            policy = "full_stages" if backend.lower() == "tilelang" else "cp_async_minus_one"
            kwargs.setdefault("ring_slot_policy", policy)
        return cls(**kwargs)


def _slots_for_stage(stage_depth: int, policy: str, is_ws: bool) -> int:
    if stage_depth <= 1:
        return 1
    if is_ws or policy == "full_stages":
        return stage_depth
    return max(1, stage_depth - 1)


def _topology_num_warps(topology: str, default_warps: int) -> int:
    if topology in ("ws_1cons", "ws_1p_1c"):
        return 8  # 1 prod WG + 1 cons WG
    if topology in ("ws_2cons", "ws_1p_2c"):
        return 12  # 1 prod WG + 2 cons WGs
    if topology in ("ws_3cons", "ws_1p_3c"):
        return 16  # 1 prod WG + 3 cons WGs
    return default_warps


def _default_edge_carrier(
    fg: TileFlowGraph,
    edge: FlowEdge,
    stage_depth: int,
    ring_slots: int,
    *,
    supports_tma: bool = True,
) -> CarrierSpec:
    """Construct a physically-grounded default CarrierSpec for a non-conflict edge."""
    src_node = fg.nodes[edge.src_op]
    dst_node = fg.nodes[edge.dst_op]
    if src_node.op_kind == "load" and edge.in_loop and dst_node.op_kind in ("wgmma", "mma", "elem", "reduce", "lop3_dequant", "fp4_dequant"):
        # Check G2S async capability when HBM map is available
        can_async = True
        g2s_rep = None
        if src_node.boundary_attr is not None and src_node.boundary_attr.hbm_map is not None:
            hbm = src_node.boundary_attr.hbm_map
            if hbm.is_power_of_two_f2():
                g2s_rep = HierarchicalCopyAnalyzer.analyze_g2s(
                    F2Matrix.identity(len(hbm.bit_strides_units)),
                    elem_bits=src_node.boundary_attr.elem_bits,
                    supports_tma=supports_tma,
                )
                can_async = g2s_rep.can_cp_async or (supports_tma and g2s_rep.can_tma)
        if stage_depth <= 1 and dst_node.op_kind not in ("wgmma",):
            # Lightweight single-stage direct register load (preserves Exp 1B!)
            return CarrierSpec(
                edge_id=edge.edge_id,
                carrier_kind="RegDirect",
                stop_point="stop1b_g2r",
                version_count=1,
                storage_scope="local.fragment",
                sync_protocol="none",
                absorption=g2s_rep,
            )
        if can_async and stage_depth >= 2:
            return CarrierSpec(
                edge_id=edge.edge_id,
                carrier_kind="RingSMEM",
                stop_point="stop1c_g2s",
                version_count=ring_slots,
                storage_scope="shared.dyn",
                sync_protocol="merged_ring_mbarrier" if supports_tma else "cp_async_ring",
                absorption=g2s_rep,
            )
        return CarrierSpec(
            edge_id=edge.edge_id,
            carrier_kind="RingSMEM" if dst_node.op_kind == "wgmma" else "RegDirect",
            stop_point="stop1c_g2s" if dst_node.op_kind == "wgmma" else "stop1b_g2r",
            version_count=1,
            storage_scope="shared.dyn" if dst_node.op_kind == "wgmma" else "local.fragment",
            sync_protocol="none",
            absorption=g2s_rep,
        )

    if src_node.op_kind == "load" and not edge.in_loop and dst_node.op_kind in ("wgmma", "mma"):
        # Loop-invariant operand loaded once into SMEM (e.g., Q in FA3).
        return CarrierSpec(
            edge_id=edge.edge_id,
            carrier_kind="ScratchSMEM",
            stop_point="stop1c_g2s",
            version_count=1,
            storage_scope="shared.dyn",
            sync_protocol="none",
        )

    if dst_node.op_kind == "store" and not edge.in_loop:
        # Post-loop epilogue staging buffer (e.g., O_shared) lives in shared.dyn
        # and aliases loop SMEM after loop exit (zero register cost).
        return CarrierSpec(
            edge_id=edge.edge_id,
            carrier_kind="ScratchSMEM",
            stop_point="stop1c_g2s",
            version_count=1,
            storage_scope="shared.dyn",
            sync_protocol="none",
        )

    return CarrierSpec(
        edge_id=edge.edge_id,
        carrier_kind="RegDirect",
        stop_point="stop0_cvt",
        version_count=1,
        storage_scope="local.fragment",
        sync_protocol="none",
    )


class SymmetricScheduleConstructor:
    """Jointly constructs Layout x Pipeline JointPlans without Pass-order bias."""

    def __init__(
        self,
        hw: HopperHardwareSpec = DEFAULT_HOPPER_SPEC,
        propagator: BoundedPermPropagator | None = None,
    ) -> None:
        self.hw = hw
        self.verifier = UnifiedVerifier(hw)
        self.propagator = propagator or BoundedPermPropagator(
            supports_tma=hw.supports_tma, hw=hw
        )

    def construct(
        self,
        fg: TileFlowGraph,
        bpp_bundle: BppPlanBundle | None = None,
        config: ScheduleSpaceConfig | None = None,
    ) -> ConstructedSchedulePool:
        cfg = config or ScheduleSpaceConfig()
        bundle = bpp_bundle or self.propagator.run(fg)
        topo_order = fg.topological_order()

        # 1. Build per-conflict choice lists strictly from the 5D Pareto frontier so zero-cost
        #    collapsed conflicts contribute exactly 1 layout decision (x1) to the Schedule Pool!
        conflict_edge_ids: list[int] = []
        conflict_choice_lists: list[list[StopCandidate]] = []
        for cres in bundle.conflict_results:
            conflict_edge_ids.append(cres.edge_id)
            seen_keys: set[tuple[str, str, str, int, int | None, int | None, str]] = set()
            choices: list[StopCandidate] = []
            source_cands = cres.pareto_candidates if cres.pareto_candidates else (cres.best_d1, cres.best_d3)
            for sc in source_cands:
                target_tag = sc.propagation_trace[-1] if sc.propagation_trace else ""
                key = (
                    sc.stop_point,
                    sc.carrier_spec.storage_scope,
                    sc.repack_spec.variant if sc.repack_spec else "",
                    int(sc.carrier_spec.shfl_rounds),
                    sc.carrier_spec.target_op_id,
                    sc.carrier_spec.target_edge_id,
                    target_tag,
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    choices.append(sc)
            conflict_choice_lists.append(choices)

        if conflict_choice_lists:
            layout_combos = list(itertools.product(*conflict_choice_lists))
        else:
            layout_combos = [()]

        # 2. Identify relocatable edges (e.g., FA3 attention score P: RS vs SS)
        relocatable_edges = sorted(
            [e.edge_id for e in fg.edges.values() if e.relocatable]
        )
        if cfg.allow_relocatable_toggle and relocatable_edges:
            reloc_options = [("RS", "none"), ("SS", "none")]
            if cfg.allow_early_rs_release:
                reloc_options.append(("RS", "early_rs_release"))
            reloc_combos = list(itertools.product(reloc_options, repeat=len(relocatable_edges)))
        else:
            reloc_combos = [tuple(("RS", "none") for _ in relocatable_edges)]

        # 3. Identify fanout-decouple toggle options
        fanout_toggle_options: list[bool] = [True, False] if bundle.fanout_results else [False]

        # 4. Expand symmetric Cartesian product across Layout x Relocatable x Pipeline x WG Topology
        legal: list[VerifiedPlan] = []
        rejected: list[VerifiedPlan] = []
        seen_fp: set[str] = set()
        stats = {
            "generated": 0,
            "unique": 0,
            "legal": 0,
            "rejected_smem": 0,
            "rejected_reg": 0,
            "rejected_async": 0,
            "rejected_deadlock": 0,
        }

        for layout_combo in layout_combos:
            conflict_map: dict[int, StopCandidate] = dict(
                zip(conflict_edge_ids, layout_combo)
            )
            for decouple_fanout in fanout_toggle_options:
                for reloc_combo in reloc_combos:
                    reloc_map = dict(zip(relocatable_edges, reloc_combo))
                    for stage_depth in cfg.stage_depths:
                        for topology in cfg.topologies:
                            is_ws = topology.startswith("ws_")
                            # Skip Hopper WS topologies on non-WS architectures (e.g. A100 sm_80)
                            if is_ws and not self.hw.supports_warp_specialization:
                                continue
                            # Skip ws_* when stage_depth == 1 (WS requires >=2 ring slots)
                            if is_ws and stage_depth < 2:
                                continue
                            reg_profiles = (
                                cfg.ws_reg_profiles
                                if is_ws
                                else ((255, 255),)
                            )
                            for prod_reg, cons_reg in reg_profiles:
                                pws_options = (
                                    cfg.post_ws_schedules
                                    if (
                                        is_ws
                                        and self.hw.supports_warp_specialization
                                        and stage_depth >= 2
                                        and cfg.post_ws_schedules
                                    )
                                    else ("none",)
                                )
                                for pws_sched in pws_options:
                                    if stats["unique"] >= cfg.max_candidates:
                                        break
                                    plan = self._build_single_plan(
                                        fg=fg,
                                        topo_order=topo_order,
                                        bundle=bundle,
                                        conflict_map=conflict_map,
                                        reloc_map=reloc_map,
                                        decouple_fanout=decouple_fanout,
                                        stage_depth=stage_depth,
                                        topology=topology,
                                        prod_reg=prod_reg,
                                        cons_reg=cons_reg,
                                        post_ws_schedule=pws_sched,
                                        cfg=cfg,
                                    )
                                    stats["generated"] += 1
                                    fp = plan.fingerprint(self.hw.arch)
                                    if fp in seen_fp:
                                        continue
                                    seen_fp.add(fp)
                                    stats["unique"] += 1

                                    rep = self.verifier.verify(fg, plan)
                                    vp = VerifiedPlan(plan=plan, report=rep)
                                    if rep.is_legal:
                                        legal.append(vp)
                                        stats["legal"] += 1
                                    else:
                                        rejected.append(vp)
                                        vtxt = " ".join(rep.violations)
                                        if "SMEM" in vtxt:
                                            stats["rejected_smem"] += 1
                                        if "reg" in vtxt.lower() or "RF" in vtxt:
                                            stats["rejected_reg"] += 1
                                        if not rep.async_contract_ok:
                                            stats["rejected_async"] += 1
                                        if not rep.deadlock_free:
                                            stats["rejected_deadlock"] += 1

        return ConstructedSchedulePool(
            graph_name=fg.name,
            legal_plans=tuple(legal),
            rejected_plans=tuple(rejected),
            stats=stats,
        )

    def _build_single_plan(
        self,
        *,
        fg: TileFlowGraph,
        topo_order: list[int],
        bundle: BppPlanBundle,
        conflict_map: dict[int, StopCandidate],
        reloc_map: dict[int, tuple[str, str]],
        decouple_fanout: bool,
        stage_depth: int,
        topology: str,
        prod_reg: int,
        cons_reg: int,
        post_ws_schedule: str,
        cfg: ScheduleSpaceConfig,
    ) -> JointPlan:
        is_ws = topology.startswith("ws_")
        num_warps = _topology_num_warps(topology, cfg.num_warps)
        ring_slots = _slots_for_stage(stage_depth, cfg.ring_slot_policy, is_ws)

        # Build NodeStates symmetrically with WarpGroup assignment & issue order
        node_states: dict[int, NodeState] = {}
        for idx, op_id in enumerate(topo_order):
            node = fg.nodes[op_id]
            if is_ws:
                wg_id = 0 if node.op_kind == "load" else 1
                quota = prod_reg if wg_id == 0 else cons_reg
            else:
                wg_id = 0
                quota = cons_reg
            node_states[op_id] = NodeState(
                op_id=op_id,
                op_kind=node.op_kind,
                layout=node.anchor_layout,
                perm_pi=None,
                warpgroup_id=wg_id,
                issue_order=idx,
                reg_quota=quota,
            )

        # Build CarrierSpecs & RepackSpecs for all edges
        carriers: dict[int, CarrierSpec] = {}
        repacks: list[RepackSpec] = []
        fanout_edge_map = {
            fo.consumer_edges[0]: fo for fo in bundle.fanout_results
        }

        # Redirect cross-branch (Direction 3 sibling turnaround) candidates onto their actual
        # sibling absorption edge so SMEM/Reg accounting & Codegen target the sibling Load!
        sibling_target_map: dict[int, StopCandidate] = {}
        sibling_origin_edges: dict[int, int] = {}
        for orig_eid, sc in conflict_map.items():
            tgt_eid = sc.carrier_spec.target_edge_id
            is_sib_turn = any("sibling_turn" in step for step in sc.propagation_trace)
            if (
                is_sib_turn
                and tgt_eid is not None
                and tgt_eid != orig_eid
                and tgt_eid in fg.edges
                and tgt_eid not in conflict_map
                and tgt_eid not in sibling_target_map
            ):
                sibling_target_map[tgt_eid] = sc
                sibling_origin_edges[orig_eid] = tgt_eid

        def _materialize_conflict_carrier(target_eid: int, sc: StopCandidate) -> CarrierSpec:
            base_cs = sc.carrier_spec
            if sc.repack_spec is not None:
                repacks.append(sc.repack_spec)
            if base_cs.storage_scope == "shared.dyn" and base_cs.carrier_kind in (
                "RingSMEM",
                "PrepackHBM",
            ):
                can_async_ring = True
                if (
                    base_cs.absorption is not None
                    and base_cs.absorption.path_kind in ("G2S", "G2R")
                    and not (
                        base_cs.absorption.can_cp_async
                        or (self.hw.supports_tma and base_cs.absorption.can_tma)
                    )
                ):
                    can_async_ring = False
                ver = ring_slots if (can_async_ring and stage_depth >= 2) else 1
                async_proto = (
                    "merged_ring_mbarrier" if self.hw.supports_tma else "cp_async_ring"
                )
                sync = (
                    async_proto
                    if (can_async_ring and ver >= 2)
                    else ("explicit_bar_cvt" if base_cs.stop_point == "stop0_cvt" else "none")
                )
                return CarrierSpec(
                    edge_id=target_eid,
                    carrier_kind=base_cs.carrier_kind,
                    stop_point=base_cs.stop_point,
                    version_count=ver,
                    storage_scope="shared.dyn",
                    sync_protocol=sync,
                    absorption=base_cs.absorption,
                    repack_matrix_a=base_cs.repack_matrix_a,
                    repack_hbm_map=base_cs.repack_hbm_map,
                    common_swizzle=base_cs.common_swizzle,
                    store_vec_bytes=base_cs.store_vec_bytes,
                    shfl_rounds=base_cs.shfl_rounds,
                    shfl_bfly_masks=base_cs.shfl_bfly_masks,
                    filtration_m_mid=base_cs.filtration_m_mid,
                    filtration_p_prop=base_cs.filtration_p_prop,
                    uses_ldsm_trans=base_cs.uses_ldsm_trans,
                    materialized_copy_mode=base_cs.materialized_copy_mode,
                    target_op_id=base_cs.target_op_id,
                    target_edge_id=base_cs.target_edge_id,
                )
            if base_cs.edge_id == target_eid:
                return base_cs
            return CarrierSpec(
                edge_id=target_eid,
                carrier_kind=base_cs.carrier_kind,
                stop_point=base_cs.stop_point,
                version_count=base_cs.version_count,
                storage_scope=base_cs.storage_scope,
                sync_protocol=base_cs.sync_protocol,
                absorption=base_cs.absorption,
                repack_matrix_a=base_cs.repack_matrix_a,
                repack_hbm_map=base_cs.repack_hbm_map,
                common_swizzle=base_cs.common_swizzle,
                store_vec_bytes=base_cs.store_vec_bytes,
                shfl_rounds=base_cs.shfl_rounds,
                shfl_bfly_masks=base_cs.shfl_bfly_masks,
                filtration_m_mid=base_cs.filtration_m_mid,
                filtration_p_prop=base_cs.filtration_p_prop,
                uses_ldsm_trans=base_cs.uses_ldsm_trans,
                materialized_copy_mode=base_cs.materialized_copy_mode,
                target_op_id=base_cs.target_op_id,
                target_edge_id=base_cs.target_edge_id,
            )

        for eid, edge in sorted(fg.edges.items()):
            # 1a. Conflict redirected onto this sibling edge via Direction 3
            if eid in sibling_target_map:
                carriers[eid] = _materialize_conflict_carrier(eid, sibling_target_map[eid])
                continue

            # 1b. Origin conflict edge whose permutation was pushed onto a sibling edge
            if eid in sibling_origin_edges:
                carriers[eid] = _default_edge_carrier(
                    fg, edge, stage_depth, ring_slots, supports_tma=self.hw.supports_tma
                )
                continue

            # 1c. Conflict edge absorbed on its own branch (Direction 1 / Direction 2 / In-place)
            if eid in conflict_map:
                carriers[eid] = _materialize_conflict_carrier(eid, conflict_map[eid])
                continue

            # 2. Fan-out load primary edge
            if eid in fanout_edge_map:
                fo = fanout_edge_map[eid]
                if decouple_fanout:
                    ver = ring_slots if (fo.restores_async_g2s and stage_depth >= 2) else 1
                    async_proto = (
                        "merged_ring_mbarrier" if self.hw.supports_tma else "cp_async_ring"
                    )
                    carriers[eid] = CarrierSpec(
                        edge_id=eid,
                        carrier_kind="DecoupledFanOut",
                        stop_point="fanout_decouple",
                        version_count=ver,
                        storage_scope="shared.dyn",
                        sync_protocol=async_proto if ver >= 2 else "none",
                        absorption=fo.decoupled_carrier.absorption,
                    )
                else:
                    # Undecoupled fanout disables async cp.async (Exp 2B behavior!)
                    carriers[eid] = CarrierSpec(
                        edge_id=eid,
                        carrier_kind="ScratchSMEM",
                        stop_point="stop0_cvt",
                        version_count=1,
                        storage_scope="shared.dyn",
                        sync_protocol="explicit_bar_cvt",
                        absorption=fo.decoupled_carrier.absorption,
                    )
                continue

            # 3. Relocatable intermediate edge (RS vs SS)
            if eid in reloc_map:
                mode, sync = reloc_map[eid]
                if mode == "SS":
                    carriers[eid] = CarrierSpec(
                        edge_id=eid,
                        carrier_kind="ScratchSMEM",
                        stop_point="stop1a_s2r",
                        version_count=1,
                        storage_scope="shared.dyn",
                        sync_protocol="none",
                    )
                else:
                    carriers[eid] = CarrierSpec(
                        edge_id=eid,
                        carrier_kind="RegDirect",
                        stop_point="paired_onchip",
                        version_count=1,
                        storage_scope="local.fragment",
                        sync_protocol=sync,
                    )
                continue

            # 4. Standard edge
            carriers[eid] = _default_edge_carrier(
                fg, edge, stage_depth, ring_slots, supports_tma=self.hw.supports_tma
            )

        # Build concise human-readable plan tag
        tag_parts = []
        if cfg.tile_shape:
            tag_parts.append("x".join(str(x) for x in cfg.tile_shape))
        tag_parts.extend([f"d{stage_depth}", topology])
        if is_ws:
            tag_parts.append(f"r{prod_reg}_{cons_reg}")
        if post_ws_schedule != "none":
            tag_parts.append(post_ws_schedule)
        for eid in sorted(conflict_map):
            sc = conflict_map[eid]
            suffix = f"_{sc.repack_spec.variant}" if sc.repack_spec else ""
            if eid in sibling_origin_edges:
                tag_parts.append(f"e{eid}->e{sibling_origin_edges[eid]}:{sc.stop_point}{suffix}")
            else:
                tag_parts.append(f"e{eid}:{sc.stop_point}{suffix}")
        for eid, (mode, sync) in sorted(reloc_map.items()):
            tag_parts.append(f"e{eid}:{mode}" + ("_early" if sync == "early_rs_release" else ""))

        return JointPlan(
            graph_name=fg.name,
            node_states=node_states,
            carriers=carriers,
            repacks=tuple(repacks),
            num_warps=num_warps,
            topology=topology,
            pipeline_stages=stage_depth,
            scratch_smem_bytes=cfg.scratch_smem_bytes,
            base_regs_per_thread=cfg.base_regs_per_thread,
            plan_tag="|".join(tag_parts),
            post_ws_schedule=post_ws_schedule,
            tile_shape=tuple(cfg.tile_shape),
        )

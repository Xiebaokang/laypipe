"""BPP Stage 3, 3.5 (Store Coalescing Closure), and Stage 4 Candidate Bundling."""

from __future__ import annotations

from dataclasses import dataclass

from laypipe.algebra import (
    CopyAbsorptionReport,
    F2Matrix,
    HierarchicalCopyAnalyzer,
    HybridAddressMap,
    LinearLayout,
    S2RPortSpec,
)
from laypipe.bpp.auto_marlin import (
    derive_coalesced_hbm_pack,
    derive_ldmatrix_repack_matrix,
)
from laypipe.bpp.conflict_diag import ConflictDiagnosis, diagnose_conflict
from laypipe.bpp.initializer import (
    AnchorFirstInitializer,
    ConflictEdge,
    FanOutConflict,
)
from laypipe.ir import CarrierSpec, FlowNode, RepackSpec, TileFlowGraph


@dataclass(frozen=True, slots=True)
class StopCandidate:
    """One non-redundant stop-point candidate for resolving a layout conflict."""

    stop_point: str
    carrier_spec: CarrierSpec
    repack_spec: RepackSpec | None
    comm_cost_cyc: float
    mem_cost_cyc: float
    store_closure_penalty_cyc: float
    repack_amortized_cyc: float
    total_cost_d1: float
    total_cost_d3: float
    store_vec_bytes: int | None = None
    notes: str = ""


@dataclass(frozen=True, slots=True)
class BppConflictResult:
    edge_id: int
    diagnosis: ConflictDiagnosis
    candidates: tuple[StopCandidate, ...]
    pareto_candidates: tuple[StopCandidate, ...]
    best_d1: StopCandidate
    best_d3: StopCandidate


@dataclass(frozen=True, slots=True)
class BppFanOutResult:
    load_op_id: int
    consumer_edges: tuple[int, ...]
    decoupled_carrier: CarrierSpec
    restores_async_g2s: bool


@dataclass(frozen=True, slots=True)
class BppPlanBundle:
    graph_name: str
    conflict_results: tuple[BppConflictResult, ...]
    fanout_results: tuple[BppFanOutResult, ...]


def _check_store_coalescing_closure(
    fg: TileFlowGraph,
    conflict: ConflictEdge,
) -> tuple[float, int | None]:
    """Stage 3.5: Forward-check downstream stores when consumer layout changes."""
    stores = fg.find_downstream_stores(conflict.dst_op)
    if not stores:
        return 0.0, None
    total_penalty = 0.0
    min_vec: int | None = None
    for st in stores:
        if st.boundary_attr is None or st.boundary_attr.hbm_map is None:
            continue
        if st.anchor_layout is None or st.permuted_store_layout is None:
            continue
        hbm_out = st.boundary_attr.hbm_map
        orig_rep = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
            st.anchor_layout.matrix,
            hbm_out,
            reg_cols=st.anchor_layout.in_dims.get("reg", 0),
            lane_cols=st.anchor_layout.in_dims.get("lane", 5),
        )
        perm_rep = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
            st.permuted_store_layout.matrix,
            hbm_out,
            reg_cols=st.permuted_store_layout.in_dims.get("reg", 0),
            lane_cols=st.permuted_store_layout.in_dims.get("lane", 5),
        )
        min_vec = perm_rep.max_vec_bytes if min_vec is None else min(min_vec, perm_rep.max_vec_bytes)
        delta_store = max(0.0, perm_rep.downgrade_cost_cyc - orig_rep.downgrade_cost_cyc)
        # Weight store width degradation by width ratio (16B -> 2B triggers 8x STG inflation).
        if perm_rep.max_vec_bytes < orig_rep.max_vec_bytes:
            width_ratio = orig_rep.max_vec_bytes / max(1, perm_rep.max_vec_bytes)
            delta_store += (width_ratio - 1.0) * 32.0
        loop_mult = 20.0 * max(1, st.loop_depth) if st.in_loop else 1.0
        total_penalty += delta_store * loop_mult
    return total_penalty, min_vec


def _pareto_filter_candidates(cands: list[StopCandidate]) -> tuple[StopCandidate, ...]:
    """Keep all candidates non-dominated across (total_cost_d1, total_cost_d3, zero_smem)."""
    retained: list[StopCandidate] = []
    for c in cands:
        is_zero_smem = c.carrier_spec.storage_scope != "shared.dyn"
        dominated = False
        for o in cands:
            if o is c:
                continue
            o_zero_smem = o.carrier_spec.storage_scope != "shared.dyn"
            if (
                o.total_cost_d1 <= c.total_cost_d1
                and o.total_cost_d3 <= c.total_cost_d3
                and (o_zero_smem >= is_zero_smem)
                and (
                    o.total_cost_d1 < c.total_cost_d1
                    or o.total_cost_d3 < c.total_cost_d3
                    or o_zero_smem > is_zero_smem
                )
            ):
                dominated = True
                break
        if not dominated:
            retained.append(c)
    return tuple(retained)


class BoundedPermPropagator:
    """Bounded Permutation Propagation (BPP) 4-stage engine coupled to CopyAnalyzer."""

    def __init__(self, fix_smem_toll_cyc: float = 48.0, supports_tma: bool = True) -> None:
        self.fix_smem_toll_cyc = fix_smem_toll_cyc
        self.supports_tma = bool(supports_tma)

    def run(self, fg: TileFlowGraph) -> BppPlanBundle:
        init = AnchorFirstInitializer.initialize(fg)
        diagnosed = [(c, diagnose_conflict(c)) for c in init.conflicts]
        diagnosed.sort(key=lambda pair: pair[1].priority_score, reverse=True)

        conflict_results: list[BppConflictResult] = []
        for conflict, diag in diagnosed:
            conflict_results.append(self._resolve_single_conflict(fg, conflict, diag))

        fanout_results: list[BppFanOutResult] = []
        for fo in init.fanout_conflicts:
            fanout_results.append(self._resolve_fanout(fg, fo))

        return BppPlanBundle(
            graph_name=fg.name,
            conflict_results=tuple(conflict_results),
            fanout_results=tuple(fanout_results),
        )

    def _resolve_single_conflict(
        self,
        fg: TileFlowGraph,
        conflict: ConflictEdge,
        diag: ConflictDiagnosis,
    ) -> BppConflictResult:
        edge = fg.edges[conflict.edge_id]
        dst_node = fg.nodes[conflict.dst_op]
        src_node = fg.nodes[conflict.src_op]
        load_node = fg.find_upstream_load(conflict.src_op)
        loop_mult = 20.0 * max(1, conflict.loop_depth) if conflict.in_loop else 1.0

        cands: list[StopCandidate] = []

        # Compute baseline HBM access cost ONLY when conflict directly feeds from a load
        # (not post-WGMMA epilogue conflicts where weight load is already tiled for MMA).
        base_hbm_cost = 0.0
        g2r_base: CopyAbsorptionReport | None = None
        direct_load_edge = src_node.op_kind in ("load", "elem", "cast", "reshape", "broadcast")
        if (
            direct_load_edge
            and load_node is not None
            and load_node.boundary_attr is not None
            and load_node.boundary_attr.hbm_map is not None
        ):
            g2r_base = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                conflict.m_src.matrix,
                load_node.boundary_attr.hbm_map,
                reg_cols=conflict.m_src.in_dims.get("reg", 0),
                lane_cols=conflict.m_src.in_dims.get("lane", 5),
            )
            base_hbm_cost = (
                g2r_base.downgrade_cost_cyc * loop_mult * load_node.boundary_attr.traffic_fraction
            )

        # --- Stop 0: Baseline in-place convert_layout ---
        cands.append(
            StopCandidate(
                stop_point="stop0_cvt",
                carrier_spec=CarrierSpec(
                    edge_id=edge.edge_id,
                    carrier_kind="ScratchSMEM" if diag.conflict_level in ("warp", "block") else "RegDirect",
                    stop_point="stop0_cvt",
                    version_count=1,
                    storage_scope="shared.dyn" if diag.conflict_level in ("warp", "block") else "local.fragment",
                    sync_protocol="explicit_bar_cvt" if diag.conflict_level in ("warp", "block") else "none",
                ),
                repack_spec=None,
                comm_cost_cyc=diag.orig_comm_cost_cyc,
                mem_cost_cyc=base_hbm_cost,
                store_closure_penalty_cyc=0.0,
                repack_amortized_cyc=0.0,
                total_cost_d1=diag.orig_comm_cost_cyc + base_hbm_cost,
                total_cost_d3=diag.orig_comm_cost_cyc + base_hbm_cost,
                notes="Baseline convert_layout",
            )
        )

        # --- Paired on-chip contraction-axis permutation (P_K, P_K) for fused dual-GEMM ---
        if (
            src_node.op_kind in ("wgmma", "mma")
            and dst_node.op_kind in ("wgmma", "mma")
            and dst_node.contraction_dim is not None
            and diag.broadcast_mode == "equal_broadcast"
        ):
            allow_reorder = True
            if dst_node.boundary_attr is not None:
                allow_reorder = dst_node.boundary_attr.allow_reduction_reorder
            if allow_reorder:
                cands.append(
                    StopCandidate(
                        stop_point="paired_onchip",
                        carrier_spec=CarrierSpec(
                            edge_id=edge.edge_id,
                            carrier_kind="RegDirect",
                            stop_point="paired_onchip",
                            version_count=1,
                            storage_scope="local.fragment",
                            sync_protocol="none",
                        ),
                        repack_spec=None,
                        comm_cost_cyc=0.0,
                        mem_cost_cyc=0.0,
                        store_closure_penalty_cyc=0.0,
                        repack_amortized_cyc=0.0,
                        total_cost_d1=0.0,
                        total_cost_d3=0.0,
                        notes=f"Paired contraction-axis perm ({dst_node.contraction_dim}) absorbed on-chip",
                    )
                )

        # Stage 3.5: Forward check downstream store coalescing closure!
        store_pen, store_vec = _check_store_coalescing_closure(fg, conflict)

        if load_node is not None and load_node.boundary_attr is not None:
            battr = load_node.boundary_attr
            hbm_orig = battr.hbm_map
            elem_bits = battr.elem_bits
            traffic = battr.traffic_fraction
            reg_cols = conflict.m_dst.in_dims.get("reg", 0)
            lane_cols = conflict.m_dst.in_dims.get("lane", 5)

            # --- Stop 1a: S2R / RingSMEM_Bridge absorption (no HBM modification) ---
            if hbm_orig is not None and hbm_orig.is_power_of_two_f2():
                a_smem = hbm_orig.to_f2_matrix()
                num_bits = a_smem.num_rows
                g2s_id = HierarchicalCopyAnalyzer.analyze_g2s(
                    F2Matrix.identity(num_bits),
                    elem_bits=elem_bits,
                    supports_tma=self.supports_tma,
                )
                s2r_target = dst_node.s2r_layout or conflict.m_dst
                phi_s2r = a_smem @ s2r_target.matrix
                sw_params, _, _ = HierarchicalCopyAnalyzer.synthesize_common_swizzle(
                    [
                        S2RPortSpec(
                            phi=phi_s2r,
                            reg_cols=s2r_target.in_dims.get("reg", reg_cols),
                            lane_cols=s2r_target.in_dims.get("lane", lane_cols),
                            elem_bits=elem_bits,
                            allow_ldsm_trans=dst_node.allow_ldsm_trans,
                        )
                    ],
                    num_bits=num_bits,
                    elem_bits=elem_bits,
                    tma_restricted=g2s_id.can_tma,
                )
                sw_mat = F2Matrix.make_xor_swizzle(num_bits, *sw_params)
                s2r_rep = HierarchicalCopyAnalyzer.analyze_s2r(
                    sw_mat @ phi_s2r,
                    reg_cols=s2r_target.in_dims.get("reg", reg_cols),
                    lane_cols=s2r_target.in_dims.get("lane", lane_cols),
                    elem_bits=elem_bits,
                    allow_ldsm_trans=dst_node.allow_ldsm_trans,
                )
                cost_d1 = (
                    HierarchicalCopyAnalyzer.smem_absorption_marginal_cost(
                        s2r_rep, depth_d=1, fix_toll_cyc=self.fix_smem_toll_cyc
                    )
                    * loop_mult
                    * traffic
                    + store_pen
                )
                cost_d3 = (
                    HierarchicalCopyAnalyzer.smem_absorption_marginal_cost(
                        s2r_rep, depth_d=3, fix_toll_cyc=self.fix_smem_toll_cyc
                    )
                    * loop_mult
                    * traffic
                    + store_pen
                )
                async_ring_proto = "merged_ring_mbarrier" if self.supports_tma else "cp_async_ring"
                cands.append(
                    StopCandidate(
                        stop_point="stop1a_s2r",
                        carrier_spec=CarrierSpec(
                            edge_id=edge.edge_id,
                            carrier_kind="RingSMEM",
                            stop_point="stop1a_s2r",
                            version_count=3 if g2s_id.can_cp_async else 1,
                            storage_scope="shared.dyn",
                            sync_protocol=async_ring_proto if g2s_id.can_cp_async else "explicit_bar_cvt",
                            absorption=s2r_rep,
                            common_swizzle=sw_params,
                            store_vec_bytes=store_vec,
                        ),
                        repack_spec=None,
                        comm_cost_cyc=0.0,
                        mem_cost_cyc=s2r_rep.downgrade_cost_cyc * loop_mult * traffic,
                        store_closure_penalty_cyc=store_pen,
                        repack_amortized_cyc=0.0,
                        total_cost_d1=cost_d1,
                        total_cost_d3=cost_d3,
                        store_vec_bytes=store_vec,
                        notes=f"RingSMEM_Bridge ({s2r_rep.selected_inst}, swz={sw_params}, bc={s2r_rep.bank_conflict_way})",
                    )
                )

            # --- Stop 1b: G2R DirectReg absorption (no HBM modification) ---
            if hbm_orig is not None:
                g2r_dst = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                    conflict.m_dst.matrix,
                    hbm_orig,
                    reg_cols=reg_cols,
                    lane_cols=lane_cols,
                )
                abs_mem_cyc = g2r_dst.downgrade_cost_cyc
                if g2r_dst.breaks_subbyte:
                    abs_mem_cyc += 120.0
                # Losing cp.async (<4B) hurts multi-stage pipelined d=3 execution heavily (Exp 1A).
                async_loss_d3 = (
                    (90.0 * loop_mult * traffic)
                    if (g2r_base is not None and g2r_base.can_cp_async and not g2r_dst.can_cp_async)
                    else 0.0
                )
                mem_cost = abs_mem_cyc * loop_mult * traffic
                cands.append(
                    StopCandidate(
                        stop_point="stop1b_g2r",
                        carrier_spec=CarrierSpec(
                            edge_id=edge.edge_id,
                            carrier_kind="RegDirect",
                            stop_point="stop1b_g2r",
                            version_count=1,
                            storage_scope="local.fragment",
                            sync_protocol="none",
                            absorption=g2r_dst,
                            store_vec_bytes=store_vec,
                        ),
                        repack_spec=None,
                        comm_cost_cyc=0.0,
                        mem_cost_cyc=mem_cost,
                        store_closure_penalty_cyc=store_pen,
                        repack_amortized_cyc=0.0,
                        total_cost_d1=mem_cost + store_pen,
                        total_cost_d3=mem_cost + async_loss_d3 + store_pen,
                        store_vec_bytes=store_vec,
                        notes=f"DirectReg ({g2r_dst.selected_inst}, sectors={g2r_dst.gmem_sectors_32b})",
                    )
                )

            # --- Stop 2: PrepackHBM (STRICTLY gated on static_weight!) ---
            if battr.mutability == "static_weight" and hbm_orig is not None:
                if dst_node.ldmatrix_layout is not None:
                    # Auto-Marlin algebraic path: A_new = M_ldmatrix * M_dst^{-1}
                    a_new = derive_ldmatrix_repack_matrix(
                        dst_node.ldmatrix_layout.matrix, conflict.m_dst.matrix
                    )
                    # Check unpacked G2S vs prepacked G2S + S2R:
                    g2s_packed = HierarchicalCopyAnalyzer.analyze_g2s(
                        F2Matrix.identity(a_new.num_rows),
                        elem_bits=elem_bits,
                        supports_tma=self.supports_tma,
                    )
                    phi_packed = a_new @ conflict.m_dst.matrix
                    s2r_packed = HierarchicalCopyAnalyzer.analyze_s2r(
                        phi_packed, reg_cols=reg_cols, lane_cols=lane_cols, elem_bits=elem_bits
                    )
                    repack = RepackSpec(
                        input_op_id=load_node.op_id,
                        tensor_name=load_node.name,
                        elem_bits=elem_bits,
                        tile_shape=battr.tile_shape,
                        full_shape=battr.full_shape,
                        orig_hbm_map=hbm_orig,
                        target_matrix_a=a_new,
                        target_hbm_map=None,
                        reuse_count_r=battr.reuse_count_r,
                        variant="marlin_4bit" if elem_bits == 4 else "ldmatrix_packed",
                    )
                    mem_cost = (g2s_packed.downgrade_cost_cyc + s2r_packed.downgrade_cost_cyc) * loop_mult
                    cands.append(
                        StopCandidate(
                            stop_point="stop2_prepack_hbm",
                            carrier_spec=CarrierSpec(
                                edge_id=edge.edge_id,
                                carrier_kind="PrepackHBM",
                                stop_point="stop2_prepack_hbm",
                                version_count=4 if g2s_packed.can_tma else 3,
                                storage_scope="shared.dyn",
                                sync_protocol="merged_ring_mbarrier" if self.supports_tma else "cp_async_ring",
                                absorption=s2r_packed,
                                repack_matrix_a=a_new,
                                store_vec_bytes=store_vec,
                            ),
                            repack_spec=repack,
                            comm_cost_cyc=0.0,
                            mem_cost_cyc=mem_cost,
                            store_closure_penalty_cyc=store_pen,
                            repack_amortized_cyc=0.0,
                            total_cost_d1=mem_cost + store_pen,
                            total_cost_d3=mem_cost + store_pen,
                            store_vec_bytes=store_vec,
                            notes=f"PrepackHBM ({g2s_packed.selected_inst} -> {s2r_packed.selected_inst})",
                        )
                    )
                else:
                    # Coalesced G2R HBM packing (e.g., MoE scale packed & vector)
                    a_packed, hbm_packed = derive_coalesced_hbm_pack(
                        conflict.m_dst, elem_bits=elem_bits
                    )
                    g2r_packed = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                        conflict.m_dst.matrix,
                        hbm_packed,
                        reg_cols=reg_cols,
                        lane_cols=lane_cols,
                    )
                    repack_packed = RepackSpec(
                        input_op_id=load_node.op_id,
                        tensor_name=load_node.name,
                        elem_bits=elem_bits,
                        tile_shape=battr.tile_shape,
                        full_shape=battr.full_shape,
                        orig_hbm_map=hbm_orig,
                        target_matrix_a=a_packed,
                        target_hbm_map=hbm_packed,
                        reuse_count_r=battr.reuse_count_r,
                        variant="packed",
                    )
                    # Absolute G2R cost on packed HBM (1 sector => dramatically below 8-sector direct).
                    packed_mem = g2r_packed.downgrade_cost_cyc * loop_mult * traffic
                    cands.append(
                        StopCandidate(
                            stop_point="stop2_prepack_hbm",
                            carrier_spec=CarrierSpec(
                                edge_id=edge.edge_id,
                                carrier_kind="PrepackHBM",
                                stop_point="stop2_prepack_hbm",
                                version_count=1,
                                storage_scope="local.fragment",
                                sync_protocol="none",
                                absorption=g2r_packed,
                                repack_matrix_a=a_packed,
                                repack_hbm_map=hbm_packed,
                                store_vec_bytes=store_vec,
                            ),
                            repack_spec=repack_packed,
                            comm_cost_cyc=0.0,
                            mem_cost_cyc=packed_mem,
                            store_closure_penalty_cyc=store_pen,
                            repack_amortized_cyc=0.0,
                            total_cost_d1=packed_mem + store_pen,
                            total_cost_d3=packed_mem + store_pen,
                            store_vec_bytes=store_vec,
                            notes=f"PrepackHBM packed (sectors={g2r_packed.gmem_sectors_32b}, vec={g2r_packed.max_vec_bytes}B)",
                        )
                    )
                    # Optional wider vector variant via register permutation R (kept for backend tuner)
                    if g2r_packed.best_reordered_vec_bytes > g2r_packed.max_vec_bytes:
                        repack_vec = RepackSpec(
                            input_op_id=load_node.op_id,
                            tensor_name=load_node.name,
                            elem_bits=elem_bits,
                            tile_shape=battr.tile_shape,
                            full_shape=battr.full_shape,
                            orig_hbm_map=hbm_orig,
                            target_matrix_a=a_packed,
                            target_hbm_map=hbm_packed,
                            reuse_count_r=battr.reuse_count_r,
                            variant="vector",
                        )
                        # Small reg-pressure tie-break penalty so packed is preferred unless tuner validates vector
                        vec_mem = packed_mem + 2.0 * loop_mult * traffic
                        cands.append(
                            StopCandidate(
                                stop_point="stop2_prepack_hbm",
                                carrier_spec=CarrierSpec(
                                    edge_id=edge.edge_id,
                                    carrier_kind="PrepackHBM",
                                    stop_point="stop2_prepack_hbm",
                                    version_count=1,
                                    storage_scope="local.fragment",
                                    sync_protocol="none",
                                    absorption=g2r_packed,
                                    repack_matrix_a=a_packed,
                                    repack_hbm_map=hbm_packed,
                                    store_vec_bytes=store_vec,
                                ),
                                repack_spec=repack_vec,
                                comm_cost_cyc=0.0,
                                mem_cost_cyc=vec_mem,
                                store_closure_penalty_cyc=store_pen,
                                repack_amortized_cyc=0.0,
                                total_cost_d1=vec_mem + store_pen,
                                total_cost_d3=vec_mem + store_pen,
                                store_vec_bytes=store_vec,
                                notes=f"PrepackHBM vector (reordered {g2r_packed.best_reordered_vec_bytes}B via R={g2r_packed.column_action})",
                            )
                        )

        best_d1 = min(cands, key=lambda c: (c.total_cost_d1, c.stop_point != "stop0_cvt"))
        best_d3 = min(cands, key=lambda c: (c.total_cost_d3, c.stop_point != "stop0_cvt"))
        pareto = _pareto_filter_candidates(cands)
        return BppConflictResult(
            edge_id=edge.edge_id,
            diagnosis=diag,
            candidates=tuple(cands),
            pareto_candidates=pareto,
            best_d1=best_d1,
            best_d3=best_d3,
        )

    def _resolve_fanout(self, fg: TileFlowGraph, fo: FanOutConflict) -> BppFanOutResult:
        load_node = fg.nodes[fo.load_op_id]
        elem_bits = load_node.boundary_attr.elem_bits if load_node.boundary_attr else 8
        hbm = load_node.boundary_attr.hbm_map if load_node.boundary_attr else None
        num_bits = len(hbm.bit_strides_units) if hbm is not None else fo.consumer_layouts[0].matrix.num_rows
        g2s_primary = HierarchicalCopyAnalyzer.analyze_g2s(
            F2Matrix.identity(num_bits),
            elem_bits=elem_bits,
            supports_tma=self.supports_tma,
        )
        carrier = CarrierSpec(
            edge_id=fo.consumer_edges[0],
            carrier_kind="DecoupledFanOut",
            stop_point="fanout_decouple",
            version_count=3 if g2s_primary.can_cp_async else 1,
            storage_scope="shared.dyn",
            sync_protocol="merged_ring_mbarrier" if self.supports_tma else "cp_async_ring",
            absorption=g2s_primary,
        )
        return BppFanOutResult(
            load_op_id=fo.load_op_id,
            consumer_edges=fo.consumer_edges,
            decoupled_carrier=carrier,
            restores_async_g2s=g2s_primary.can_cp_async,
        )

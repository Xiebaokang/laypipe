"""Stage 2: First-Principle 3-Law Unified Permutation Propagation & Conflict Absorption Engine.

Replaces ad-hoc operator pattern matching with ONE unified BFS graph solver (`propagate_and_absorb`)
driven strictly by 3 first-principle laws over GF(2):
  - Law 1 (Cross-Tier Address Decoupling, T = R * W):
      At ANY memory-tier boundary (HBM <-> SMEM <-> Reg <-> TC), solves for intermediate layout S
      so write mapping W in I_write and read mapping R in I_read (covers LDSM.T, arbitrary
      non-transpose bank-conflict-free Swizzle + vectorized LDS, direct LDG.128, Fan-Out
      splitting, and semantically-guarded static HBM prepack without pattern-matching `trans`!).
  - Law 2 (Intra-Tier Filtration Factorization, T = T_intra_warp * T_coarse):
      Decomposes ANY invertible conflict along F0=(bit+reg) c F1=(F0+lane) c F2=(F1+warp),
      pushing 128b-preserving coarse perms to adjacent Copy and emitting exact minimal Warp-SHFL
      rounds (bounded by hardware MIO budget `shfl_cap`).
  - Law 3 (Operator Semantic Invariance Group, T in G_op):
      Queries declarative `OpAlgebraRegistry` for kernel absorption (Reduce -> T <- I),
      sibling-branch propagation & head-on cancellation (T * T^{-1} = I), and bilinear duality.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from laypipe.algebra import (
    CopyAbsorptionReport,
    F2Matrix,
    FiltrationFactorizer,
    HierarchicalCopyAnalyzer,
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
    InitResult,
)
from laypipe.bpp.op_algebra import (
    Cost5D,
    OpAlgebraRegistry,
    is_pure_intra_thread_reg_rename,
    is_zero_cost_load_warp_align,
    pareto_prune_5d,
)
from laypipe.ir import CarrierSpec, FlowEdge, FlowNode, RepackSpec, TileFlowGraph

MAX_PROP_DEPTH = 8


@dataclass(frozen=True, slots=True)
class StopCandidate:
    """One non-redundant stop-point / absorption plan produced by the 3-Law BFS solver."""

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
    cost_5d: Cost5D | None = None
    propagation_trace: tuple[str, ...] = ()

    def effective_cost_5d(self) -> Cost5D:
        if self.cost_5d is not None:
            return self.cost_5d
        smem_tier = 1 if self.carrier_spec.storage_scope == "shared.dyn" else 0
        return Cost5D(
            comm_cyc=self.comm_cost_cyc,
            mem_d1_cyc=self.total_cost_d1,
            mem_d3_cyc=self.total_cost_d3,
            smem_tier=smem_tier,
            shfl_rounds=int(self.carrier_spec.shfl_rounds),
        )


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
    start_op_id: int,
) -> tuple[float, int | None]:
    """Forward-check downstream store ABI coalescing when consumer layout changes."""
    stores = fg.find_downstream_stores(start_op_id)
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
        if perm_rep.max_vec_bytes < orig_rep.max_vec_bytes:
            width_ratio = orig_rep.max_vec_bytes / max(1, perm_rep.max_vec_bytes)
            delta_store += (width_ratio - 1.0) * 32.0
        loop_mult = 20.0 * max(1, st.loop_depth) if st.in_loop else 1.0
        total_penalty += delta_store * loop_mult
    return total_penalty, min_vec


def _max_shfl_rounds_for_graph(fg: TileFlowGraph, hw: Any, is_epilogue: bool = False) -> int:
    if is_epilogue:
        return int(getattr(hw, "max_shfl_rounds_wgmma_ss", 3)) if hw is not None else 3
    has_wgmma = any(n.op_kind == "wgmma" for n in fg.nodes.values())
    supports_wgmma = bool(getattr(hw, "supports_wgmma", True)) if hw is not None else True
    if has_wgmma and supports_wgmma:
        return int(getattr(hw, "max_shfl_rounds_wgmma_ss", 3)) if hw is not None else 3
    return int(getattr(hw, "max_shfl_rounds_mma_lds", 1)) if hw is not None else 1


def _solve_in_place_smem_bridge(
    conflict: ConflictEdge,
    diag: ConflictDiagnosis,
    base_hbm_cost: float,
) -> StopCandidate:
    """Law 1 Fallback: materialize an in-place Reg -> SMEM -> Reg boundary at conflict edge."""
    is_cross_warp = diag.conflict_level in ("warp", "block")
    smem_tier = 1 if is_cross_warp else 0
    total = diag.orig_comm_cost_cyc + base_hbm_cost
    return StopCandidate(
        stop_point="stop0_cvt",
        carrier_spec=CarrierSpec(
            edge_id=conflict.edge_id,
            carrier_kind="ScratchSMEM" if is_cross_warp else "RegDirect",
            stop_point="stop0_cvt",
            version_count=1,
            storage_scope="shared.dyn" if is_cross_warp else "local.fragment",
            sync_protocol="explicit_bar_cvt" if is_cross_warp else "none",
        ),
        repack_spec=None,
        comm_cost_cyc=diag.orig_comm_cost_cyc,
        mem_cost_cyc=base_hbm_cost,
        store_closure_penalty_cyc=0.0,
        repack_amortized_cyc=0.0,
        total_cost_d1=total,
        total_cost_d3=total,
        notes="Law1 in-place bridge (convert_layout)",
        cost_5d=Cost5D(diag.orig_comm_cost_cyc, total, total, smem_tier, 0),
        propagation_trace=("in_place_bridge",),
    )


def _solve_cross_tier_load_boundary(
    fg: TileFlowGraph,
    load_node: FlowNode,
    cur_edge: FlowEdge,
    conflict: ConflictEdge,
    dst_node: FlowNode,
    m_src: LinearLayout,
    m_dst: LinearLayout,
    *,
    loop_mult: float,
    store_pen: float,
    store_vec: int | None,
    g2r_base: CopyAbsorptionReport | None,
    fix_smem_toll_cyc: float,
    supports_tma: bool,
    hw: Any,
    enable_filtration_shfl: bool,
    trace: tuple[str, ...],
    is_sibling_branch: bool = False,
) -> list[StopCandidate]:
    """Unified Law 1 (T = R * W) + Law 2 (Filtration Factorization) solver at ANY Load boundary.

    Handles BOTH transposed AND arbitrary non-transposed conflicts identically over GF(2):
      - Law 1a (HBM -> SMEM -> Reg): solves for bank-conflict-free Swizzle S and selects optimal
        S2R instruction (ldmatrix / LDSM.T / vectorized LDS.128/64/32) + async G2S (TMA/cp.async);
      - Law 1b (HBM -> Reg direct): evaluates direct G2R coalescing via HybridAddressMap;
      - Law 2  (Filtration SHFL): factors T = T_intra_warp * T_coarse keeping 128-bit LDG at 0B SMEM;
      - Law 1-HBM (Static Prepack): modifies S_HBM strictly when `mutability == "static_weight"`.
    """
    out: list[StopCandidate] = []
    if load_node.boundary_attr is None or load_node.boundary_attr.hbm_map is None:
        # Abstract Load without explicit HBM map: still check Law 1b zero-cost warp alignment!
        elem_bits_fb = load_node.boundary_attr.elem_bits if load_node.boundary_attr is not None else 16
        if store_pen <= 0.0 and is_zero_cost_load_warp_align(m_src, m_dst, None, elem_bits=elem_bits_fb):
            out.append(
                StopCandidate(
                    stop_point="stop1b_g2r",
                    carrier_spec=CarrierSpec(
                        edge_id=conflict.edge_id,
                        carrier_kind="RegDirect",
                        stop_point="stop1b_g2r",
                        version_count=1,
                        storage_scope="local.fragment",
                        sync_protocol="none",
                        store_vec_bytes=store_vec,
                        materialized_copy_mode="g2r",
                        target_op_id=load_node.op_id,
                        target_edge_id=cur_edge.edge_id,
                    ),
                    repack_spec=None,
                    comm_cost_cyc=0.0,
                    mem_cost_cyc=0.0,
                    store_closure_penalty_cyc=0.0,
                    repack_amortized_cyc=0.0,
                    total_cost_d1=0.0,
                    total_cost_d3=0.0,
                    store_vec_bytes=store_vec,
                    notes=f"Law1 Zero-Cost Load Warp Alignment on {load_node.name}",
                    cost_5d=Cost5D(0.0, 0.0, 0.0, 0, 0),
                    propagation_trace=trace + (f"law1_load_warp_align:{load_node.name}",),
                )
            )
        return out

    battr = load_node.boundary_attr
    hbm_orig = battr.hbm_map
    if len(hbm_orig.bit_strides_units) != m_dst.matrix.num_rows:
        return out
    elem_bits = battr.elem_bits
    traffic = battr.traffic_fraction
    reg_cols = m_dst.in_dims.get("reg", 0)
    lane_cols = m_dst.in_dims.get("lane", 5)

    # Localize branch-specific properties when Direction 3 crosses onto a sibling branch
    # so we never leak the origin branch's loop depth, G2R cp.async baseline, or S2R/LDSM hints!
    local_loop_mult = (
        (20.0 * max(1, load_node.loop_depth) if (load_node.in_loop and cur_edge.in_loop) else 1.0)
        if is_sibling_branch
        else loop_mult
    )
    local_dst_node = fg.nodes[cur_edge.dst_op] if is_sibling_branch else dst_node
    local_allow_ldsm = bool(local_dst_node.allow_ldsm_trans)
    if is_sibling_branch:
        local_g2r_base = (
            HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                m_src.matrix,
                hbm_orig,
                reg_cols=m_src.in_dims.get("reg", 0),
                lane_cols=m_src.in_dims.get("lane", 5),
            )
            if len(hbm_orig.bit_strides_units) == m_src.matrix.num_rows
            else None
        )
    else:
        local_g2r_base = g2r_base

    # --- Law 1a: HBM -> SMEM(S) -> Reg(R) (universal T = R * W, works for ANY non-transpose T!) ---
    if hbm_orig.is_power_of_two_f2():
        a_smem = hbm_orig.to_f2_matrix()
        num_bits = a_smem.num_rows
        if num_bits == m_dst.matrix.num_rows:
            g2s_id = HierarchicalCopyAnalyzer.analyze_g2s(
                F2Matrix.identity(num_bits),
                elem_bits=elem_bits,
                supports_tma=supports_tma,
            )
            use_dst_s2r = (
                (not is_sibling_branch)
                and dst_node.s2r_layout is not None
                and dst_node.s2r_layout.matrix.num_rows == num_bits
            )
            s2r_target = dst_node.s2r_layout if use_dst_s2r else m_dst
            assert s2r_target is not None
            phi_s2r = a_smem @ s2r_target.matrix
            sw_params, _, _ = HierarchicalCopyAnalyzer.synthesize_common_swizzle(
                [
                    S2RPortSpec(
                        phi=phi_s2r,
                        reg_cols=s2r_target.in_dims.get("reg", reg_cols),
                        lane_cols=s2r_target.in_dims.get("lane", lane_cols),
                        elem_bits=elem_bits,
                        allow_ldsm_trans=local_allow_ldsm,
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
                allow_ldsm_trans=local_allow_ldsm,
            )
            cost_d1 = (
                HierarchicalCopyAnalyzer.smem_absorption_marginal_cost(
                    s2r_rep, depth_d=1, fix_toll_cyc=fix_smem_toll_cyc
                )
                * local_loop_mult
                * traffic
                + store_pen
            )
            cost_d3 = (
                HierarchicalCopyAnalyzer.smem_absorption_marginal_cost(
                    s2r_rep, depth_d=3, fix_toll_cyc=fix_smem_toll_cyc
                )
                * local_loop_mult
                * traffic
                + store_pen
            )
            async_ring_proto = "merged_ring_mbarrier" if supports_tma else "cp_async_ring"
            uses_ldsm_t = bool(
                local_allow_ldsm and "ldmatrix" in s2r_rep.selected_inst.lower()
            )
            out.append(
                StopCandidate(
                    stop_point="stop1a_s2r",
                    carrier_spec=CarrierSpec(
                        edge_id=conflict.edge_id,
                        carrier_kind="RingSMEM",
                        stop_point="stop1a_s2r",
                        version_count=3 if g2s_id.can_cp_async else 1,
                        storage_scope="shared.dyn",
                        sync_protocol=async_ring_proto if g2s_id.can_cp_async else "explicit_bar_cvt",
                        absorption=s2r_rep,
                        common_swizzle=sw_params,
                        store_vec_bytes=store_vec,
                        uses_ldsm_trans=uses_ldsm_t,
                        materialized_copy_mode="g2s_swizzle_ldsm" if uses_ldsm_t else "g2s_swizzle",
                        target_op_id=load_node.op_id,
                        target_edge_id=cur_edge.edge_id,
                    ),
                    repack_spec=None,
                    comm_cost_cyc=0.0,
                    mem_cost_cyc=s2r_rep.downgrade_cost_cyc * local_loop_mult * traffic,
                    store_closure_penalty_cyc=store_pen,
                    repack_amortized_cyc=0.0,
                    total_cost_d1=cost_d1,
                    total_cost_d3=cost_d3,
                    store_vec_bytes=store_vec,
                    notes=(
                        f"Law1 CrossTier SMEM ({s2r_rep.selected_inst}, "
                        f"swz={sw_params}, bc={s2r_rep.bank_conflict_way})"
                    ),
                    cost_5d=Cost5D(0.0, cost_d1, cost_d3, 1, 0),
                    propagation_trace=trace + (f"law1_smem:{load_node.name}",),
                )
            )

    # --- Law 1b: Direct HBM -> Reg absorption (zero SMEM) ---
    g2r_dst = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
        m_dst.matrix,
        hbm_orig,
        reg_cols=reg_cols,
        lane_cols=lane_cols,
    )
    abs_mem_cyc = g2r_dst.downgrade_cost_cyc + (120.0 if g2r_dst.breaks_subbyte else 0.0)
    async_loss_d3 = (
        (90.0 * local_loop_mult * traffic)
        if (local_g2r_base is not None and local_g2r_base.can_cp_async and not g2r_dst.can_cp_async)
        else 0.0
    )
    mem_cost = abs_mem_cyc * local_loop_mult * traffic
    c_d1 = mem_cost + store_pen
    c_d3 = mem_cost + async_loss_d3 + store_pen
    is_zero_g2r = (
        store_pen <= 0.0
        and async_loss_d3 <= 0.0
        and not g2r_dst.breaks_subbyte
        and is_zero_cost_load_warp_align(m_src, m_dst, hbm_orig, elem_bits=elem_bits)
    )
    g2r_tag = f"law1_load_warp_align:{load_node.name}" if is_zero_g2r else f"law1_g2r:{load_node.name}"
    g2r_cost_5d = Cost5D(0.0, 0.0, 0.0, 0, 0) if is_zero_g2r else Cost5D(0.0, c_d1, c_d3, 0, 0)
    out.append(
        StopCandidate(
            stop_point="stop1b_g2r",
            carrier_spec=CarrierSpec(
                edge_id=conflict.edge_id,
                carrier_kind="RegDirect",
                stop_point="stop1b_g2r",
                version_count=1,
                storage_scope="local.fragment",
                sync_protocol="none",
                absorption=g2r_dst,
                store_vec_bytes=store_vec,
                materialized_copy_mode="g2r",
                target_op_id=load_node.op_id,
                target_edge_id=cur_edge.edge_id,
            ),
            repack_spec=None,
            comm_cost_cyc=0.0,
            mem_cost_cyc=0.0 if is_zero_g2r else mem_cost,
            store_closure_penalty_cyc=store_pen,
            repack_amortized_cyc=0.0,
            total_cost_d1=0.0 if is_zero_g2r else c_d1,
            total_cost_d3=0.0 if is_zero_g2r else c_d3,
            store_vec_bytes=store_vec,
            notes=(
                f"Law1 Zero-Cost Load Warp Alignment ({g2r_dst.selected_inst}, sectors={g2r_dst.gmem_sectors_32b})"
                if is_zero_g2r
                else f"Law1 DirectReg ({g2r_dst.selected_inst}, sectors={g2r_dst.gmem_sectors_32b})"
            ),
            cost_5d=g2r_cost_5d,
            propagation_trace=trace + (g2r_tag,),
        )
    )

    # --- Law 2: Filtration Factorization T = T_intra_warp * T_coarse (Copy + Warp-SHFL, 0B SMEM) ---
    if enable_filtration_shfl and m_src.in_dims == m_dst.in_dims:
        arch_cap = _max_shfl_rounds_for_graph(
            fg, hw, is_epilogue=(not (load_node.in_loop and cur_edge.in_loop) if is_sibling_branch else (not conflict.in_loop))
        )
        fres = FiltrationFactorizer.factorize_layouts(
            m_src,
            m_dst,
            elem_bits=elem_bits,
            target_vec_bytes=16,
            max_shfl_rounds=arch_cap,
        )
        if fres.success and fres.preserves_full_vec and fres.within_arch_budget and fres.m_mid is not None:
            g2r_mid = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                fres.m_mid,
                hbm_orig,
                reg_cols=reg_cols,
                lane_cols=lane_cols,
            )
            shfl_d1 = (18.0 * fres.shfl_rounds) * local_loop_mult * traffic
            shfl_d3 = (36.0 * fres.shfl_rounds) * local_loop_mult * traffic
            mid_mem = g2r_mid.downgrade_cost_cyc * local_loop_mult * traffic
            if g2r_mid.breaks_subbyte:
                mid_mem += 120.0 * local_loop_mult * traffic
            out.append(
                StopCandidate(
                    stop_point="stop1c_filtration_shfl",
                    carrier_spec=CarrierSpec(
                        edge_id=conflict.edge_id,
                        carrier_kind="FiltrationSHFL",
                        stop_point="stop1c_filtration_shfl",
                        version_count=1,
                        storage_scope="local.fragment",
                        sync_protocol="none",
                        absorption=g2r_mid,
                        store_vec_bytes=store_vec,
                        shfl_rounds=fres.shfl_rounds,
                        shfl_bfly_masks=fres.shfl_bfly_masks,
                        filtration_m_mid=fres.m_mid,
                        filtration_p_prop=fres.p_prop,
                        materialized_copy_mode="g2r_coarse_plus_shfl",
                        target_op_id=load_node.op_id,
                        target_edge_id=cur_edge.edge_id,
                    ),
                    repack_spec=None,
                    comm_cost_cyc=shfl_d1,
                    mem_cost_cyc=mid_mem,
                    store_closure_penalty_cyc=store_pen,
                    repack_amortized_cyc=0.0,
                    total_cost_d1=shfl_d1 + mid_mem + store_pen,
                    total_cost_d3=shfl_d3 + mid_mem + store_pen,
                    store_vec_bytes=store_vec,
                    notes=(
                        f"Law2 FiltrationSHFL ({fres.strategy_tag}, vec={g2r_mid.max_vec_bytes}B, "
                        f"shfl={fres.shfl_rounds}r, 0B SMEM)"
                    ),
                    cost_5d=Cost5D(
                        shfl_d1,
                        shfl_d1 + mid_mem + store_pen,
                        shfl_d3 + mid_mem + store_pen,
                        0,
                        fres.shfl_rounds,
                    ),
                    propagation_trace=trace + (f"law2_filtration:{load_node.name}",),
                )
            )

    # --- Law 1-HBM: Static Boundary Rewrite S_HBM (STRICTLY gated on static_weight!) ---
    if battr.mutability == "static_weight":
        use_dst_ldm = (
            (not is_sibling_branch)
            and dst_node.ldmatrix_layout is not None
            and dst_node.ldmatrix_layout.matrix.num_rows == m_dst.matrix.num_rows
        )
        if use_dst_ldm:
            assert dst_node.ldmatrix_layout is not None
            a_new = derive_ldmatrix_repack_matrix(dst_node.ldmatrix_layout.matrix, m_dst.matrix)
            g2s_packed = HierarchicalCopyAnalyzer.analyze_g2s(
                F2Matrix.identity(a_new.num_rows),
                elem_bits=elem_bits,
                supports_tma=supports_tma,
            )
            phi_packed = a_new @ m_dst.matrix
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
            mem_c = (g2s_packed.downgrade_cost_cyc + s2r_packed.downgrade_cost_cyc) * local_loop_mult
            tot = mem_c + store_pen
            out.append(
                StopCandidate(
                    stop_point="stop2_prepack_hbm",
                    carrier_spec=CarrierSpec(
                        edge_id=conflict.edge_id,
                        carrier_kind="PrepackHBM",
                        stop_point="stop2_prepack_hbm",
                        version_count=4 if g2s_packed.can_tma else 3,
                        storage_scope="shared.dyn",
                        sync_protocol="merged_ring_mbarrier" if supports_tma else "cp_async_ring",
                        absorption=s2r_packed,
                        repack_matrix_a=a_new,
                        store_vec_bytes=store_vec,
                        target_op_id=load_node.op_id,
                        target_edge_id=cur_edge.edge_id,
                    ),
                    repack_spec=repack,
                    comm_cost_cyc=0.0,
                    mem_cost_cyc=mem_c,
                    store_closure_penalty_cyc=store_pen,
                    repack_amortized_cyc=0.0,
                    total_cost_d1=tot,
                    total_cost_d3=tot,
                    store_vec_bytes=store_vec,
                    notes=f"Law1 StaticHBM ({g2s_packed.selected_inst} -> {s2r_packed.selected_inst})",
                    cost_5d=Cost5D(0.0, tot, tot, 1, 0),
                    propagation_trace=trace + (f"law1_hbm_prepack:{load_node.name}",),
                )
            )
        else:
            a_packed, hbm_packed = derive_coalesced_hbm_pack(m_dst, elem_bits=elem_bits)
            g2r_packed = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                m_dst.matrix, hbm_packed, reg_cols=reg_cols, lane_cols=lane_cols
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
            packed_mem = g2r_packed.downgrade_cost_cyc * local_loop_mult * traffic
            tot_p = packed_mem + store_pen
            out.append(
                StopCandidate(
                    stop_point="stop2_prepack_hbm",
                    carrier_spec=CarrierSpec(
                        edge_id=conflict.edge_id,
                        carrier_kind="PrepackHBM",
                        stop_point="stop2_prepack_hbm",
                        version_count=1,
                        storage_scope="local.fragment",
                        sync_protocol="none",
                        absorption=g2r_packed,
                        repack_matrix_a=a_packed,
                        repack_hbm_map=hbm_packed,
                        store_vec_bytes=store_vec,
                        target_op_id=load_node.op_id,
                        target_edge_id=cur_edge.edge_id,
                    ),
                    repack_spec=repack_packed,
                    comm_cost_cyc=0.0,
                    mem_cost_cyc=packed_mem,
                    store_closure_penalty_cyc=store_pen,
                    repack_amortized_cyc=0.0,
                    total_cost_d1=tot_p,
                    total_cost_d3=tot_p,
                    store_vec_bytes=store_vec,
                    notes=f"Law1 StaticHBM packed (sectors={g2r_packed.gmem_sectors_32b}, vec={g2r_packed.max_vec_bytes}B)",
                    cost_5d=Cost5D(0.0, tot_p, tot_p, 0, 0),
                    propagation_trace=trace + (f"law1_hbm_packed:{load_node.name}",),
                )
            )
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
                vec_mem = packed_mem + 2.0 * local_loop_mult * traffic
                tot_v = vec_mem + store_pen
                out.append(
                    StopCandidate(
                        stop_point="stop2_prepack_hbm",
                        carrier_spec=CarrierSpec(
                            edge_id=conflict.edge_id,
                            carrier_kind="PrepackHBM",
                            stop_point="stop2_prepack_hbm",
                            version_count=1,
                            storage_scope="local.fragment",
                            sync_protocol="none",
                            absorption=g2r_packed,
                            repack_matrix_a=a_packed,
                            repack_hbm_map=hbm_packed,
                            store_vec_bytes=store_vec,
                            target_op_id=load_node.op_id,
                            target_edge_id=cur_edge.edge_id,
                        ),
                        repack_spec=repack_vec,
                        comm_cost_cyc=0.0,
                        mem_cost_cyc=vec_mem,
                        store_closure_penalty_cyc=store_pen,
                        repack_amortized_cyc=0.0,
                        total_cost_d1=tot_v,
                        total_cost_d3=tot_v,
                        store_vec_bytes=store_vec,
                        notes=f"Law1 StaticHBM vector (reordered {g2r_packed.best_reordered_vec_bytes}B)",
                        cost_5d=Cost5D(0.0, tot_v, tot_v, 0, 0),
                        propagation_trace=trace + (f"law1_hbm_vector:{load_node.name}",),
                    )
                )
    return out


def _solve_cross_tier_store_boundary(
    fg: TileFlowGraph,
    store_node: FlowNode,
    cur_edge: FlowEdge,
    conflict: ConflictEdge,
    *,
    base_hbm_cost: float,
    hw: Any,
    enable_filtration_shfl: bool,
    trace: tuple[str, ...],
) -> list[StopCandidate]:
    """Unified Law 1 + Law 2 solver at a downstream Store ABI boundary (Epilogue STG.128 rescue)."""
    out: list[StopCandidate] = []
    if not enable_filtration_shfl:
        return out
    if (
        store_node.anchor_layout is None
        or store_node.permuted_store_layout is None
        or store_node.anchor_layout.in_dims != store_node.permuted_store_layout.in_dims
    ):
        return out

    st_bits = store_node.boundary_attr.elem_bits if store_node.boundary_attr else 16
    epi_cap = _max_shfl_rounds_for_graph(fg, hw, is_epilogue=True)
    f_st = FiltrationFactorizer.factorize_layouts(
        store_node.permuted_store_layout,
        store_node.anchor_layout,
        elem_bits=st_bits,
        target_vec_bytes=16,
        max_shfl_rounds=epi_cap,
    )
    # Output ABI contract: HBM output layout is immutable -> zero-SMEM Pre-Store Warp-SHFL is
    # legal strictly when orig_warp_cross_rank == 0 (pure intra-warp coalescing rescue!).
    if (
        f_st.success
        and f_st.orig_warp_cross_rank == 0
        and f_st.preserves_full_vec
        and f_st.within_arch_budget
    ):
        st_mult = 20.0 * max(1, store_node.loop_depth) if store_node.in_loop else 1.0
        epi_shfl_cyc = (24.0 * max(1, f_st.shfl_rounds)) * st_mult
        tot = epi_shfl_cyc + base_hbm_cost
        out.append(
            StopCandidate(
                stop_point="stop1c_prestore_shfl",
                carrier_spec=CarrierSpec(
                    edge_id=conflict.edge_id,
                    carrier_kind="FiltrationSHFL",
                    stop_point="stop1c_prestore_shfl",
                    version_count=1,
                    storage_scope="local.fragment",
                    sync_protocol="none",
                    store_vec_bytes=16,
                    shfl_rounds=f_st.shfl_rounds,
                    shfl_bfly_masks=f_st.shfl_bfly_masks,
                    filtration_m_mid=f_st.m_mid,
                    filtration_p_prop=f_st.p_prop,
                    materialized_copy_mode="prestore_shfl_stg128",
                    target_op_id=store_node.op_id,
                    target_edge_id=cur_edge.edge_id,
                ),
                repack_spec=None,
                comm_cost_cyc=epi_shfl_cyc,
                mem_cost_cyc=base_hbm_cost,
                store_closure_penalty_cyc=0.0,
                repack_amortized_cyc=0.0,
                total_cost_d1=tot,
                total_cost_d3=tot,
                store_vec_bytes=16,
                notes=f"Law2 PreStore_FiltrationSHFL ({f_st.shfl_rounds}r -> STG.128, 0B SMEM)",
                cost_5d=Cost5D(epi_shfl_cyc, tot, tot, 0, f_st.shfl_rounds),
                propagation_trace=trace + (f"law2_prestore:{store_node.name}",),
            )
        )
    return out


def propagate_and_absorb(
    fg: TileFlowGraph,
    conflict: ConflictEdge,
    diag: ConflictDiagnosis,
    *,
    hw: Any = None,
    fix_smem_toll_cyc: float = 48.0,
    supports_tma: bool = True,
    enable_filtration_shfl: bool = True,
    max_depth: int = MAX_PROP_DEPTH,
) -> tuple[tuple[StopCandidate, ...], tuple[StopCandidate, ...]]:
    """Core 3-Law Unified Bidirectional BFS Engine (`propagate_and_absorb(G, e*, T_init, H)`).

    Returns:
      - `all_plans`: Every legal absorption plan generated by Law 1 / Law 2 / Law 3;
      - `pareto_plans`: 5D hardware Pareto-optimal subset (auto-collapsing to 1 solution when
        a zero-cost (0,0,0,0,0) cancellation or semantic kernel absorption exists!).
    """
    edge0 = fg.edges[conflict.edge_id]
    src0 = fg.nodes[conflict.src_op]
    dst0 = fg.nodes[conflict.dst_op]
    loop_mult = 20.0 * max(1, conflict.loop_depth) if conflict.in_loop else 1.0
    store_pen, store_vec = _check_store_coalescing_closure(fg, conflict.dst_op)

    # Compute baseline HBM read cost if conflict feeds along a lossless chain from a load
    base_hbm_cost = 0.0
    g2r_base: CopyAbsorptionReport | None = None
    if src0.op_kind in ("load", "elem", "cast", "reshape", "broadcast", "view", "lop3_dequant", "fp4_dequant"):
        up_ld = fg.find_upstream_load(conflict.src_op)
        if (
            up_ld is not None
            and up_ld.boundary_attr is not None
            and up_ld.boundary_attr.hbm_map is not None
            and len(up_ld.boundary_attr.hbm_map.bit_strides_units) == conflict.m_src.matrix.num_rows
        ):
            g2r_base = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                conflict.m_src.matrix,
                up_ld.boundary_attr.hbm_map,
                reg_cols=conflict.m_src.in_dims.get("reg", 0),
                lane_cols=conflict.m_src.in_dims.get("lane", 5),
            )
            base_hbm_cost = g2r_base.downgrade_cost_cyc * loop_mult * up_ld.boundary_attr.traffic_fraction

    plans: list[StopCandidate] = []

    def _emit_zero_cost(reason: str, tr: tuple[str, ...]) -> None:
        plans.append(
            StopCandidate(
                stop_point="paired_onchip",
                carrier_spec=CarrierSpec(
                    edge_id=conflict.edge_id,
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
                notes=reason,
                cost_5d=Cost5D(0.0, 0.0, 0.0, 0, 0),
                propagation_trace=tr,
            )
        )

    # Law 2 degenerate 0-round case: pure intra-thread register slot rename -> 0 instructions,
    # Cost5D == (0,0,0,0,0) -> 5D Pareto automatically collapses to 1 unique zero-cost plan!
    if (
        src0.op_kind not in ("lop3_dequant", "fp4_dequant")
        and store_pen <= 0.0
        and is_pure_intra_thread_reg_rename(conflict.m_src, conflict.m_dst)
    ):
        _emit_zero_cost(
            "Law2 intra-thread register slot rename (0 SHFL, 0 SMEM)",
            ("law2_reg_rename",),
        )

    # Fallback: Law 1 in-place SMEM/Reg bridge
    plans.append(_solve_in_place_smem_bridge(conflict, diag, base_hbm_cost))

    t_init = diag.transform_t
    if t_init is None:
        t_init = F2Matrix.identity(conflict.m_dst.matrix.num_rows)

    # BFS state: (edge_id, m_src, m_dst, t_rem, trace, last_op_id, visited_edges)
    queue: deque[
        tuple[int, LinearLayout, LinearLayout, F2Matrix, tuple[str, ...], int, frozenset[int]]
    ] = deque()
    queue.append((edge0.edge_id, conflict.m_src, conflict.m_dst, t_init, (), -1, frozenset({edge0.edge_id})))
    visited: set[tuple[int, tuple[int, ...]]] = set()

    while queue:
        eid, m_s, m_d, t_rem, trace, last_op_id, path_edges = queue.popleft()
        state_key = (eid, t_rem.cols)
        if state_key in visited or len(trace) > max_depth:
            continue
        visited.add(state_key)

        # 1. Exact cancellation (T == I) -> record 0-cost solution!
        if t_rem.is_identity() and len(trace) > 0:
            _emit_zero_cost("Exact algebraic cancellation (T == I)", trace + ("cancel_identity",))
            continue

        cur_edge = fg.edges[eid]
        # 2. Inspect adjacent ops at BOTH endpoints of edge `eid`: (producer upstream, consumer downstream)
        endpoints: tuple[tuple[FlowNode, str], ...] = (
            (fg.nodes[cur_edge.src_op], "upstream"),
            (fg.nodes[cur_edge.dst_op], "downstream"),
        )
        for op, direction in endpoints:
            # Strictly simple path: never bounce immediately back into the op we just stepped out of!
            if op.op_id == last_op_id:
                continue
            trait = OpAlgebraRegistry.get(op.op_kind)

            # --- Law 1 + Law 2: Cross-Tier Memory Boundary (Load / Store) ---
            if trait.is_tier_boundary and op.op_kind == "load" and direction == "upstream":
                is_sib = any("sibling_turn" in step for step in trace)
                plans.extend(
                    _solve_cross_tier_load_boundary(
                        fg,
                        op,
                        cur_edge,
                        conflict,
                        dst0,
                        m_s,
                        m_d,
                        loop_mult=loop_mult,
                        store_pen=store_pen,
                        store_vec=store_vec,
                        g2r_base=g2r_base,
                        fix_smem_toll_cyc=fix_smem_toll_cyc,
                        supports_tma=supports_tma,
                        hw=hw,
                        enable_filtration_shfl=enable_filtration_shfl,
                        trace=trace,
                        is_sibling_branch=is_sib,
                    )
                )
                continue

            if trait.is_tier_boundary and op.op_kind == "store" and direction == "downstream":
                if store_pen > 0.0:
                    plans.extend(
                        _solve_cross_tier_store_boundary(
                            fg,
                            op,
                            cur_edge,
                            conflict,
                            base_hbm_cost=base_hbm_cost,
                            hw=hw,
                            enable_filtration_shfl=enable_filtration_shfl,
                            trace=trace,
                        )
                    )
                continue

            # --- View / Index Operator Composition (P_op^{-1} * M_req) ---
            p_view = trait.get_view_matrix(op)
            if p_view is not None and p_view.num_rows == m_d.matrix.num_rows:
                p_inv = p_view.inverse()
                if p_inv is not None:
                    new_m_d = LinearLayout(m_d.in_dims, m_d.out_dims, p_inv @ m_d.matrix)
                    t_next = m_s.invert_and_compose(new_m_d)
                    if t_next is not None:
                        next_edges = (
                            fg.in_edges(op.op_id) if direction == "upstream" else fg.out_edges(op.op_id)
                        )
                        if not next_edges:
                            if t_next.is_identity():
                                _emit_zero_cost(
                                    f"View composition cancelled T via {op.name}",
                                    trace + (f"fuse_view:{op.name}",),
                                )
                        else:
                            for ne in next_edges:
                                if ne.edge_id in path_edges:
                                    continue
                                queue.append(
                                    (
                                        ne.edge_id,
                                        m_s,
                                        new_m_d,
                                        t_next,
                                        trace + (f"fuse_view:{op.name}",),
                                        op.op_id,
                                        path_edges | {ne.edge_id},
                                    )
                                )
                        continue

            # --- Law 3: Operator Semantic Invariance Group G_op ---
            action = trait.check_invariance(op, cur_edge, direction, m_s, m_d, t_rem, fg, hw)
            if action.kind == "ABSORB_ZERO":
                _emit_zero_cost(action.reason, trace + (f"law3_absorb:{op.name}",))
            elif action.kind == "DUALITY_SWAP":
                # Hopper WGMMA algebraic duality: (A B)^T = B^T A^T maps Reg-RHS -> WGMMA-RS LHS!
                # Pays one tiny epilogue transpose outside the K-loop to eliminate 100% of RHS SMEM
                # staging, STS/LDS, and BAR inside every K-loop iteration.
                epilogue_dual_cyc = 16.0
                dual_total = epilogue_dual_cyc + base_hbm_cost + store_pen
                plans.append(
                    StopCandidate(
                        stop_point="stop1d_carrier_duality",
                        carrier_spec=CarrierSpec(
                            edge_id=conflict.edge_id,
                            carrier_kind="RegDirect",
                            stop_point="stop1d_carrier_duality",
                            version_count=1,
                            storage_scope="local.fragment",
                            sync_protocol="none",
                            store_vec_bytes=store_vec,
                            materialized_copy_mode="wgmma_rs_duality",
                        ),
                        repack_spec=None,
                        comm_cost_cyc=epilogue_dual_cyc,
                        mem_cost_cyc=base_hbm_cost,
                        store_closure_penalty_cyc=store_pen,
                        repack_amortized_cyc=0.0,
                        total_cost_d1=dual_total,
                        total_cost_d3=dual_total,
                        store_vec_bytes=store_vec,
                        notes=f"Law3 BilinearDuality (AB)^T = B^T A^T on {op.name} -> WGMMA-RS (0B RHS SMEM)",
                        cost_5d=Cost5D(epilogue_dual_cyc, dual_total, dual_total, 0, 0),
                        propagation_trace=trace + (f"duality_swap:{op.name}",),
                    )
                )
            elif action.kind == "FORWARD_TO":
                for ns in action.next_states:
                    if ns.edge_id in path_edges:
                        continue
                    queue.append(
                        (
                            ns.edge_id,
                            ns.m_src,
                            ns.m_dst,
                            ns.t_rem,
                            trace + (ns.step_tag,),
                            op.op_id,
                            path_edges | {ns.edge_id},
                        )
                    )

    # Deduplicate structurally identical stop candidates keeping lowest cost.
    # Include target boundary step tag so distinct branch stops (e.g. Prop_G vs Prop_X sibling)
    # are both preserved for Pareto pruning & Stage 3 joint search.
    dedup: dict[tuple[str, str, str, int, str], StopCandidate] = {}
    for p in plans:
        target_tag = p.propagation_trace[-1] if p.propagation_trace else ""
        key = (
            p.stop_point,
            p.carrier_spec.storage_scope,
            p.repack_spec.variant if p.repack_spec else "",
            int(p.carrier_spec.shfl_rounds),
            target_tag,
        )
        prev = dedup.get(key)
        if prev is None or (p.total_cost_d1 + p.total_cost_d3) < (prev.total_cost_d1 + prev.total_cost_d3):
            dedup[key] = p
    all_unique = tuple(dedup.values())

    # 3. 5D Hardware Cost Pareto Pruning (auto-collapses if (0,0,0,0,0) solution exists!)
    pareto = pareto_prune_5d(all_unique, lambda c: c.effective_cost_5d(), collapse_on_zero=True)
    return all_unique, pareto


class BoundedPermPropagator:
    """Stage 2 Engine: delegates unified conflict resolution to the 3-Law BFS `propagate_and_absorb`."""

    def __init__(
        self,
        fix_smem_toll_cyc: float = 48.0,
        supports_tma: bool = True,
        hw: Any = None,
        enable_filtration_shfl: bool = True,
    ) -> None:
        self.fix_smem_toll_cyc = fix_smem_toll_cyc
        self.hw = hw
        self.supports_tma = bool(hw.supports_tma) if hw is not None else bool(supports_tma)
        self.enable_filtration_shfl = bool(enable_filtration_shfl)

    def run(
        self,
        fg: TileFlowGraph,
        *,
        init_result: InitResult | None = None,
    ) -> BppPlanBundle:
        init = init_result if init_result is not None else AnchorFirstInitializer.initialize(fg)
        diagnosed = [(c, diagnose_conflict(c)) for c in init.conflicts]
        diagnosed.sort(key=lambda pair: pair[1].priority_score, reverse=True)

        conflict_results: list[BppConflictResult] = []
        for conflict, diag in diagnosed:
            all_cands, pareto = propagate_and_absorb(
                fg,
                conflict,
                diag,
                hw=self.hw,
                fix_smem_toll_cyc=self.fix_smem_toll_cyc,
                supports_tma=self.supports_tma,
                enable_filtration_shfl=self.enable_filtration_shfl,
            )
            # Select best_d1 / best_d3 strictly from the 5D Pareto frontier so pruned fallbacks
            # (e.g. stop0_cvt when a 0-cost law2_reg_rename / load_warp_align exists) never leak back!
            pick_pool = pareto if pareto else all_cands
            best_d1 = min(pick_pool, key=lambda c: (c.total_cost_d1, c.stop_point != "stop0_cvt"))
            best_d3 = min(pick_pool, key=lambda c: (c.total_cost_d3, c.stop_point != "stop0_cvt"))
            conflict_results.append(
                BppConflictResult(
                    edge_id=conflict.edge_id,
                    diagnosis=diag,
                    candidates=all_cands,
                    pareto_candidates=pareto,
                    best_d1=best_d1,
                    best_d3=best_d3,
                )
            )

        fanout_results: list[BppFanOutResult] = []
        for fo in init.fanout_conflicts:
            fanout_results.append(self._resolve_fanout(fg, fo))

        return BppPlanBundle(
            graph_name=fg.name,
            conflict_results=tuple(conflict_results),
            fanout_results=tuple(fanout_results),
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

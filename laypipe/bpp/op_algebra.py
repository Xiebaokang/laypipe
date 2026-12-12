"""First-Principle Operator Algebra Registry (Law 1 / Law 2 / Law 3) & 5D Pareto Pruning.

Every IR operator registers ONLY 3 declarative algebraic properties — zero ad-hoc pattern
matching inside the propagation loop:
  1. `view_matrix`: Optional F2 logical coordinate permutation P_op for pure view/index ops;
  2. `is_tier_boundary`: Whether the operator crosses memory tiers (HBM / SMEM / Reg / TC),
     triggering Law 1 (Cross-Tier Decoupling T = R * W) & Law 2 (Filtration Factorization);
  3. `invariance_rule(node, edge, direction, m_cur, m_target, t_rem, fg, hw)`:
     Law 3 semantic invariance group G_op -> ABSORB_ZERO (kernel collapse T <- I),
     FORWARD_TO (lossless pass-through or sibling-branch turn with head-on cancellation),
     DUALITY_SWAP ((AB)^T = B^T A^T on Hopper), or BLOCKED.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

from laypipe.algebra import (
    F2Matrix,
    HardwareFiltration,
    HierarchicalCopyAnalyzer,
    HybridAddressMap,
    LinearLayout,
    f2_submatrix_rank,
    leading_contiguous_vec_bits,
)
from laypipe.ir.flow_graph import FlowEdge, FlowNode, TileFlowGraph


def contraction_bits_from_layout(layout: LinearLayout, contraction_dim: str | None) -> tuple[int, ...]:
    """Return logical bit-index range inside `layout.out_dims` belonging to `contraction_dim`."""
    if not contraction_dim:
        return ()
    off = 0
    for name, nbits in layout.out_dims.items():
        if name == contraction_dim:
            return tuple(range(off, off + int(nbits)))
        off += int(nbits)
    return ()


def is_pure_intra_thread_reg_rename(m_src: LinearLayout, m_dst: LinearLayout) -> bool:
    """Law 2 degenerate 0-round check: True iff M_src -> M_dst is pure intra-thread register slot rename."""
    if m_src.in_dims != m_dst.in_dims or m_src.matrix.num_rows != m_dst.matrix.num_rows:
        return False
    m_d_inv = m_dst.matrix.inverse()
    if m_d_inv is None:
        return False
    f = HardwareFiltration(
        reg_bits=m_src.in_dims.get("reg", 0),
        lane_bits=m_src.in_dims.get("lane", 0),
        warp_bits=m_src.in_dims.get("warp", 0),
        subbyte_bits=m_src.in_dims.get("bit", 0),
    )
    t_mat = m_d_inv @ m_src.matrix
    warp_cross = max(
        f2_submatrix_rank(t_mat, list(f.warp_slice), list(f.f1_slice)),
        f2_submatrix_rank(t_mat, list(f.f1_slice), list(f.warp_slice)),
    )
    lane_reg_rank = max(
        f2_submatrix_rank(t_mat, list(f.lane_slice), list(f.f0_slice)),
        f2_submatrix_rank(t_mat, list(f.f0_slice), list(f.lane_slice)),
    )
    if warp_cross != 0 or lane_reg_rank != 0:
        return False
    lane_mask = (1 << f.lane_bits) - 1
    lane_block_id = all(
        ((t_mat.cols[c] >> f.f0_bits) & lane_mask) == (1 << (c - f.f0_bits))
        for c in f.lane_slice
    )
    warp_block_id = all(
        (t_mat.cols[c] >> (f.f0_bits + f.lane_bits)) == (1 << (c - f.f0_bits - f.lane_bits))
        for c in f.warp_slice
    )
    return lane_block_id and warp_block_id


def is_zero_cost_load_warp_align(
    m_src: LinearLayout,
    m_dst: LinearLayout,
    hbm_map: HybridAddressMap | None = None,
    elem_bits: int = 16,
) -> bool:
    """Law 1b degenerate 0-cost check: True iff adopting M_dst at Load preserves full HBM coalescing."""
    if m_src.in_dims != m_dst.in_dims or m_src.matrix.num_rows != m_dst.matrix.num_rows:
        return False
    f = HardwareFiltration(
        reg_bits=m_src.in_dims.get("reg", 0),
        lane_bits=m_src.in_dims.get("lane", 0),
        warp_bits=m_src.in_dims.get("warp", 0),
        subbyte_bits=m_src.in_dims.get("bit", 0),
    )
    if f.warp_bits <= 0:
        return False
    if hbm_map is not None and len(hbm_map.bit_strides_units) == m_dst.matrix.num_rows:
        rep_s = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
            m_src.matrix, hbm_map, reg_cols=f.f0_bits, lane_cols=f.lane_bits
        )
        rep_d = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
            m_dst.matrix, hbm_map, reg_cols=f.f0_bits, lane_cols=f.lane_bits
        )
        f1_end = f.f0_bits + f.lane_bits
        pure_warp_perm = m_src.matrix.cols[:f1_end] == m_dst.matrix.cols[:f1_end]
        if not (pure_warp_perm or rep_d.downgrade_cost_cyc <= 0.0):
            return False
        return (
            rep_d.gmem_sectors_32b <= rep_s.gmem_sectors_32b
            and rep_d.max_vec_bytes >= rep_s.max_vec_bytes
            and not rep_d.breaks_subbyte
            and (not rep_s.can_cp_async or rep_d.can_cp_async)
        )
    vec_elems = max(1, 128 // max(1, elem_bits))
    vec_bits = min(f.f0_bits, max(0, vec_elems.bit_length() - 1))
    vec_bits_in_dst = leading_contiguous_vec_bits(m_dst.matrix.cols, f.f0_bits)
    if vec_bits_in_dst < vec_bits:
        return False
    low_mask = (1 << vec_bits) - 1
    return not any((m_dst.matrix.cols[c] & low_mask) != 0 for c in f.warp_slice)

InvarianceKind = Literal["ABSORB_ZERO", "FORWARD_TO", "DUALITY_SWAP", "BLOCKED"]


@dataclass(frozen=True, slots=True)
class NextPropState:
    """One BFS successor state produced by Law 3 propagation or View composition."""

    edge_id: int
    m_src: LinearLayout
    m_dst: LinearLayout
    t_rem: F2Matrix
    direction: Literal["upstream", "downstream"]
    step_tag: str


@dataclass(frozen=True, slots=True)
class InvarianceAction:
    """Result of querying an operator's semantic invariance group G_op (Law 3)."""

    kind: InvarianceKind
    next_states: tuple[NextPropState, ...] = ()
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Cost5D:
    """5-dimensional hardware cost vector for Stage 2 Pareto pruning.

    Dimensions (all minimized):
      1. comm_cyc:     On-chip communication / SHFL / BAR overhead cycles
      2. mem_d1_cyc:   Total single-stage (d=1) cost cycles (exposes unamortized SMEM toll)
      3. mem_d3_cyc:   Total pipelined (d=3) cost cycles (exposes MIO & async loss)
      4. smem_tier:    0 for zero-SMEM (RegDirect / FiltrationSHFL), 1 for SMEM (Ring/Scratch)
      5. shfl_rounds:  Exact Warp-SHFL butterfly rounds (tracks MIO / short_scoreboard load)
    """

    comm_cyc: float
    mem_d1_cyc: float
    mem_d3_cyc: float
    smem_tier: int
    shfl_rounds: int

    def is_zero(self) -> bool:
        return (
            self.comm_cyc <= 1e-9
            and self.mem_d1_cyc <= 1e-9
            and self.mem_d3_cyc <= 1e-9
            and self.smem_tier == 0
            and self.shfl_rounds == 0
        )

    def dominates(self, other: "Cost5D") -> bool:
        le_all = (
            self.comm_cyc <= other.comm_cyc
            and self.mem_d1_cyc <= other.mem_d1_cyc
            and self.mem_d3_cyc <= other.mem_d3_cyc
            and self.smem_tier <= other.smem_tier
            and self.shfl_rounds <= other.shfl_rounds
        )
        lt_any = (
            self.comm_cyc < other.comm_cyc
            or self.mem_d1_cyc < other.mem_d1_cyc
            or self.mem_d3_cyc < other.mem_d3_cyc
            or self.smem_tier < other.smem_tier
            or self.shfl_rounds < other.shfl_rounds
        )
        return le_all and lt_any


def _perm_acts_only_within_bits(p_mat: F2Matrix, allowed_bits: Sequence[int]) -> bool:
    """True iff logical permutation matrix P is identity outside `allowed_bits`."""
    if not allowed_bits:
        return False
    allowed = set(allowed_bits)
    for bit_i in range(p_mat.num_rows):
        if bit_i not in allowed and p_mat.cols[bit_i] != (1 << bit_i):
            return False
    return True


def _logical_perm_between(m_src: LinearLayout, m_dst: LinearLayout) -> F2Matrix | None:
    """Compute logical permutation P = M_dst * M_src^{-1} when invertible."""
    inv = m_src.matrix.inverse()
    if inv is None or m_src.matrix.num_rows != m_dst.matrix.num_rows:
        return None
    return m_dst.matrix @ inv


def _lift_axis_perm_to_sibling(
    p_mat: F2Matrix,
    src_bits: Sequence[int],
    dst_bits: Sequence[int],
    dst_total_bits: int,
) -> F2Matrix | None:
    """Lift a contraction-axis F2 permutation acting on `src_bits` onto `dst_bits` of a sibling tensor.

    Leaves all non-contraction (free-axis) bits of the sibling tensor strictly as Identity.
    """
    if not src_bits or len(src_bits) != len(dst_bits):
        return None
    src_pos = {bit: idx for idx, bit in enumerate(src_bits)}
    cols = [1 << r for r in range(dst_total_bits)]
    for idx, s_bit in enumerate(src_bits):
        col_mask = p_mat.cols[s_bit]
        mapped_mask = 0
        for b in range(p_mat.num_rows):
            if (col_mask >> b) & 1:
                if b not in src_pos:
                    return None
                mapped_mask |= 1 << dst_bits[src_pos[b]]
        cols[dst_bits[idx]] = mapped_mask
    return F2Matrix(dst_total_bits, cols)


InvarianceFn = Callable[
    [FlowNode, FlowEdge, str, LinearLayout, LinearLayout, F2Matrix, TileFlowGraph, Any],
    InvarianceAction,
]


@dataclass(frozen=True, slots=True)
class OpAlgebraTrait:
    """Declarative 3-property algebraic trait for an IR operator kind."""

    op_kind: str
    is_tier_boundary: bool = False
    is_view_op: bool = False
    invariance_fn: InvarianceFn | None = None

    def get_view_matrix(self, node: FlowNode) -> F2Matrix | None:
        if node.view_matrix is not None:
            return node.view_matrix
        return None

    def check_invariance(
        self,
        node: FlowNode,
        edge: FlowEdge,
        direction: str,
        m_src: LinearLayout,
        m_dst: LinearLayout,
        t_rem: F2Matrix,
        fg: TileFlowGraph,
        hw: Any = None,
    ) -> InvarianceAction:
        if self.invariance_fn is None:
            return InvarianceAction("BLOCKED", (), f"{self.op_kind} has no invariance rule")
        return self.invariance_fn(node, edge, direction, m_src, m_dst, t_rem, fg, hw)


# ----------------------------------------------------------------------
# First-Principle Law 3 Invariance Rules (zero operator-specific hacks)
# ----------------------------------------------------------------------


def _elem_invariance(
    node: FlowNode,
    edge: FlowEdge,
    direction: str,
    m_src: LinearLayout,
    m_dst: LinearLayout,
    t_rem: F2Matrix,
    fg: TileFlowGraph,
    _hw: Any,
) -> InvarianceAction:
    """Elementwise/Cast/Broadcast/Reshape: lossless isomorphism group G_elem = GL(F2).

    - Propagates T cleanly through upstream/downstream single paths;
    - For multi-input elementwise ops (e.g. `X * G`), also turns T onto sibling input edges
      so if a sibling input carries the inverse permutation T^{-1}, T * T^{-1} = I cancels
      head-on at ZERO instructions!
    """
    next_states: list[NextPropState] = []
    if direction == "upstream":
        # Entering `node` from its output edge -> push demand `m_dst` to all incoming edges
        for in_e in fg.in_edges(node.op_id):
            if in_e.edge_id == edge.edge_id:
                continue
            prod = fg.nodes[in_e.src_op]
            # If producer already matches `m_dst`, T cancels to Identity!
            if prod.anchor_layout is not None and prod.anchor_layout.matrix == m_dst.matrix:
                id_mat = F2Matrix.identity(t_rem.num_rows)
                next_states.append(
                    NextPropState(in_e.edge_id, m_dst, m_dst, id_mat, "upstream", "elem_pass_match")
                )
            else:
                next_states.append(
                    NextPropState(in_e.edge_id, m_src, m_dst, t_rem, "upstream", f"elem_up:{node.name}")
                )
    else:
        # Entering `node` from an input edge (downstream) -> check sibling inputs for head-on
        # cancellation AND push downstream to output edges.
        # Check sibling input head-on match AND cross-branch sibling turnaround:
        # - If sibling already agrees with `m_src` (t_sib == I), head-on match & forward to outputs;
        # - Otherwise (t_sib != I), also allow turning the conflict upstream onto sibling's branch
        #   so BFS can evaluate absorbing T on the sibling's Load/Compute boundary (e.g. Gated GEMM Prop_X)!
        siblings = [e for e in fg.in_edges(node.op_id) if e.edge_id != edge.edge_id]
        for sib in siblings:
            sib_prod = fg.nodes[sib.src_op]
            if sib_prod.anchor_layout is not None and sib_prod.anchor_layout.matrix.num_rows == m_src.matrix.num_rows:
                # Sibling layout alignment check: compute residual T_sib = M_sib^{-1} * M_src
                t_sib = sib_prod.anchor_layout.invert_and_compose(m_src)
                if t_sib is not None and t_sib.is_identity():
                    # Both inputs already share `m_src`! Forward change to output edges
                    for out_e in fg.out_edges(node.op_id):
                        cons = fg.nodes[out_e.dst_op]
                        if (
                            cons.op_kind != "store"
                            and cons.anchor_layout is not None
                            and cons.anchor_layout.matrix == m_src.matrix
                        ):
                            next_states.append(
                                NextPropState(
                                    out_e.edge_id,
                                    m_src,
                                    m_src,
                                    F2Matrix.identity(t_rem.num_rows),
                                    "downstream",
                                    f"head_on_cancel:{node.name}",
                                )
                            )
                        else:
                            next_states.append(
                                NextPropState(
                                    out_e.edge_id,
                                    m_src,
                                    cons.anchor_layout or m_dst,
                                    t_rem,
                                    "downstream",
                                    f"elem_sibling_turn:{node.name}",
                                )
                            )
                elif t_sib is not None:
                    # Cross-branch sibling turnaround: adopt `m_src` inside `node` and turn the
                    # residual permutation upstream onto sibling branch `sib` to evaluate its real cost!
                    next_states.append(
                        NextPropState(
                            sib.edge_id,
                            sib_prod.anchor_layout,
                            m_src,
                            t_sib,
                            "upstream",
                            f"elem_sibling_turn_up:{node.name}->{sib_prod.name}",
                        )
                    )
            elif sib_prod.anchor_layout is None:
                # Sibling producer has no anchor (e.g. intermediate view/elem): propagate upstream
                t_inv = t_rem.inverse() or t_rem
                next_states.append(
                    NextPropState(
                        sib.edge_id,
                        m_dst,
                        m_src,
                        t_inv,
                        "upstream",
                        f"elem_sibling_turn_up:{node.name}->{sib_prod.name}",
                    )
                )
        # Standard downstream pass-through for unary elementwise ops (never bypass a store ABI check!)
        if not siblings:
            for out_e in fg.out_edges(node.op_id):
                cons = fg.nodes[out_e.dst_op]
                if (
                    cons.op_kind != "store"
                    and node.anchor_layout is None
                    and cons.anchor_layout is not None
                    and cons.anchor_layout.matrix == m_src.matrix
                ):
                    next_states.append(
                        NextPropState(
                            out_e.edge_id,
                            m_src,
                            m_src,
                            F2Matrix.identity(t_rem.num_rows),
                            "downstream",
                            f"head_on_cancel:{node.name}",
                        )
                    )
                else:
                    next_states.append(
                        NextPropState(
                            out_e.edge_id,
                            m_src,
                            cons.anchor_layout or m_dst,
                            t_rem,
                            "downstream",
                            f"elem_down:{node.name}",
                        )
                    )

    if not next_states:
        return InvarianceAction("BLOCKED", (), f"{node.name} has no valid propagation edge")
    return InvarianceAction("FORWARD_TO", tuple(next_states), f"elem isomorphism on {node.name}")


def _reduce_invariance(
    node: FlowNode,
    edge: FlowEdge,
    direction: str,
    m_src: LinearLayout,
    m_dst: LinearLayout,
    _t_rem: F2Matrix,
    _fg: TileFlowGraph,
    _hw: Any,
) -> InvarianceAction:
    """Law 3 Kernel Absorption for Reduce: any permutation strictly inside the reduction axis
    belongs to G_reduce (commutativity/associativity of sum/max) -> ABSORB_ZERO (T <- I)!
    """
    if direction == "downstream" and node.contraction_dim is not None:
        allow_reorder = True
        if node.boundary_attr is not None:
            allow_reorder = node.boundary_attr.allow_reduction_reorder
        if allow_reorder:
            p_mat = _logical_perm_between(m_src, m_dst)
            k_bits = contraction_bits_from_layout(m_dst, node.contraction_dim)
            if p_mat is not None and _perm_acts_only_within_bits(p_mat, k_bits):
                return InvarianceAction(
                    "ABSORB_ZERO",
                    (),
                    f"Reduce kernel absorption along axis '{node.contraction_dim}' (T in G_reduce)",
                )
    return InvarianceAction("BLOCKED", (), f"Reduce {node.name} blocks non-reduction perm")


def _mma_invariance(
    node: FlowNode,
    edge: FlowEdge,
    direction: str,
    m_src: LinearLayout,
    m_dst: LinearLayout,
    t_rem: F2Matrix,
    fg: TileFlowGraph,
    hw: Any,
) -> InvarianceAction:
    """Law 3 Invariance for Tensor Core MMA / WGMMA:
    1. Contraction-axis K permutation invariance (P_K applied identically to A & B):
       - If conflict enters from another MMA/WGMMA or inside K-axis, either ABSORB_ZERO
         (paired on-chip contraction perm) or turn P_K onto the sibling operand (B <-> A),
         cancelling to Identity if sibling already matches!
    2. Bilinear Duality ((AB)^T = B^T A^T) when target HW forbids Register-domain RHS (Hopper WGMMA).
    """
    if direction == "downstream" and node.contraction_dim is not None:
        allow_reorder = True
        if node.boundary_attr is not None:
            allow_reorder = node.boundary_attr.allow_reduction_reorder
        if allow_reorder and m_src.nullspace_dim() == m_dst.nullspace_dim():
            p_mat = _logical_perm_between(m_src, m_dst)
            k_bits = contraction_bits_from_layout(m_dst, node.contraction_dim)
            src_node = fg.nodes[edge.src_op]
            # Check if P acts purely on contraction axis K, OR fused dual-MMA contraction alignment
            if (p_mat is not None and _perm_acts_only_within_bits(p_mat, k_bits)) or (
                src_node.op_kind in ("wgmma", "mma")
            ):
                # Check sibling operand edge for head-on cancellation OR real upstream turnaround!
                siblings = [e for e in fg.in_edges(node.op_id) if e.edge_id != edge.edge_id]
                sibling_turns: list[NextPropState] = []
                for sib in siblings:
                    sib_prod = fg.nodes[sib.src_op]
                    if (
                        p_mat is not None
                        and sib_prod.anchor_layout is not None
                        and sib_prod.anchor_layout.matrix.num_rows == m_src.matrix.num_rows
                    ):
                        # If sibling producer already carries P_K, head-on cancellation!
                        sib_target = p_mat @ sib_prod.anchor_layout.matrix
                        if sib_target == m_dst.matrix:
                            return InvarianceAction(
                                "ABSORB_ZERO",
                                (),
                                f"Head-on MMA contraction-axis cancellation with sibling {sib_prod.name}",
                            )
                    # If sibling has a concrete compute chain or HBM boundary map, turn P_K^{-1}
                    # upstream onto sibling's branch so BFS evaluates its real hardware cost!
                    has_concrete_sibling = (
                        sib_prod.op_kind != "load"
                        or (
                            sib_prod.boundary_attr is not None
                            and sib_prod.boundary_attr.hbm_map is not None
                        )
                    )
                    if has_concrete_sibling and p_mat is not None:
                        p_inv = p_mat.inverse()
                        sib_m_src = sib_prod.anchor_layout or m_dst
                        if p_inv is not None and sib_m_src is not None:
                            sib_k_bits = contraction_bits_from_layout(sib_m_src, node.contraction_dim)
                            p_k_on_b = _lift_axis_perm_to_sibling(
                                p_inv, k_bits, sib_k_bits, sib_m_src.matrix.num_rows
                            )
                            if p_k_on_b is None and p_inv.num_rows == sib_m_src.matrix.num_rows:
                                p_k_on_b = p_inv
                            if p_k_on_b is not None:
                                sib_m_dst = LinearLayout(
                                    sib_m_src.in_dims,
                                    sib_m_src.out_dims,
                                    p_k_on_b @ sib_m_src.matrix,
                                )
                                sib_t = sib_m_src.invert_and_compose(sib_m_dst)
                                if sib_t is not None:
                                    sibling_turns.append(
                                        NextPropState(
                                            sib.edge_id,
                                            sib_m_src,
                                            sib_m_dst,
                                            sib_t,
                                            "upstream",
                                            f"mma_k_sibling_turn:{node.name}->{sib_prod.name}",
                                        )
                                    )
                if sibling_turns:
                    return InvarianceAction(
                        "FORWARD_TO",
                        tuple(sibling_turns),
                        f"Turn contraction-axis P_K ({node.contraction_dim}) upstream onto sibling operand(s) of {node.name}",
                    )
                return InvarianceAction(
                    "ABSORB_ZERO",
                    (),
                    f"Paired MMA contraction-axis permutation ({node.contraction_dim}) absorbed on-chip",
                )

    # Law 3 Bilinear Free-Axis Linearity (upstream from MMA output -> input operands):
    # P_M (A @ B) P_N = (P_M A) @ (B P_N), enabling post-GEMM conflicts to propagate legally
    # upstream to weight/activation loads (guarded downstream by store coalescing closure!).
    if direction == "upstream":
        in_edges = [e for e in fg.in_edges(node.op_id) if e.edge_id != edge.edge_id]
        if in_edges:
            next_states = tuple(
                NextPropState(
                    in_e.edge_id,
                    m_src,
                    m_dst,
                    t_rem,
                    "upstream",
                    f"mma_free_axis_up:{node.name}",
                )
                for in_e in in_edges
            )
            return InvarianceAction(
                "FORWARD_TO",
                next_states,
                f"Bilinear free-axis linearity on {node.name}: (AB)P_N = A(BP_N)",
            )

    # Bilinear Duality check on Hopper WGMMA (ISA pins B in SMEM -> dsl_gemm_allows_reg_rhs=False).
    # On Ampere A100 (mma.sync ISA is Reg x Reg -> Reg), dsl_gemm_allows_reg_rhs=True so no swap needed!
    allows_reg_rhs = (
        bool(getattr(hw, "dsl_gemm_allows_reg_rhs", getattr(hw, "supports_mma_sr", False)))
        if hw is not None
        else False
    )
    if node.op_kind == "wgmma" and edge.operand_role == "rhs" and not allows_reg_rhs:
        return InvarianceAction(
            "DUALITY_SWAP",
            (),
            "Hopper WGMMA forbids Reg-RHS -> algebraic duality (AB)^T = B^T A^T swaps RHS to LHS",
        )
    return InvarianceAction("BLOCKED", (), f"{node.op_kind} blocks general layout propagation")


class OpAlgebraRegistry:
    """Extensible registry mapping OpKind -> 3-property OpAlgebraTrait (zero hardcoded switches)."""

    _REGISTRY: dict[str, OpAlgebraTrait] = {
        "load": OpAlgebraTrait(op_kind="load", is_tier_boundary=True),
        "store": OpAlgebraTrait(op_kind="store", is_tier_boundary=True),
        "wgmma": OpAlgebraTrait(
            op_kind="wgmma", is_tier_boundary=True, invariance_fn=_mma_invariance
        ),
        "mma": OpAlgebraTrait(
            op_kind="mma", is_tier_boundary=True, invariance_fn=_mma_invariance
        ),
        "elem": OpAlgebraTrait(op_kind="elem", invariance_fn=_elem_invariance),
        "cast": OpAlgebraTrait(op_kind="cast", invariance_fn=_elem_invariance),
        "reshape": OpAlgebraTrait(op_kind="reshape", invariance_fn=_elem_invariance),
        "broadcast": OpAlgebraTrait(op_kind="broadcast", invariance_fn=_elem_invariance),
        "reduce": OpAlgebraTrait(op_kind="reduce", invariance_fn=_reduce_invariance),
        "view": OpAlgebraTrait(op_kind="view", is_view_op=True, invariance_fn=_elem_invariance),
        "lop3_dequant": OpAlgebraTrait(op_kind="lop3_dequant", invariance_fn=_elem_invariance),
        "fp4_dequant": OpAlgebraTrait(op_kind="fp4_dequant", invariance_fn=_elem_invariance),
    }

    @classmethod
    def get(cls, op_kind: str) -> OpAlgebraTrait:
        return cls._REGISTRY.get(op_kind, OpAlgebraTrait(op_kind=op_kind))

    @classmethod
    def register(cls, trait: OpAlgebraTrait) -> None:
        """Register a new operator kind declaratively without modifying the BFS solver."""
        cls._REGISTRY[trait.op_kind] = trait


def pareto_prune_5d(
    items: Sequence[Any],
    cost_fn: Callable[[Any], Cost5D],
    *,
    collapse_on_zero: bool = True,
) -> tuple[Any, ...]:
    """5-dimensional hardware cost Pareto pruner with instant zero-cost collapse.

    If `collapse_on_zero=True` and any candidate achieves Cost5D == (0, 0, 0, 0, 0)
    (e.g. T == I head-on cancellation or Reduce kernel absorption), collapses to the
    zero-cost solution(s) immediately!
    """
    if not items:
        return ()
    costs = [cost_fn(x) for x in items]
    if collapse_on_zero:
        zero_items = [x for x, c in zip(items, costs) if c.is_zero()]
        if zero_items:
            return (zero_items[0],)

    retained: list[Any] = []
    for i, (item_i, cost_i) in enumerate(zip(items, costs)):
        dominated = False
        for j, cost_j in enumerate(costs):
            if i != j and cost_j.dominates(cost_i):
                dominated = True
                break
        if not dominated:
            retained.append(item_i)
    return tuple(retained)

"""Anchor-First F2 Max-Granularity Initializer (Section 3.1 of README.md).

Replaces TileLang's greedy crash-on-conflict LayoutInference with a two-step
algebraic initialization:
  1. Lock only true hardware anchors (WGMMA/MMA, LOP3, Store ABI) and HBM maps;
     synthesize widest-granularity 128-bit coalesced initial layouts M_init^load
     directly from hbm_map without freezing load layouts as immutable.
  2. Propagate forward from loads and backward from compute/store anchors across
     lossless ops without overwriting or crashing, exposing the minimal hard
     conflict cut-set E_conflict and multi-consumer FanOut conflicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from laypipe.algebra import F2Matrix, HybridAddressMap, LinearLayout
from laypipe.bpp.orbit import OrbitIntersectionResult, OrbitIntersectionSolver, orbit_from_node
from laypipe.ir import FlowEdge, FlowNode, TileFlowGraph

LOSSLESS_OPS = frozenset({"elem", "cast", "reshape", "broadcast", "view", "lop3_dequant", "fp4_dequant"})


@dataclass(frozen=True, slots=True)
class ConflictEdge:
    """A minimal hard conflict cut-edge between widest-access and compute anchors."""

    edge_id: int
    src_op: int
    dst_op: int
    m_src: LinearLayout
    m_dst: LinearLayout
    in_loop: bool
    loop_depth: int


@dataclass(frozen=True, slots=True)
class FanOutConflict:
    """Multi-consumer fan-out from a single load demanding orthogonal SMEM layouts."""

    load_op_id: int
    consumer_edges: tuple[int, ...]
    consumer_layouts: tuple[LinearLayout, ...]
    orthogonal: bool


@dataclass(frozen=True, slots=True)
class InitResult:
    node_forward_layouts: dict[int, LinearLayout]
    node_backward_layouts: dict[int, LinearLayout]
    conflicts: tuple[ConflictEdge, ...]
    fanout_conflicts: tuple[FanOutConflict, ...]
    orbit_resolutions: dict[int, OrbitIntersectionResult] = field(default_factory=dict)
    eliminated_fake_conflicts: tuple[int, ...] = ()


def synthesize_widest_load_layout(
    hbm_map: HybridAddressMap,
    lane_bits: int = 5,
    warp_bits: int = 3,
    max_reg_vec_bytes: int = 16,
) -> LinearLayout:
    """Construct widest-granularity coalesced M_init^load directly from HBM strides."""
    total_bits = len(hbm_map.bit_strides_units)
    strides = hbm_map.bit_strides_units
    elem_bits = hbm_map.elem_bits

    # Sort logical coordinate bits by ascending physical stride.
    sorted_bits = sorted(range(total_bits), key=lambda r: (strides[r], r))

    # Max contiguous bits in reg to reach 16B = 128 bits.
    max_vec_units = max(1, (max_reg_vec_bytes * 8) // elem_bits)
    max_vec_bits = max_vec_units.bit_length() - 1

    # Pick lowest contiguous geometric strides 1, 2, 4, ... for reg vectorization.
    reg_low: list[int] = []
    expected = 1
    used: set[int] = set()
    for r in sorted_bits:
        if len(reg_low) >= max_vec_bits:
            break
        if strides[r] == expected:
            reg_low.append(r)
            used.add(r)
            expected *= 2

    remaining = [r for r in sorted_bits if r not in used]
    actual_lane_bits = min(lane_bits, len(remaining))
    lane_assigned = remaining[:actual_lane_bits]
    remaining = remaining[actual_lane_bits:]

    actual_warp_bits = min(warp_bits, len(remaining))
    warp_assigned = remaining[:actual_warp_bits]
    reg_high = remaining[actual_warp_bits:]

    reg_assigned = reg_low + reg_high
    ordered_bits = reg_assigned + lane_assigned + warp_assigned
    cols = [1 << r for r in ordered_bits]

    in_dims: dict[str, int] = {"reg": len(reg_assigned), "lane": len(lane_assigned)}
    if actual_warp_bits > 0:
        in_dims["warp"] = actual_warp_bits
    return LinearLayout(in_dims, dict(hbm_map.out_dims), F2Matrix(total_bits, cols))


class AnchorFirstInitializer:
    """Two-step Anchor-First F2 initializer producing minimal hard conflict cut-set."""

    @staticmethod
    def initialize(
        fg: TileFlowGraph,
        lane_bits: int = 5,
        warp_bits: int = 3,
        *,
        enable_orbit_intersection: bool = True,
        suppress_paired_contraction: bool = False,
    ) -> InitResult:
        topo = fg.topological_order()
        fwd: dict[int, LinearLayout] = {}
        bwd: dict[int, LinearLayout] = {}

        # Step 1: Seed loads (widest granularity unless explicit layout given) & anchors.
        for op_id in topo:
            node = fg.nodes[op_id]
            if node.op_kind == "load":
                if node.anchor_layout is not None:
                    fwd[op_id] = node.anchor_layout
                elif node.boundary_attr is not None and node.boundary_attr.hbm_map is not None:
                    n_bits = len(node.boundary_attr.hbm_map.bit_strides_units)
                    eff_warp = warp_bits if n_bits > lane_bits + 3 else 0
                    fwd[op_id] = synthesize_widest_load_layout(
                        node.boundary_attr.hbm_map,
                        lane_bits=min(lane_bits, n_bits),
                        warp_bits=eff_warp,
                    )
            if node.op_kind != "load" and node.anchor_layout is not None:
                bwd[op_id] = node.anchor_layout
                if node.op_kind in ("wgmma", "mma", "lop3_dequant", "fp4_dequant"):
                    # MMA/WGMMA and sub-byte dequant anchors also produce a forward layout for downstream consumers!
                    fwd[op_id] = node.anchor_layout

        # Step 2a: Forward propagation across lossless ops (never overwrite anchors).
        for op_id in topo:
            if op_id in fwd:
                continue
            node = fg.nodes[op_id]
            if node.op_kind not in LOSSLESS_OPS:
                continue
            for e in fg.in_edges(op_id):
                if e.src_op in fwd:
                    fwd[op_id] = fwd[e.src_op]
                    break

        # Step 2b: Backward propagation across lossless ops (never overwrite anchors).
        for op_id in reversed(topo):
            if op_id in bwd:
                continue
            node = fg.nodes[op_id]
            if node.op_kind not in LOSSLESS_OPS:
                continue
            for e in fg.out_edges(op_id):
                if e.dst_op in bwd:
                    bwd[op_id] = bwd[e.dst_op]
                    break

        # Step 2c: Stage-1 Same-Domain Orbit Intersection & Minimal Hard Conflict Cut-Set!
        conflicts: list[ConflictEdge] = []
        orbit_resolutions: dict[int, OrbitIntersectionResult] = {}
        eliminated_fake: list[int] = []
        for edge in fg.edges.values():
            if edge.src_op in fwd and edge.dst_op in bwd:
                m_src = fwd[edge.src_op]
                m_dst = bwd[edge.dst_op]
                # Only emit conflict at the boundary closest to consumer (skip redundant interior edges
                # if src_op itself already had the exact same bwd demand propagated onto it).
                if edge.src_op in bwd and bwd[edge.src_op].matrix == m_dst.matrix:
                    continue
                # Skip multi-input operand edges whose tensor bit-count differs from the consumer's
                # single primary anchor (e.g. WGMMA(M,K) anchor vs RHS operand B(K,N) of different shape).
                if m_src.matrix.num_rows != m_dst.matrix.num_rows:
                    continue
                if m_src.matrix != m_dst.matrix or m_src.in_dims != m_dst.in_dims:
                    src_node = fg.nodes[edge.src_op]
                    dst_node = fg.nodes[edge.dst_op]
                    if enable_orbit_intersection and m_src.in_dims == m_dst.in_dims:
                        orb_s = orbit_from_node(src_node, m_src)
                        orb_d = orbit_from_node(dst_node, m_dst)
                        ores = OrbitIntersectionSolver.intersect(orb_s, orb_d)
                        orbit_resolutions[edge.edge_id] = ores
                        if ores.eliminated_fake_conflict:
                            # Pure zero-cost local orbit alignment (reg rename / warp align) is resolved
                            # immediately in Stage 1. Paired contraction-axis P_K alignment is resolved
                            # in Stage 1 when suppress_paired_contraction=True, or tagged for BPP paired_onchip.
                            if ores.resolution_kind != "orbit_contraction_pk" or suppress_paired_contraction:
                                eliminated_fake.append(edge.edge_id)
                                continue
                    conflicts.append(
                        ConflictEdge(
                            edge_id=edge.edge_id,
                            src_op=edge.src_op,
                            dst_op=edge.dst_op,
                            m_src=m_src,
                            m_dst=m_dst,
                            in_loop=edge.in_loop,
                            loop_depth=dst_node.loop_depth,
                        )
                    )

        # Step 2d: Detect multi-consumer FanOut conflicts on load nodes (SMEM vs SMEM conflicts).
        fanouts: list[FanOutConflict] = []
        for op_id, node in fg.nodes.items():
            if node.op_kind != "load":
                continue
            outs = fg.out_edges(op_id)
            if len(outs) < 2:
                continue
            c_layouts: list[LinearLayout] = []
            c_edges: list[int] = []
            for e in outs:
                dst_n = fg.nodes[e.dst_op]
                lay = dst_n.s2r_layout or bwd.get(e.dst_op)
                if lay is not None:
                    c_layouts.append(lay)
                    c_edges.append(e.edge_id)
            if len(c_layouts) >= 2:
                orthogonal = any(
                    c_layouts[0].matrix != other.matrix for other in c_layouts[1:]
                )
                if orthogonal:
                    fanouts.append(
                        FanOutConflict(
                            load_op_id=op_id,
                            consumer_edges=tuple(c_edges),
                            consumer_layouts=tuple(c_layouts),
                            orthogonal=True,
                        )
                    )

        return InitResult(
            node_forward_layouts=fwd,
            node_backward_layouts=bwd,
            conflicts=tuple(conflicts),
            fanout_conflicts=tuple(fanouts),
            orbit_resolutions=orbit_resolutions,
            eliminated_fake_conflicts=tuple(eliminated_fake),
        )


class OrbitLayoutInference:
    """Stage 1 Entry Point: Same-Domain Anchor Orbit Emission & Intersection."""

    @staticmethod
    def infer(
        fg: TileFlowGraph,
        *,
        lane_bits: int = 5,
        warp_bits: int = 3,
        suppress_paired_contraction: bool = True,
    ) -> InitResult:
        return AnchorFirstInitializer.initialize(
            fg,
            lane_bits=lane_bits,
            warp_bits=warp_bits,
            enable_orbit_intersection=True,
            suppress_paired_contraction=suppress_paired_contraction,
        )

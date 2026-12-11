"""Stage 1: Same-Domain Anchor Orbit Emission & Zero-Cost Orbit Intersection over F2.

Replaces rigid matrix equality (`M_src == M_dst`) with algebraic equivalence-orbit
intersection `O(src) ^ O(dst) != empty`:
  1. Tensor Core contraction-axis K permutation invariance (P_K applied identically to A & B);
  2. Intra-thread register slot rename (block-diagonal identity on lane+warp);
  3. Parabolic warp-tiling subgroup freedom on memory anchors preserving low V_vec bits;
  4. Same-domain isolation (Reg vs Reg, SMEM vs SMEM, Sub-byte vs Reg).
"""

from __future__ import annotations

from dataclasses import dataclass

from laypipe.algebra import (
    F2Matrix,
    HardwareFiltration,
    HierarchicalCopyAnalyzer,
    HybridAddressMap,
    LinearLayout,
    f2_submatrix_rank,
    leading_contiguous_vec_bits,
)
from laypipe.ir.flow_graph import FlowNode


@dataclass(frozen=True, slots=True)
class AnchorOrbit:
    """Feasible hardware-equivalent layout orbit O(u) = { P_logic * M_base * G_hw } over F2."""

    name: str
    base_matrix: F2Matrix
    filtration: HardwareFiltration
    vec_reg_bits: int = 3
    free_warp_perm: bool = False
    free_reg_rename: bool = True
    free_elem_iso: bool = False
    contraction_bit_indices: tuple[int, ...] = ()
    hbm_map: HybridAddressMap | None = None


@dataclass(frozen=True, slots=True)
class OrbitIntersectionResult:
    """Exact outcome of testing O(src) ^ O(dst) != empty over GF(2)."""

    rigid_matrices_equal: bool
    orbit_intersected: bool
    eliminated_fake_conflict: bool
    resolution_kind: str  # "identical" | "orbit_contraction_pk" | "orbit_reg_rename" | "orbit_warp_align" | "irreducible" | "irreducible_noninvertible"
    aligned_matrix: F2Matrix | None
    warp_cross_rank_before: int
    lane_reg_rank_before: int
    paired_contraction_perm: F2Matrix | None = None


def filtration_from_layout(layout: LinearLayout) -> HardwareFiltration:
    return HardwareFiltration(
        reg_bits=layout.in_dims.get("reg", 0),
        lane_bits=layout.in_dims.get("lane", 0),
        warp_bits=layout.in_dims.get("warp", 0),
        subbyte_bits=layout.in_dims.get("bit", 0),
    )


def contraction_bits_from_layout(layout: LinearLayout, contraction_dim: str | None) -> tuple[int, ...]:
    """Return bit-index range inside layout.out_dims belonging to `contraction_dim` (e.g. 'k')."""
    if not contraction_dim:
        return ()
    off = 0
    for name, nbits in layout.out_dims.items():
        if name == contraction_dim:
            return tuple(range(off, off + int(nbits)))
        off += int(nbits)
    return ()


def orbit_from_node(node: FlowNode, layout: LinearLayout) -> AnchorOrbit:
    """Build Stage-1 AnchorOrbit directly from a FlowNode and its Stage-0 LinearLayout/ELL."""
    f = filtration_from_layout(layout)
    elem_bits = node.boundary_attr.elem_bits if node.boundary_attr is not None else 16
    if node.ell is not None:
        elem_bits = node.ell.elem_bits
    vec_elems = max(1, 128 // max(1, elem_bits))
    vec_bits = min(f.f0_bits, max(0, vec_elems.bit_length() - 1))

    freedoms = set(node.orbit_freedoms)
    free_warp = ("warp_perm" in freedoms) or (node.op_kind == "load" and f.warp_bits > 0)
    free_reg = ("reg_rename" in freedoms) or (node.op_kind not in ("lop3_dequant",))
    free_elem = ("elem_iso" in freedoms) or (node.op_kind in ("elem", "cast", "reshape", "broadcast"))
    k_bits = contraction_bits_from_layout(layout, node.contraction_dim)
    if node.boundary_attr is not None and not node.boundary_attr.allow_reduction_reorder:
        k_bits = ()

    return AnchorOrbit(
        name=node.name,
        base_matrix=layout.matrix,
        filtration=f,
        vec_reg_bits=vec_bits,
        free_warp_perm=free_warp,
        free_reg_rename=free_reg,
        free_elem_iso=free_elem,
        contraction_bit_indices=k_bits,
        hbm_map=node.boundary_attr.hbm_map if node.boundary_attr is not None else None,
    )


class OrbitIntersectionSolver:
    """Exact GF(2) solver checking whether two anchor orbits share a zero-conflict representative."""

    @staticmethod
    def intersect(src: AnchorOrbit, dst: AnchorOrbit) -> OrbitIntersectionResult:
        if src.filtration != dst.filtration or src.base_matrix.num_rows != dst.base_matrix.num_rows:
            return OrbitIntersectionResult(
                rigid_matrices_equal=False,
                orbit_intersected=False,
                eliminated_fake_conflict=False,
                resolution_kind="irreducible_dim_mismatch",
                aligned_matrix=None,
                warp_cross_rank_before=0,
                lane_reg_rank_before=0,
            )

        f = src.filtration
        m_s = src.base_matrix
        m_d = dst.base_matrix

        if m_s.cols == m_d.cols:
            return OrbitIntersectionResult(True, True, False, "identical", m_d, 0, 0)

        m_s_inv = m_s.inverse()
        m_d_inv = m_d.inverse()
        if m_s_inv is None or m_d_inv is None:
            return OrbitIntersectionResult(
                rigid_matrices_equal=False,
                orbit_intersected=False,
                eliminated_fake_conflict=False,
                resolution_kind="irreducible_noninvertible",
                aligned_matrix=None,
                warp_cross_rank_before=0,
                lane_reg_rank_before=0,
            )

        t_mat = m_d_inv @ m_s  # maps src hw coords -> dst hw coords
        warp_cross = max(
            f2_submatrix_rank(t_mat, list(f.warp_slice), list(f.f1_slice)),
            f2_submatrix_rank(t_mat, list(f.f1_slice), list(f.warp_slice)),
        )
        lane_reg_rank = max(
            f2_submatrix_rank(t_mat, list(f.lane_slice), list(f.f0_slice)),
            f2_submatrix_rank(t_mat, list(f.f0_slice), list(f.lane_slice)),
        )

        # Priority 1: Tensor Core contraction-axis K symmetry group P_K
        # P = M_dst @ M_src^{-1} acts ONLY inside contraction_bit_indices (identity outside K!)
        if dst.contraction_bit_indices:
            k_set = set(dst.contraction_bit_indices)
            p_mat = m_d @ m_s_inv
            outside_id = all(
                p_mat.cols[bit_i] == (1 << bit_i)
                for bit_i in range(f.n)
                if bit_i not in k_set
            )
            if outside_id:
                return OrbitIntersectionResult(
                    rigid_matrices_equal=False,
                    orbit_intersected=True,
                    eliminated_fake_conflict=True,
                    resolution_kind="orbit_contraction_pk",
                    aligned_matrix=m_d,
                    warp_cross_rank_before=warp_cross,
                    lane_reg_rank_before=lane_reg_rank,
                    paired_contraction_perm=p_mat,
                )

        # Priority 2: Pure intra-thread register slot rename (block-diagonal identity on lane & warp)
        if warp_cross == 0 and lane_reg_rank == 0:
            lane_mask = (1 << f.lane_bits) - 1
            lane_block_id = all(
                ((t_mat.cols[c] >> f.f0_bits) & lane_mask) == (1 << (c - f.f0_bits))
                for c in f.lane_slice
            )
            warp_block_id = all(
                (t_mat.cols[c] >> (f.f0_bits + f.lane_bits)) == (1 << (c - f.f0_bits - f.lane_bits))
                for c in f.warp_slice
            )
            if lane_block_id and warp_block_id and (src.free_reg_rename or dst.free_reg_rename):
                return OrbitIntersectionResult(
                    rigid_matrices_equal=False,
                    orbit_intersected=True,
                    eliminated_fake_conflict=True,
                    resolution_kind="orbit_reg_rename",
                    aligned_matrix=m_d,
                    warp_cross_rank_before=warp_cross,
                    lane_reg_rank_before=lane_reg_rank,
                )

        # Priority 3: Parabolic warp-tiling subgroup freedom on memory/load anchors
        # Adopting M_dst must preserve physical HBM coalescing (zero sector inflation / vec drop)
        # and keep warp columns outside the contiguous vectorization subspace V_vec.
        if src.free_warp_perm and f.warp_bits > 0:
            if src.hbm_map is not None:
                rep_s = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                    m_s, src.hbm_map, reg_cols=f.f0_bits, lane_cols=f.lane_bits
                )
                rep_d = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
                    m_d, src.hbm_map, reg_cols=f.f0_bits, lane_cols=f.lane_bits
                )
                coalescing_preserved = (
                    rep_d.gmem_sectors_32b <= rep_s.gmem_sectors_32b
                    and rep_d.max_vec_bytes >= rep_s.max_vec_bytes
                    and not rep_d.breaks_subbyte
                )
                if coalescing_preserved:
                    return OrbitIntersectionResult(
                        rigid_matrices_equal=False,
                        orbit_intersected=True,
                        eliminated_fake_conflict=True,
                        resolution_kind="orbit_warp_align",
                        aligned_matrix=m_d,
                        warp_cross_rank_before=warp_cross,
                        lane_reg_rank_before=lane_reg_rank,
                    )
            else:
                vec_bits_in_dst = leading_contiguous_vec_bits(m_d.cols, f.f0_bits)
                if vec_bits_in_dst >= src.vec_reg_bits:
                    low_mask = (1 << src.vec_reg_bits) - 1
                    warp_touches_low = any((m_d.cols[c] & low_mask) != 0 for c in f.warp_slice)
                    if not warp_touches_low:
                        return OrbitIntersectionResult(
                            rigid_matrices_equal=False,
                            orbit_intersected=True,
                            eliminated_fake_conflict=True,
                            resolution_kind="orbit_warp_align",
                            aligned_matrix=m_d,
                            warp_cross_rank_before=warp_cross,
                            lane_reg_rank_before=lane_reg_rank,
                        )

        return OrbitIntersectionResult(
            rigid_matrices_equal=False,
            orbit_intersected=False,
            eliminated_fake_conflict=False,
            resolution_kind="irreducible",
            aligned_matrix=None,
            warp_cross_rank_before=warp_cross,
            lane_reg_rank_before=lane_reg_rank,
        )

"""Hardware anchor library and algebraic offline repack matrix A_new solvers."""

from __future__ import annotations

from laypipe.algebra import F2Matrix, HybridAddressMap, LinearLayout


def make_marlin_int4_anchors() -> tuple[LinearLayout, LinearLayout, dict[str, int]]:
    """Construct 16x16 INT4 hardware anchors (M_dst = M_mma * R_lop3, M_ldmatrix).

    Logical coordinates y = [k0, k1, k2, k3 | n0, n1, n2, n3] (8 bits).
    Hardware coordinates x = [r0, r1, r2 | l0, l1, l2, l3, l4] (8 bits).
    """
    out_dims = {"k": 4, "n": 4}
    # M_dst = M_mma * R_lop3:
    #   r0->n3(7), r1->k3(3), r2->k0(0), l0->k1(1), l1->k2(2), l2->n0(4), l3->n1(5), l4->n2(6)
    m_dst_mat = F2Matrix.from_col_bits(8, [[7], [3], [0], [1], [2], [4], [5], [6]])
    m_dst = LinearLayout({"reg": 3, "lane": 5}, out_dims, m_dst_mat)
    # ldmatrix.m8n8.x1: 32 lanes x 1 uint32 (8 nibbles) contiguous across 128B block.
    m_ldmatrix = LinearLayout({"reg": 3, "lane": 5}, {"addr": 8}, F2Matrix.identity(8))
    return m_dst, m_ldmatrix, out_dims


def derive_ldmatrix_repack_matrix(m_ldmatrix: F2Matrix, m_dst: F2Matrix) -> F2Matrix:
    """Solve A_new = M_ldmatrix * M_dst^{-1} over GF(2) (auto-Marlin equation)."""
    inv = m_dst.inverse()
    if inv is None:
        raise ValueError("M_dst is not invertible; cannot derive direct ldmatrix repack matrix")
    return m_ldmatrix @ inv


def derive_coalesced_hbm_pack(
    m_dst: LinearLayout,
    elem_bits: int,
) -> tuple[F2Matrix, HybridAddressMap]:
    """Derive a coalesced tiled HBM packing matrix A_packed for G2R loads.

    Places low inner-group register bits and active non-broadcast lane bits in
    the lowest 5 byte bits (32B sector), guaranteeing gmem_sectors_32b == 1
    while enabling optional register-reordered vector wide loads.
    """
    out_dims = dict(m_dst.out_dims)
    total_bits = m_dst.matrix.num_rows
    reg_cols = m_dst.in_dims.get("reg", 0)
    lane_cols = m_dst.in_dims.get("lane", 0)

    ordered_logical_bits: list[int] = []
    seen: set[int] = set()

    def _add_single_bit_cols(col_range: range, skip_dims: set[int] | None = None) -> None:
        for c in col_range:
            col_val = m_dst.matrix.cols[c]
            if col_val == 0:
                continue
            # Extract single-bit or lowest-set logical bit driven by this hardware bit.
            for r in range(total_bits):
                if (col_val >> r) & 1 and r not in seen:
                    if skip_dims is not None and r in skip_dims:
                        continue
                    ordered_logical_bits.append(r)
                    seen.add(r)

    # Identify active lane logical bits first.
    lane_bit_set: set[int] = set()
    for c in range(reg_cols, reg_cols + lane_cols):
        col_val = m_dst.matrix.cols[c]
        for r in range(total_bits):
            if (col_val >> r) & 1:
                lane_bit_set.add(r)

    # 1. Put inner small-dim register bits (like g0, g1 in MoE scale) first so
    #    both packed (1 sector) and vector (4B wide read via R) are supported!
    dim_offsets: list[tuple[str, int, int]] = []
    off = 0
    for name, nbits in out_dims.items():
        dim_offsets.append((name, off, off + nbits))
        off += nbits

    # Innermost non-lane logical bits held in reg (smallest dim first, e.g., g0, g1).
    for _, lo, hi in sorted(dim_offsets, key=lambda item: item[2] - item[1]):
        for r in range(lo, hi):
            if r not in lane_bit_set and r not in seen:
                # Check if reg directly references bit r.
                in_reg = any(
                    (m_dst.matrix.cols[c] >> r) & 1 for c in range(reg_cols)
                )
                if in_reg and (hi - lo) <= 3:
                    ordered_logical_bits.append(r)
                    seen.add(r)

    # 2. Immediately pack active non-broadcast lane bits next -> all 32 lanes
    #    stay tightly inside 1 single 32B cache sector!
    _add_single_bit_cols(range(reg_cols, reg_cols + lane_cols))

    # 3. Remaining reg / warp logical bits in ascending order.
    _add_single_bit_cols(range(0, reg_cols))
    _add_single_bit_cols(range(reg_cols + lane_cols, m_dst.matrix.num_cols))
    for r in range(total_bits):
        if r not in seen:
            ordered_logical_bits.append(r)
            seen.add(r)

    # Build A_packed: maps logical bit r -> physical bit pos_of[r].
    pos_of = {r: pos for pos, r in enumerate(ordered_logical_bits)}
    a_cols = [1 << pos_of[r] for r in range(total_bits)]
    a_packed = F2Matrix(total_bits, a_cols)

    bit_strides = tuple(1 << pos_of[r] for r in range(total_bits))
    hbm_packed = HybridAddressMap(out_dims, elem_bits, bit_strides)
    return a_packed, hbm_packed

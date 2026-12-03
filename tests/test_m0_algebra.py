"""Comprehensive M0 verification suite covering GF(2) algebra & all 5 benchmarks."""

from __future__ import annotations

import unittest

from laypipe.algebra import (
    F2Matrix,
    HierarchicalCopyAnalyzer,
    HybridAddressMap,
    LinearLayout,
    S2RPortSpec,
)


class TestM0AlgebraAndCopyAnalyzer(unittest.TestCase):
    def test_core_gf2_operations_and_swizzle_involution(self) -> None:
        # Dependent columns over GF(2): [101, 011, 110] has rank 2.
        dep = F2Matrix(3, [0b101, 0b011, 0b110])
        self.assertEqual(dep.rank(), 2)
        ns = dep.nullspace_basis()
        self.assertEqual(len(ns), 1)
        self.assertEqual(dep.apply(ns[0]), 0)

        # Solve B * X = A for invertible & inconsistent systems.
        b = F2Matrix(3, [0b011, 0b101, 0b001])
        inv = b.inverse()
        self.assertIsNotNone(inv)
        assert inv is not None
        self.assertTrue((b @ inv).is_identity())

        rhs_bad = F2Matrix(3, [0b100])
        # All columns of dep lie in even-parity subspace; rhs [1,0,0] has odd parity.
        self.assertIsNone(dep.solve_left(rhs_bad))

        # Hopper XOR Swizzle<3, 3, 3> is an involution (S * S = I) and preserves 16B atomic low bits.
        sw = F2Matrix.make_xor_swizzle(12, b_bits=3, m_base=3, s_shift=3)
        self.assertTrue((sw @ sw).is_identity())
        self.assertTrue(sw.is_lower_atomic_identity(3))

    def test_marlin_4bit_auto_derivation_and_probes(self) -> None:
        """Case 2: Automatic Marlin 16x16 INT4 derivation via sub-byte b_{-1} + LOP3."""
        # Logical coordinates y = [k0, k1, k2, k3 | n0, n1, n2, n3] (8 bits)
        # Destination M_dst = M_mma * R_lop3 for hardware x = [r0, r1, r2 | l0..l4]:
        #   r0->n3(7), r1->k3(3), r2->k0(0), l0->k1(1), l1->k2(2), l2->n0(4), l3->n1(5), l4->n2(6)
        m_dst = F2Matrix.from_col_bits(8, [[7], [3], [0], [1], [2], [4], [5], [6]])
        # ldmatrix.m8n8.x1 nibble layout in 128B SMEM block: [r0..r2 | l0..l4] -> [a0..a7]
        m_ldmatrix = F2Matrix.identity(8)

        # Auto-derive A_marlin = M_ldmatrix * M_dst^{-1} (no hand-derived _get_perms!).
        m_dst_inv = m_dst.inverse()
        self.assertIsNotNone(m_dst_inv)
        assert m_dst_inv is not None
        a_marlin = m_ldmatrix @ m_dst_inv

        # Verify exact bit-mapping: a0..a7 <- [n3, k3, k0, k1, k2, n0, n1, n2]
        expected_a = F2Matrix.from_col_bits(8, [[2], [3], [4], [1], [5], [6], [7], [0]])
        self.assertEqual(a_marlin, expected_a)

        # Verify decoded elements held by lane 0 in uint32 nibbles 0..7 match LOP3 pairs.
        a_inv = a_marlin.inverse()
        assert a_inv is not None
        lane0_coords = []
        for nib in range(8):
            y = a_inv.apply(nib)  # lane=0 => phys = nib
            k = y & 0xF
            n = (y >> 4) & 0xF
            lane0_coords.append((k, n))
        self.assertEqual(
            lane0_coords,
            [(0, 0), (0, 8), (8, 0), (8, 8), (1, 0), (1, 8), (9, 0), (9, 8)],
        )

        # G2S on unpacked row-major HBM -> SMEM(A_marlin): breaks b_{-1}, rejects TMA & cp.async.
        # Row-major 16x16 INT4: [k0..k3, n0..n3] -> [n0..n3(0..3), k0..k3(4..7)]
        a_rowmajor = F2Matrix.from_col_bits(8, [[4], [5], [6], [7], [0], [1], [2], [3]])
        c_unpacked = a_marlin @ a_rowmajor.inverse()  # type: ignore[operator]
        g2s_unpacked = HierarchicalCopyAnalyzer.analyze_g2s(c_unpacked, elem_bits=4)
        self.assertFalse(g2s_unpacked.can_tma)
        self.assertFalse(g2s_unpacked.can_cp_async)
        self.assertTrue(g2s_unpacked.breaks_subbyte)
        self.assertGreater(g2s_unpacked.subbyte_unpack_ops, 0)
        self.assertEqual(g2s_unpacked.selected_inst, "LDG_Reg_STS")

        # G2S on offline-repacked HBM(A_marlin) -> SMEM(A_marlin): TMA approved!
        c_packed = a_marlin @ a_marlin.inverse()  # type: ignore[operator]
        g2s_packed = HierarchicalCopyAnalyzer.analyze_g2s(c_packed, elem_bits=4)
        self.assertTrue(g2s_packed.can_tma)
        self.assertEqual(g2s_packed.selected_inst, "TMA")
        self.assertEqual(g2s_packed.max_vec_bytes, 16)
        self.assertEqual(g2s_packed.tma_splits, 1)

        # S2R on SMEM(A_marlin): hits ldmatrix at zero downgrade cost and 0 bank conflicts.
        phi_marlin = a_marlin @ m_dst
        s2r_marlin = HierarchicalCopyAnalyzer.analyze_s2r(
            phi_marlin, reg_cols=3, lane_cols=5, elem_bits=4
        )
        self.assertEqual(s2r_marlin.selected_inst, "ldmatrix")
        self.assertEqual(s2r_marlin.max_vec_bytes, 4)
        self.assertEqual(s2r_marlin.bank_conflict_way, 1)
        self.assertEqual(s2r_marlin.downgrade_cost_cyc, 0.0)

    def test_moe_scale_hybrid_stride_90_variants(self) -> None:
        """Case 3: MoE K-loop scale (256x4 i8, stride_n=90, stride_g=1)."""
        # Logical dims: n (8 bits: 0..7), g (2 bits: 8..9)
        out_dims = {"n": 8, "g": 2}
        # Source #blocked3: reg=[n6,n7], lane=[g0,g1,n0,n1,n2], warp=[n3,n4,n5]
        m_src = LinearLayout.from_basis_map(
            in_dims={
                "reg": [[1 << 6, 0], [1 << 7, 0]],
                "lane": [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
                "warp": [[8, 0], [16, 0], [32, 0]],
            },
            out_dims=out_dims,
        )
        # Consumer #linear: reg=[n3,g0,g1,n7], lane=[0,0,n0,n1,n2], warp=[n4,n5,n6]
        m_dst = LinearLayout.from_basis_map(
            in_dims={
                "reg": [[8, 0], [0, 1], [0, 2], [1 << 7, 0]],
                "lane": [[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]],
                "warp": [[16, 0], [32, 0], [64, 0]],
            },
            out_dims=out_dims,
        )
        self.assertEqual(m_src.nullspace_dim(), 0)
        self.assertEqual(m_dst.nullspace_dim(), 2)
        self.assertEqual(m_src.quotient_level(m_dst), "warp")

        # Non-power-of-2 HBM strides: stride_n=90, stride_g=1.
        hbm_orig = HybridAddressMap.from_strides(out_dims, [90, 1], elem_bits=8)
        self.assertFalse(hbm_orig.is_power_of_two_f2())
        direct_rep = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
            m_dst.matrix, hbm_orig, reg_cols=4, lane_cols=5
        )
        self.assertEqual(direct_rep.gmem_sectors_32b, 8)
        self.assertEqual(direct_rep.max_vec_bytes, 1)
        self.assertEqual(direct_rep.free_broadcast_dim, 2)

        # Offline packed HBM layout: g0->1, g1->2, n0->4, n1->8, n2->16, n3..n7->32..512.
        hbm_packed = HybridAddressMap.from_strides(out_dims, [4, 1], elem_bits=8)
        packed_rep = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
            m_dst.matrix, hbm_packed, reg_cols=4, lane_cols=5
        )
        self.assertEqual(packed_rep.gmem_sectors_32b, 1)
        self.assertEqual(packed_rep.max_vec_bytes, 1)
        # Register permutation R moves r1(g0=+1), r2(g1=+2) to front -> 4B vector load!
        self.assertEqual(packed_rep.best_reordered_vec_bytes, 4)
        self.assertEqual(packed_rep.column_action[:2], (1, 2))

    def test_exp1a_exp4_bf16_gated_gemm_smem_bridge_and_stop_at_load(self) -> None:
        """Case 4: Exp 1A / Exp 4 BF16 Gated GEMM (64x64 BF16 tile)."""
        # Element-unit coordinates (12 bits): k0..k5 at [0..5], m0..m5 at [6..11]
        # 1) StopAtLoad_DirectReg: consumer wants column-major m0..m2 in reg on row-major HBM
        m_stop_at_load = F2Matrix.from_col_bits(
            12,
            [
                [6], [7], [8],  # reg steps along M (stride 64 elems)
                [0], [1], [2], [9], [10],  # lane
                [3], [4], [5], [11],  # warp
            ],
        )
        hbm_row_major = HybridAddressMap.from_strides({"k": 6, "m": 6}, [1, 64], elem_bits=16)
        stop_rep = HierarchicalCopyAnalyzer.analyze_g2r_hybrid(
            m_stop_at_load, hbm_row_major, reg_cols=3, lane_cols=5
        )
        self.assertEqual(stop_rep.max_vec_bytes, 2)
        self.assertFalse(stop_rep.can_cp_async)

        # 2) Pipeline_SMEM_Bridge: TMA/cp.async writes row-major; consumer reads transposed via LDSM.T
        c_g2s = F2Matrix.identity(12)
        g2s_rep = HierarchicalCopyAnalyzer.analyze_g2s(c_g2s, elem_bits=16)
        self.assertTrue(g2s_rep.can_tma)
        self.assertEqual(g2s_rep.selected_inst, "TMA")
        self.assertEqual(g2s_rep.max_vec_bytes, 16)

        # Two SMEM S2R consumer ports on the same 64x64 BF16 tile:
        #   Port 1 (normal ldmatrix consumer): reg=[k0, k3, k4], lane=[m0, m1, m2, k1, k2]
        #   Port 2 (transposed LDSM.T consumer): reg=[m0, k3, k4], lane=[m1, m2, k0, k1, k2]
        phi_read_normal = F2Matrix.from_col_bits(
            12, [[0], [3], [4], [6], [7], [8], [1], [2], [9], [10], [11], [5]]
        )
        phi_read_trans = F2Matrix.from_col_bits(
            12, [[6], [3], [4], [7], [8], [0], [1], [2], [9], [10], [11], [5]]
        )
        # Without swizzle, phi_read_trans has bank conflicts on m1, m2!
        unswizzled_s2r = HierarchicalCopyAnalyzer.analyze_s2r(
            phi_read_trans, reg_cols=3, lane_cols=5, elem_bits=16, allow_ldsm_trans=True
        )
        self.assertGreater(unswizzled_s2r.bank_conflict_way, 1)

        # Synthesize common Hopper TMA swizzle across both S2R consumer ports:
        sw_params, max_bc, min_vec = HierarchicalCopyAnalyzer.synthesize_common_swizzle(
            [
                S2RPortSpec(phi_read_normal, reg_cols=3, lane_cols=5, elem_bits=16),
                S2RPortSpec(
                    phi_read_trans,
                    reg_cols=3,
                    lane_cols=5,
                    elem_bits=16,
                    allow_ldsm_trans=True,
                ),
            ],
            num_bits=12,
            elem_bits=16,
            tma_restricted=True,
        )
        self.assertEqual(sw_params, (3, 3, 3))
        self.assertEqual(max_bc, 1)
        self.assertGreaterEqual(min_vec, 4)

        sw_mat = F2Matrix.make_xor_swizzle(12, *sw_params)
        s2r_normal = HierarchicalCopyAnalyzer.analyze_s2r(
            sw_mat @ phi_read_normal,
            reg_cols=3,
            lane_cols=5,
            elem_bits=16,
        )
        self.assertEqual(s2r_normal.bank_conflict_way, 1)

        s2r_swizzled = HierarchicalCopyAnalyzer.analyze_s2r(
            sw_mat @ phi_read_trans,
            reg_cols=3,
            lane_cols=5,
            elem_bits=16,
            allow_ldsm_trans=True,
        )
        self.assertEqual(s2r_swizzled.selected_inst, "LDSM.T")
        self.assertEqual(s2r_swizzled.bank_conflict_way, 1)
        self.assertEqual(s2r_swizzled.downgrade_cost_cyc, 0.0)
        # Principle 4: d=1 pays fixed SMEM+bar toll, d=3 amortizes to 0!
        self.assertEqual(
            HierarchicalCopyAnalyzer.smem_absorption_marginal_cost(s2r_swizzled, depth_d=3),
            0.0,
        )
        self.assertGreater(
            HierarchicalCopyAnalyzer.smem_absorption_marginal_cost(s2r_swizzled, depth_d=1),
            0.0,
        )

    def test_bank_conflict_broadcast_and_fp8_no_ldsm_trans(self) -> None:
        """Case 5: SMEM bank-conflict regimes & Hopper FP8 lacking LDSM.T."""
        # 5a. Unswizzled 128B-stride column read by 32 lanes (FP32, 32 bits -> [b2..b6] = [0..5)):
        #     lane bits [0..4] all step >= row bit 5 (bank 0) -> 32-way conflict!
        phi_32way = F2Matrix.from_col_bits(10, [[5], [6], [7], [8], [9]])
        rep_32 = HierarchicalCopyAnalyzer.analyze_s2r(
            phi_32way, reg_cols=0, lane_cols=5, elem_bits=32
        )
        self.assertEqual(rep_32.bank_conflict_way, 32)
        self.assertEqual(rep_32.free_broadcast_dim, 0)

        # 5b. 4-way broadcast + 8 stride-128B words -> 8-way conflict, free_broadcast_dim=2.
        phi_8way = F2Matrix.from_col_bits(10, [[0][:0], [0][:0], [5], [6], [7]])
        rep_8 = HierarchicalCopyAnalyzer.analyze_s2r(
            phi_8way, reg_cols=0, lane_cols=5, elem_bits=32
        )
        self.assertEqual(rep_8.free_broadcast_dim, 2)
        self.assertEqual(rep_8.bank_conflict_way, 8)

        # 5c. Full-warp broadcast -> 1-way (free broadcast, NO bank conflict).
        phi_bcast = F2Matrix.zero(10, 5)
        rep_bcast = HierarchicalCopyAnalyzer.analyze_s2r(
            phi_bcast, reg_cols=0, lane_cols=5, elem_bits=32
        )
        self.assertEqual(rep_bcast.free_broadcast_dim, 5)
        self.assertEqual(rep_bcast.bank_conflict_way, 1)

        # 5d. Sub-4B sharing across 4 lanes (FP8 bytes 0..3 inside the same 4B bank): 1-way!
        phi_sub4b = F2Matrix.from_col_bits(8, [[0], [1], [], [], []])
        rep_sub4b = HierarchicalCopyAnalyzer.analyze_s2r(
            phi_sub4b, reg_cols=0, lane_cols=5, elem_bits=8
        )
        self.assertEqual(rep_sub4b.bank_conflict_way, 1)

        # 5e. FP8 (8-bit) transposed S2R cannot use LDSM.T even with swizzle!
        phi_fp8_trans = F2Matrix.from_col_bits(
            12, [[7], [0], [1], [8], [9], [4], [5], [6], [10], [11], [2], [3]]
        )
        sw_fp8 = F2Matrix.make_xor_swizzle(12, b_bits=3, m_base=4, s_shift=3)
        rep_fp8 = HierarchicalCopyAnalyzer.analyze_s2r(
            sw_fp8 @ phi_fp8_trans,
            reg_cols=3,
            lane_cols=5,
            elem_bits=8,
            allow_ldsm_trans=True,
        )
        self.assertNotEqual(rep_fp8.selected_inst, "LDSM.T")
        self.assertTrue(rep_fp8.selected_inst.startswith("LDS."))
        self.assertGreater(rep_fp8.downgrade_cost_cyc, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

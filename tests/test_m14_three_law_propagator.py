"""M14: Verification of the 3-Law First-Principle Propagator (`OpAlgebraRegistry` + `propagate_and_absorb` BFS).

Verifies capabilities beyond ad-hoc template matching:
  1. Law 1 Non-Transpose Cross-Tier Absorption: arbitrary non-transpose conflict absorbed
     via T = R * W zero-bank-conflict XOR Swizzle + vectorized LDS (zero `trans` op needed);
  2. Law 2 Non-Transpose Filtration Factorization: bit-interleave / cross-warp conflict
     decomposed cleanly into T_coarse + minimal Warp-SHFL (0B SMEM, 0 BAR, bit-exact);
  3. Law 3a Reduce Kernel Absorption: permutation strictly inside reduction axis collapses
     to Cost5D == (0,0,0,0,0) with instant 5D Pareto collapse to 1 unique solution;
  4. Law 3b Multi-Input Sibling Head-On Cancellation (T * T^{-1} = I) through binary Elem;
  5. View Matrix Algebraic Composition: arbitrary `view_matrix = P_op` cancels T to Identity;
  6. Declarative Extensibility: registering a custom op in `OpAlgebraRegistry` works with
     zero edits to the BFS solver.
"""

from __future__ import annotations

import unittest

from laypipe.algebra import F2Matrix, HybridAddressMap, LinearLayout
from laypipe.bpp import (
    BoundedPermPropagator,
    Cost5D,
    InvarianceAction,
    OpAlgebraRegistry,
    OpAlgebraTrait,
    pareto_prune_5d,
)
from laypipe.ir import FlowEdge, FlowNode, TensorBoundaryAttr, TileFlowGraph
from laypipe.schedule import DEFAULT_HOPPER_SPEC


class TestM14ThreeLawFirstPrinciples(unittest.TestCase):
    def test_01_law1_non_transpose_cross_tier_swizzle_absorption(self) -> None:
        """Law 1: Arbitrary NON-TRANSPOSE bit-mix conflict absorbed by T = R * W (bc 8->1, no LDSM.T)."""
        # 32x64 FP16 tile (11 bits: col [0..5] = 64 halfs = 128B row stride, row [6..10] = 32 rows):
        # Consumer demands a NON-TRANSPOSE layout (reg=[0] 4B LDS.32, lane=[1, 2, 6, 7, 8], warp=[3,4,5,9,10]):
        # On linear SMEM, lane bits [6,7,8] all hit the SAME bank (8-way bank conflict!);
        # Law 1 T = R * W synthesizes XOR Swizzle(b=3, m=3, s=3) -> ZERO bank conflict (bc == 1) with NO trans!
        from laypipe.algebra import HierarchicalCopyAnalyzer

        hbm = HybridAddressMap.from_strides({"c": 6, "r": 5}, [1, 64], elem_bits=16)
        m_load = LinearLayout({"reg": 1, "lane": 5, "warp": 5}, {"c": 6, "r": 5}, F2Matrix.identity(11))
        m_non_trans = LinearLayout(
            {"reg": 1, "lane": 5, "warp": 5},
            {"c": 6, "r": 5},
            F2Matrix.from_col_bits(11, [[0], [1], [2], [6], [7], [8], [3], [4], [5], [9], [10]]),
        )
        # Confirm linear SMEM suffers 8-way bank conflict before Law 1 Swizzle synthesis!
        linear_rep = HierarchicalCopyAnalyzer.analyze_s2r(
            hbm.to_f2_matrix() @ m_non_trans.matrix, reg_cols=1, lane_cols=5, elem_bits=16, allow_ldsm_trans=False
        )
        self.assertEqual(linear_rep.bank_conflict_way, 8)

        fg = TileFlowGraph("non_transpose_law1")
        fg.add_node(
            FlowNode(
                0,
                "X_load",
                "load",
                anchor_layout=m_load,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm, elem_bits=16),
            )
        )
        fg.add_node(
            FlowNode(1, "rope_non_trans", "elem", anchor_layout=m_non_trans, allow_ldsm_trans=False)
        )
        fg.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384, elem_bits=16))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC, enable_orbit_intersection=False).run(fg)
        self.assertEqual(len(bundle.conflict_results), 1)
        cr = bundle.conflict_results[0]
        stop1a = [c for c in cr.candidates if c.stop_point == "stop1a_s2r"]
        self.assertEqual(len(stop1a), 1)
        rep = stop1a[0].carrier_spec.absorption
        self.assertIsNotNone(rep)
        # Law 1 eliminates 8-way bank conflict down to 1-way via XOR Swizzle WITHOUT any transpose op!
        self.assertEqual(rep.bank_conflict_way, 1)
        self.assertEqual(stop1a[0].carrier_spec.common_swizzle, (3, 3, 3))
        self.assertFalse(stop1a[0].carrier_spec.uses_ldsm_trans)
        self.assertIn("law1_smem:X_load", stop1a[0].propagation_trace)

    def test_02_law2_non_transpose_filtration_factorization(self) -> None:
        """Law 2: Non-transpose RoPE even-odd + warp scramble factored into Coarse + Warp-SHFL (0B SMEM)."""
        hbm = HybridAddressMap.from_strides({"c": 5, "r": 5}, [1, 32], elem_bits=16)
        m_load = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, {"c": 5, "r": 5}, F2Matrix.identity(10))
        # Non-transpose even-odd reg/lane interleave + warp-vs-lane cross-mix:
        # reg=[0,3,1], lane=[2,4,5,6,8], warp=[7,9] -> V_vec=[0,1,2] c span(F1_dst), warp_cross_rank > 0!
        m_rope = LinearLayout(
            {"reg": 3, "lane": 5, "warp": 2},
            {"c": 5, "r": 5},
            F2Matrix.from_col_bits(10, [[0], [3], [1], [2], [4], [5], [6], [8], [7], [9]]),
        )
        fg = TileFlowGraph("non_transpose_law2_rope")
        fg.add_node(
            FlowNode(
                0,
                "Q_load",
                "load",
                anchor_layout=m_load,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm, elem_bits=16),
            )
        )
        fg.add_node(FlowNode(1, "rope_apply", "elem", anchor_layout=m_rope))
        fg.add_node(FlowNode(2, "qk_wgmma", "wgmma", anchor_layout=m_rope))
        fg.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384, elem_bits=16))
        fg.add_edge(FlowEdge(1, 1, 2, operand_role="lhs", tile_bytes=16384, elem_bits=16))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg)
        cr = bundle.conflict_results[0]
        shfl_cands = [c for c in cr.candidates if c.stop_point == "stop1c_filtration_shfl"]
        self.assertEqual(len(shfl_cands), 1)
        cs = shfl_cands[0].carrier_spec
        self.assertEqual(cs.storage_scope, "local.fragment")
        self.assertGreaterEqual(cs.shfl_rounds, 1)
        self.assertLessEqual(cs.shfl_rounds, DEFAULT_HOPPER_SPEC.max_shfl_rounds_wgmma_ss)
        self.assertIn("law2_filtration:Q_load", shfl_cands[0].propagation_trace)

    def test_03_law3_reduce_kernel_absorption_collapses_to_single_zero_cost_plan(self) -> None:
        """Law 3a: Permutation strictly inside Reduce's contraction_dim collapses to 1 zero-cost plan."""
        # 8-bit tile: reduction axis `k` = bits [0..3], batch axis `m` = bits [4..7].
        out_dims = {"k": 4, "m": 4}
        m_in = LinearLayout({"reg": 3, "lane": 5}, out_dims, F2Matrix.identity(8))
        # Permute ONLY inside `k` bits [0,1,2,3] -> [2,0,3,1], keeping `m` bits [4,5,6,7] untouched!
        m_red = LinearLayout(
            {"reg": 3, "lane": 5},
            out_dims,
            F2Matrix.from_col_bits(8, [[2], [0], [3], [1], [4], [5], [6], [7]]),
        )
        fg = TileFlowGraph("softmax_reduce_kernel_absorb")
        fg.add_node(
            FlowNode(
                0,
                "S_load",
                "load",
                anchor_layout=m_in,
                boundary_attr=TensorBoundaryAttr(
                    "dynamic_act", HybridAddressMap.from_strides(out_dims, [1, 16], 16), 16
                ),
            )
        )
        fg.add_node(FlowNode(1, "row_sum", "reduce", anchor_layout=m_red, contraction_dim="k"))
        fg.add_edge(FlowEdge(0, 0, 1, tile_bytes=8192, elem_bits=16))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC, enable_orbit_intersection=False).run(fg)
        cr = bundle.conflict_results[0]
        # 5D Pareto pruner MUST collapse to the UNIQUE (0,0,0,0,0) solution!
        self.assertEqual(len(cr.pareto_candidates), 1)
        best = cr.pareto_candidates[0]
        self.assertTrue(best.effective_cost_5d().is_zero())
        self.assertEqual(best.total_cost_d1, 0.0)
        self.assertEqual(best.total_cost_d3, 0.0)
        self.assertIn("law3_absorb:row_sum", best.propagation_trace)

    def test_04_law3_binary_elem_sibling_head_on_cancellation(self) -> None:
        """Law 3b: Binary Elem where sibling & downstream agree with m_src cancels head-on (T == I)!"""
        out_dims = {"c": 4, "r": 4}
        m_trans = LinearLayout(
            {"reg": 3, "lane": 5},
            out_dims,
            F2Matrix.from_col_bits(8, [[4], [5], [6], [7], [0], [1], [2], [3]]),
        )
        m_row = LinearLayout({"reg": 3, "lane": 5}, out_dims, F2Matrix.identity(8))

        fg = TileFlowGraph("binary_elem_sibling_cancel")
        fg.add_node(FlowNode(0, "A_in", "load", anchor_layout=m_trans))
        fg.add_node(FlowNode(1, "B_sib", "load", anchor_layout=m_trans))
        # Elem initially anchored at m_row (creating conflict with A_in), but BOTH B_sib AND
        # downstream consumer `out_sink` actually expect m_trans -> head-on cancellation T * T^{-1} = I!
        fg.add_node(FlowNode(2, "mul_ab", "elem", anchor_layout=m_row))
        fg.add_node(FlowNode(3, "out_sink", "wgmma", anchor_layout=m_trans))
        fg.add_edge(FlowEdge(0, 0, 2, operand_role="lhs", tile_bytes=8192))
        fg.add_edge(FlowEdge(1, 1, 2, operand_role="rhs", tile_bytes=8192))
        fg.add_edge(FlowEdge(2, 2, 3, operand_role="lhs", tile_bytes=8192))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC, enable_orbit_intersection=False).run(fg)
        cr0 = [r for r in bundle.conflict_results if r.edge_id == 0][0]
        self.assertEqual(len(cr0.pareto_candidates), 1)
        self.assertTrue(cr0.pareto_candidates[0].effective_cost_5d().is_zero())
        self.assertIn("cancel_identity", cr0.pareto_candidates[0].propagation_trace)

    def test_05_view_matrix_composition_and_custom_registry_extensibility(self) -> None:
        """View op composes P_op^{-1} directly into BFS to cancel T; custom op plugs in cleanly."""
        out_dims = {"c": 4, "r": 4}
        p_swap = F2Matrix.from_col_bits(8, [[4], [5], [6], [7], [0], [1], [2], [3]])
        m_id = LinearLayout({"reg": 3, "lane": 5}, out_dims, F2Matrix.identity(8))
        m_swapped = LinearLayout({"reg": 3, "lane": 5}, out_dims, p_swap)

        # Graph: A_load(m_id) -> transpose_view(view_matrix=p_swap) -> consumer(m_swapped)
        # No dummy anchor on view_t: BFS walks downstream through view_t, composes p_swap^{-1}, and cancels to I!
        fg = TileFlowGraph("view_compose_cancel")
        fg.add_node(FlowNode(0, "A_load", "load", anchor_layout=m_id))
        fg.add_node(FlowNode(1, "view_t", "view", view_matrix=p_swap))
        fg.add_node(FlowNode(2, "cons", "wgmma", anchor_layout=m_swapped))
        fg.add_edge(FlowEdge(0, 0, 1, tile_bytes=8192))
        fg.add_edge(FlowEdge(1, 1, 2, tile_bytes=8192))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC, enable_orbit_intersection=False).run(fg)
        self.assertEqual(len(bundle.conflict_results), 1)
        cr = bundle.conflict_results[0]
        self.assertEqual(len(cr.pareto_candidates), 1)
        self.assertTrue(cr.pareto_candidates[0].effective_cost_5d().is_zero())
        self.assertTrue(any("fuse_view:view_t" in s for s in cr.pareto_candidates[0].propagation_trace))

        # Test declarative custom operator registration (zero edits to propagator BFS!)
        def _custom_absorb(*_args) -> InvarianceAction:
            return InvarianceAction("ABSORB_ZERO", (), "custom_invariant_op absorbed T")

        OpAlgebraRegistry.register(OpAlgebraTrait(op_kind="custom_norm", invariance_fn=_custom_absorb))
        self.assertEqual(OpAlgebraRegistry.get("custom_norm").op_kind, "custom_norm")

        # 5D Pareto zero-collapse sanity check
        c_zero = Cost5D(0.0, 0.0, 0.0, 0, 0)
        c_heavy = Cost5D(24.0, 100.0, 100.0, 1, 2)
        self.assertEqual(pareto_prune_5d(["z", "h"], lambda x: c_zero if x == "z" else c_heavy), ("z",))


if __name__ == "__main__":
    unittest.main()

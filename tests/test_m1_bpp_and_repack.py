"""End-to-end M1 verification: Anchor-First Init, BPP 4-stage engine, and H100 GPU Dual Codegen."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from laypipe.algebra import F2Matrix, HybridAddressMap, LinearLayout
from laypipe.backends import (
    build_tilelang_4bit_repack_kernel,
    build_tilelang_byte_repack_kernel,
    pack_rowmajor_int4_u8,
    repack_4bit_cpu,
    repack_byte_tiled_cpu,
    simulate_marlin_lop3_unpack_tile,
)
from laypipe.bpp import (
    AnchorFirstInitializer,
    BoundedPermPropagator,
    make_marlin_int4_anchors,
)
from laypipe.ir import FlowEdge, FlowNode, TensorBoundaryAttr, TileFlowGraph


class TestM1BppAndDualCodegen(unittest.TestCase):
    def test_1_anchor_first_initializer_widest_128b_and_cutset(self) -> None:
        """Anchor-First initializes 128-bit coalesced load & exposes cut-set without crashing."""
        out_dims = {"k": 6, "m": 6}
        hbm_rm = HybridAddressMap.from_strides(out_dims, [1, 64], elem_bits=16)

        # Compute anchor demands column-major reg layout (conflicting with row-major load).
        m_compute = LinearLayout(
            {"reg": 4, "lane": 5, "warp": 3},
            out_dims,
            F2Matrix.from_col_bits(
                12, [[6], [7], [8], [9], [0], [1], [2], [10], [11], [3], [4], [5]]
            ),
        )

        fg = TileFlowGraph("anchor_init_demo")
        fg.add_node(
            FlowNode(
                op_id=0,
                name="G",
                op_kind="load",
                boundary_attr=TensorBoundaryAttr(
                    mutability="dynamic_act", hbm_map=hbm_rm, elem_bits=16
                ),
            )
        )
        fg.add_node(FlowNode(op_id=1, name="cast_g", op_kind="cast"))
        fg.add_node(FlowNode(op_id=2, name="wgmma", op_kind="wgmma", anchor_layout=m_compute))
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=16))
        fg.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=2, elem_bits=16))

        init = AnchorFirstInitializer.initialize(fg)
        m_load = init.node_forward_layouts[0]
        # Lowest 3 bits k0, k1, k2 (16B = 128-bit BF16) must be placed in reg[0..2]!
        self.assertEqual(m_load.matrix.cols[0], 1 << 0)
        self.assertEqual(m_load.matrix.cols[1], 1 << 1)
        self.assertEqual(m_load.matrix.cols[2], 1 << 2)
        # Exactly one minimal hard conflict cut-edge converged at load->cast boundary (no crash!).
        self.assertEqual(len(init.conflicts), 1)
        self.assertEqual(init.conflicts[0].edge_id, 0)

    def test_2_marlin_4bit_bpp_and_h100_gpu_repack_kernel(self) -> None:
        """Marlin 4-bit: BPP derives A_marlin -> auto TileLang GPU repack_kernel -> LOP3 bit-exact."""
        m_dst, m_ldmatrix, out_dims = make_marlin_int4_anchors()
        # Row-major 16x16 INT4: n is inner contiguous (1..8 nibbles), k is outer (16..128 nibbles).
        hbm_rm = HybridAddressMap.from_strides(out_dims, [16, 1], elem_bits=4)

        fg = TileFlowGraph("marlin_int4_gemm")
        fg.add_node(
            FlowNode(
                op_id=0,
                name="W_int4",
                op_kind="load",
                in_loop=True,
                boundary_attr=TensorBoundaryAttr(
                    mutability="static_weight",
                    hbm_map=hbm_rm,
                    elem_bits=4,
                    reuse_count_r=10000,
                    traffic_fraction=0.95,
                    tile_shape=(16, 16),
                    full_shape=(128, 128),
                ),
            )
        )
        fg.add_node(
            FlowNode(
                op_id=1,
                name="lop3_mma",
                op_kind="lop3_dequant",
                in_loop=True,
                anchor_layout=m_dst,
                ldmatrix_layout=m_ldmatrix,
            )
        )
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=4, in_loop=True))

        bundle = BoundedPermPropagator().run(fg)
        self.assertEqual(len(bundle.conflict_results), 1)
        res = bundle.conflict_results[0]

        # BPP must select Stop 2 (PrepackHBM) at both d=1 and d=3!
        self.assertEqual(res.best_d1.stop_point, "stop2_prepack_hbm")
        self.assertEqual(res.best_d3.stop_point, "stop2_prepack_hbm")
        self.assertIsNotNone(res.best_d3.repack_spec)
        repack_spec = res.best_d3.repack_spec
        assert repack_spec is not None and repack_spec.target_matrix_a is not None
        self.assertEqual(repack_spec.variant, "marlin_4bit")
        self.assertEqual(res.best_d3.carrier_spec.absorption.selected_inst, "ldmatrix")  # type: ignore[union-attr]

        # Stop 1a (S2R without HBM repack) must flag sub-byte break!
        s1a = [c for c in res.candidates if c.stop_point == "stop1a_s2r"][0]
        self.assertTrue(s1a.carrier_spec.absorption.breaks_subbyte)  # type: ignore[union-attr]

        # Dual Codegen: generate & execute GPU repack_kernel on H100!
        rng = np.random.default_rng(2026)
        K, N = 128, 128
        w_int4 = rng.integers(0, 16, size=(K, N), dtype=np.uint8)
        w_u8 = pack_rowmajor_int4_u8(w_int4)

        cpu_repacked = repack_4bit_cpu(w_u8, repack_spec.target_matrix_a, tile_k=16, tile_n=16)

        gpu_repack_fn = build_tilelang_4bit_repack_kernel(
            K, N, repack_spec.target_matrix_a, tile_k=16, tile_n=16
        )
        w_gpu_in = torch.from_numpy(w_u8).cuda()
        w_gpu_out = gpu_repack_fn(w_gpu_in).cpu().numpy()

        # Bit-exact match between auto-generated GPU repack_kernel and CPU reference!
        self.assertTrue(np.array_equal(w_gpu_out, cpu_repacked))

        # Verify every 16x16 tile decodes via genuine Marlin LOP3 bitmasks to exact original INT4!
        for tk in range(K // 16):
            for tn in range(N // 16):
                decoded = simulate_marlin_lop3_unpack_tile(w_gpu_out[tk, tn])
                orig_tile = w_int4[tk * 16 : (tk + 1) * 16, tn * 16 : (tn + 1) * 16]
                self.assertTrue(np.array_equal(decoded, orig_tile))

    def test_3_moe_scale_stride90_bpp_and_h100_gpu_repack_kernel(self) -> None:
        """MoE K-loop scale (N=512, G=90): BPP detects warp+broadcast, packs 8->1 sector on H100."""
        out_dims = {"n": 8, "g": 2}
        m_src = LinearLayout.from_basis_map(
            in_dims={
                "reg": [[1 << 6, 0], [1 << 7, 0]],
                "lane": [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
                "warp": [[8, 0], [16, 0], [32, 0]],
            },
            out_dims=out_dims,
        )
        m_dst = LinearLayout.from_basis_map(
            in_dims={
                "reg": [[8, 0], [0, 1], [0, 2], [1 << 7, 0]],
                "lane": [[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]],
                "warp": [[16, 0], [32, 0], [64, 0]],
            },
            out_dims=out_dims,
        )
        hbm_orig = HybridAddressMap.from_strides(out_dims, [90, 1], elem_bits=8)

        fg = TileFlowGraph("moe_fc1_scale_kloop")
        fg.add_node(
            FlowNode(
                op_id=0,
                name="WMxScale",
                op_kind="load",
                in_loop=True,
                anchor_layout=m_src,
                boundary_attr=TensorBoundaryAttr(
                    mutability="static_weight",
                    hbm_map=hbm_orig,
                    elem_bits=8,
                    reuse_count_r=10000,
                    traffic_fraction=0.05,  # ~2% of total GEMM traffic
                    tile_shape=(256, 4),
                    full_shape=(512, 90),
                ),
            )
        )
        fg.add_node(
            FlowNode(op_id=1, name="dequant_mul", op_kind="wgmma", in_loop=True, anchor_layout=m_dst)
        )
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=8, in_loop=True))

        bundle = BoundedPermPropagator().run(fg)
        res = bundle.conflict_results[0]
        # Stage 2 checks: cross-warp + broadcast increase (0 < 2).
        self.assertEqual(res.diagnosis.conflict_level, "warp")
        self.assertEqual(res.diagnosis.src_nullity, 0)
        self.assertEqual(res.diagnosis.dst_nullity, 2)
        self.assertTrue(res.diagnosis.requires_load_rewrite)

        # Stage 3 checks: direct (8 sectors) beats Stop 0; packed (1 sector) beats direct!
        stop0 = [c for c in res.candidates if c.stop_point == "stop0_cvt"][0]
        direct = [c for c in res.candidates if c.stop_point == "stop1b_g2r"][0]
        packed_cands = [
            c for c in res.candidates if c.stop_point == "stop2_prepack_hbm" and c.repack_spec
        ]
        packed = [c for c in packed_cands if c.repack_spec.variant == "packed"][0]  # type: ignore[union-attr]
        vector = [c for c in packed_cands if c.repack_spec.variant == "vector"][0]  # type: ignore[union-attr]

        self.assertEqual(direct.carrier_spec.absorption.gmem_sectors_32b, 8)  # type: ignore[union-attr]
        self.assertEqual(packed.carrier_spec.absorption.gmem_sectors_32b, 1)  # type: ignore[union-attr]
        self.assertEqual(vector.carrier_spec.absorption.best_reordered_vec_bytes, 4)  # type: ignore[union-attr]
        self.assertLess(direct.total_cost_d1, stop0.total_cost_d1)
        self.assertLess(packed.total_cost_d1, direct.total_cost_d1)
        self.assertEqual(res.best_d1.repack_spec.variant, "packed")  # type: ignore[union-attr]

        # Dual Codegen: generate & run GPU byte repack_kernel on H100 for non-pow2 G=90!
        a_packed = packed.repack_spec.target_matrix_a  # type: ignore[union-attr]
        assert a_packed is not None
        rng = np.random.default_rng(7)
        s_in = rng.integers(0, 256, size=(512, 90), dtype=np.uint8)
        cpu_out = repack_byte_tiled_cpu(s_in, a_packed, tile_d0=256, tile_d1=4)

        gpu_fn = build_tilelang_byte_repack_kernel(512, 90, a_packed, tile_d0=256, tile_d1=4)
        gpu_out = gpu_fn(torch.from_numpy(s_in).cuda()).cpu().numpy()
        self.assertTrue(np.array_equal(gpu_out, cpu_out))

    def test_4_moe_swiglu_store_coalescing_closure_rollback(self) -> None:
        """Stage 3.5 Store Coalescing Closure catches 16B->2B write narrowing & rolls back to Stop 0."""
        out_dims = {"n": 6, "m": 6}
        # Out-of-loop GEMM -> SwiGLU -> Store(row-major output_abi, n inner contiguous).
        hbm_w = HybridAddressMap.from_strides(out_dims, [1, 64], elem_bits=16)
        hbm_out = HybridAddressMap.from_strides(out_dims, [1, 64], elem_bits=16)

        m_gemm_out = LinearLayout(
            {"reg": 4, "lane": 5, "warp": 3},
            out_dims,
            F2Matrix.from_col_bits(12, [[0], [1], [2], [6], [3], [4], [5], [7], [8], [9], [10], [11]]),
        )
        m_swiglu = LinearLayout(
            {"reg": 4, "lane": 5, "warp": 3},
            out_dims,
            F2Matrix.from_col_bits(12, [[6], [7], [8], [9], [3], [4], [5], [0], [1], [2], [10], [11]]),
        )
        # Original Store writes 16B wide along n0..n2; permuted Store narrows to 2B (m0..m2 in reg)!
        m_store_orig = m_gemm_out
        m_store_narrow = m_swiglu

        fg = TileFlowGraph("moe_gemm_swiglu_epilogue")
        fg.add_node(
            FlowNode(
                op_id=0,
                name="W_fc1",
                op_kind="load",
                in_loop=False,
                boundary_attr=TensorBoundaryAttr(
                    mutability="static_weight", hbm_map=hbm_w, elem_bits=16
                ),
            )
        )
        fg.add_node(
            FlowNode(op_id=1, name="gemm_fc1", op_kind="wgmma", in_loop=False, anchor_layout=m_gemm_out)
        )
        fg.add_node(
            FlowNode(op_id=2, name="swiglu", op_kind="reduce", in_loop=False, anchor_layout=m_swiglu)
        )
        fg.add_node(
            FlowNode(
                op_id=3,
                name="store_Y",
                op_kind="store",
                in_loop=False,
                anchor_layout=m_store_orig,
                permuted_store_layout=m_store_narrow,
                boundary_attr=TensorBoundaryAttr(
                    mutability="output_abi", hbm_map=hbm_out, elem_bits=16
                ),
            )
        )
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=16, in_loop=False))
        fg.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=2, elem_bits=16, in_loop=False))
        fg.add_edge(FlowEdge(edge_id=2, src_op=2, dst_op=3, elem_bits=16, in_loop=False))

        bundle = BoundedPermPropagator().run(fg)
        res = [r for r in bundle.conflict_results if r.edge_id == 1][0]
        # Store closure catches 16B -> 2B narrowing penalty and rolls back to Stop 0!
        self.assertEqual(res.best_d1.stop_point, "stop0_cvt")
        self.assertEqual(res.best_d3.stop_point, "stop0_cvt")
        repack_cand = [c for c in res.candidates if c.stop_point == "stop2_prepack_hbm"][0]
        self.assertEqual(repack_cand.store_vec_bytes, 2)
        self.assertGreater(repack_cand.store_closure_penalty_cyc, res.diagnosis.orig_comm_cost_cyc)

    def test_5_dynamic_act_gate_paired_pv_mla_fanout_and_embedding_rollback(self) -> None:
        """Tests dynamic_act hard-stop, FP8 P/V paired perm, MLA FanOut decouple, Embedding rollback."""
        # 5a. FP8 Attention P/V: fused dual-GEMM contraction-axis paired perm (P_K, P_K).
        out_dims = {"k": 6, "m": 6}
        m_dot1_out = LinearLayout(
            {"reg": 4, "lane": 5, "warp": 3},
            out_dims,
            F2Matrix.from_col_bits(12, [[0], [1], [2], [6], [3], [4], [5], [7], [8], [9], [10], [11]]),
        )
        m_dot2_in = LinearLayout(
            {"reg": 4, "lane": 5, "warp": 3},
            out_dims,
            F2Matrix.from_col_bits(12, [[0], [1], [3], [6], [2], [4], [5], [7], [8], [9], [10], [11]]),
        )
        fg_pv = TileFlowGraph("fp8_attn_pv")
        fg_pv.add_node(FlowNode(op_id=0, name="dot1_qk", op_kind="wgmma", anchor_layout=m_dot1_out))
        fg_pv.add_node(
            FlowNode(
                op_id=1,
                name="dot2_pv",
                op_kind="wgmma",
                anchor_layout=m_dot2_in,
                contraction_dim="k",
            )
        )
        fg_pv.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=8, in_loop=True))
        res_pv = BoundedPermPropagator().run(fg_pv).conflict_results[0]
        self.assertEqual(res_pv.best_d1.stop_point, "paired_onchip")
        self.assertEqual(res_pv.best_d3.stop_point, "paired_onchip")
        self.assertIsNone(res_pv.best_d3.repack_spec)

        # 5b. Exp 2B FP8 MLA: orthogonal dual-consumer FanOut triggers DecoupledFanOut.
        hbm_c = HybridAddressMap.from_strides({"d": 6, "bt": 6}, [1, 64], elem_bits=8)
        m_c_row = LinearLayout({"reg": 4, "lane": 5, "warp": 3}, {"d": 6, "bt": 6}, F2Matrix.identity(12))
        m_c_col = LinearLayout(
            {"reg": 4, "lane": 5, "warp": 3},
            {"d": 6, "bt": 6},
            F2Matrix.from_col_bits(12, [[6], [7], [8], [9], [10], [11], [0], [1], [2], [3], [4], [5]]),
        )
        fg_mla = TileFlowGraph("fp8_mla_fanout")
        fg_mla.add_node(
            FlowNode(
                op_id=0,
                name="C_kv",
                op_kind="load",
                boundary_attr=TensorBoundaryAttr(mutability="dynamic_act", hbm_map=hbm_c, elem_bits=8),
            )
        )
        fg_mla.add_node(FlowNode(op_id=1, name="dot1_qc", op_kind="wgmma", anchor_layout=m_c_row))
        fg_mla.add_node(FlowNode(op_id=2, name="dot2_pc", op_kind="wgmma", anchor_layout=m_c_col))
        fg_mla.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=8))
        fg_mla.add_edge(FlowEdge(edge_id=1, src_op=0, dst_op=2, elem_bits=8))
        bundle_mla = BoundedPermPropagator().run(fg_mla)
        self.assertEqual(len(bundle_mla.fanout_results), 1)
        self.assertEqual(bundle_mla.fanout_results[0].decoupled_carrier.carrier_kind, "DecoupledFanOut")
        self.assertTrue(bundle_mla.fanout_results[0].restores_async_g2s)
        # Dynamic activation MUST NOT emit free Stop 2 PrepackHBM!
        for cr in bundle_mla.conflict_results:
            self.assertFalse(any(c.stop_point == "stop2_prepack_hbm" for c in cr.candidates))

        # 5c. Embedding Bag (dynamic_act, non-pow2 table stride, direct explodes sectors -> rollback Stop 0).
        hbm_emb = HybridAddressMap.from_strides({"n": 8, "g": 2}, [90, 1], elem_bits=8)
        m_emb_src = LinearLayout.from_basis_map(
            in_dims={
                "reg": [[64, 0], [128, 0]],
                "lane": [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
                "warp": [[8, 0], [16, 0], [32, 0]],
            },
            out_dims={"n": 8, "g": 2},
        )
        # Consumer scatters all 32 lanes across 32 distinct rows (32 sectors vs 8 sectors in src!)
        m_emb_dst = LinearLayout.from_basis_map(
            in_dims={
                "reg": [[1, 0], [2, 0]],
                "lane": [[4, 0], [8, 0], [16, 0], [32, 0], [64, 0]],
                "warp": [[128, 0], [0, 1], [0, 2]],
            },
            out_dims={"n": 8, "g": 2},
        )
        fg_emb = TileFlowGraph("embedding_bag")
        fg_emb.add_node(
            FlowNode(
                op_id=0,
                name="emb_table",
                op_kind="load",
                anchor_layout=m_emb_src,
                boundary_attr=TensorBoundaryAttr(
                    mutability="dynamic_act", hbm_map=hbm_emb, elem_bits=8, traffic_fraction=1.0
                ),
            )
        )
        fg_emb.add_node(FlowNode(op_id=1, name="gather_sum", op_kind="reduce", anchor_layout=m_emb_dst))
        fg_emb.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=8, in_loop=True))
        res_emb = BoundedPermPropagator().run(fg_emb).conflict_results[0]
        self.assertFalse(any(c.stop_point == "stop2_prepack_hbm" for c in res_emb.candidates))
        self.assertEqual(res_emb.best_d1.stop_point, "stop0_cvt")

    def test_6_exp1a_exp4_bf16_gated_gemm_d1_to_d3_stop_point_shift(self) -> None:
        """Exp 1A/4 BF16 Gated GEMM: d=3 selects Stop 1a (RingSMEM_Bridge, LDSM.T) at 0.0 marginal cost."""
        out_dims = {"k": 6, "m": 6}
        hbm_g = HybridAddressMap.from_strides(out_dims, [1, 64], elem_bits=16)
        # Transposed S2R layout hitting LDSM.T under Sw<3, 3, 3>
        m_trans_dst = LinearLayout(
            {"reg": 3, "lane": 5, "warp": 4},
            out_dims,
            F2Matrix.from_col_bits(12, [[6], [3], [4], [7], [8], [0], [1], [2], [9], [10], [11], [5]]),
        )
        fg = TileFlowGraph("bf16_gated_gemm")
        fg.add_node(
            FlowNode(
                op_id=0,
                name="G",
                op_kind="load",
                in_loop=True,
                boundary_attr=TensorBoundaryAttr(
                    mutability="dynamic_act", hbm_map=hbm_g, elem_bits=16, traffic_fraction=1.0
                ),
            )
        )
        fg.add_node(
            FlowNode(
                op_id=1,
                name="gate_dot",
                op_kind="wgmma",
                in_loop=True,
                anchor_layout=m_trans_dst,
                allow_ldsm_trans=True,
            )
        )
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, elem_bits=16, in_loop=True))

        res = BoundedPermPropagator().run(fg).conflict_results[0]
        s1a = [c for c in res.candidates if c.stop_point == "stop1a_s2r"][0]
        s1b = [c for c in res.candidates if c.stop_point == "stop1b_g2r"][0]

        self.assertEqual(s1a.carrier_spec.absorption.selected_inst, "LDSM.T")  # type: ignore[union-attr]
        self.assertEqual(s1a.carrier_spec.common_swizzle, (3, 3, 3))
        # At d=3, RingSMEM_Bridge marginal cost drops to 0.0 and dominates StopAtLoad!
        self.assertEqual(s1a.total_cost_d3, 0.0)
        self.assertGreater(s1a.total_cost_d1, 0.0)
        self.assertLess(s1a.total_cost_d3, s1b.total_cost_d3)
        self.assertEqual(res.best_d3.stop_point, "stop1a_s2r")
        # Both RingSMEM and RegDirect (zero-SMEM) survive Pareto retention for joint tuning!
        pareto_stops = {c.stop_point for c in res.pareto_candidates}
        self.assertIn("stop1a_s2r", pareto_stops)
        self.assertIn("stop1b_g2r", pareto_stops)


if __name__ == "__main__":
    unittest.main(verbosity=2)

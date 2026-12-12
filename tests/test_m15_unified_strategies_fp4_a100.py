"""M15: Unified Strategy 1 (3-Direction Propagation + Duality), Strategy 2 (3-Law Absorption),
A100 mma.sync (Reg x Reg -> Reg) ISA Accuracy, and Marlin FP4 (E2M1) RS-Duality Verification.
"""

from __future__ import annotations

import unittest

import torch

from laypipe.algebra import F2Matrix, HybridAddressMap, LinearLayout
from laypipe.backends import TileLangBackendA, build_fp4_marlin_linear_prim_func
from laypipe.bpp import BoundedPermPropagator
from laypipe.ir import (
    CarrierSpec,
    FlowEdge,
    FlowNode,
    JointPlan,
    NodeState,
    TensorBoundaryAttr,
    TileFlowGraph,
)
from laypipe.schedule import DEFAULT_AMPERE_SPEC, DEFAULT_HOPPER_SPEC, get_hardware_spec

FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _fp4_reference(A: torch.Tensor, Wp: torch.Tensor, Sc: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    N, k_packed = Wp.shape
    K = k_packed * 2
    lut = torch.tensor(FP4_E2M1_LUT, device=Wp.device, dtype=torch.float32)
    lo = (Wp & 0xF).to(torch.long)
    hi = ((Wp >> 4) & 0xF).to(torch.long)
    w_q = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(N, K)
    w_f32 = w_q * Sc.float().repeat_interleave(group_size, dim=1)
    return (A.float() @ w_f32.T).to(torch.float16)


class TestM15UnifiedStrategiesFp4A100(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Exact A100 mma.sync ISA (Reg x Reg -> Reg) vs Hopper WGMMA ISA
    # ------------------------------------------------------------------
    def test_01_a100_mma_sync_isa_vs_hopper_wgmma_isa(self) -> None:
        a100 = get_hardware_spec("sm_80")
        h100 = get_hardware_spec("sm_90a")

        # Ampere A100 PTX ISA: mma.sync.aligned takes A, B, C/D strictly in Reg (100% RR)
        self.assertEqual(a100.mma_isa_kind, "mma_sync")
        self.assertEqual(a100.mma_isa_a_tiers, ("reg",))
        self.assertEqual(a100.mma_isa_b_tiers, ("reg",))
        self.assertEqual(a100.mma_isa_c_tier, "reg")
        self.assertTrue(a100.dsl_gemm_allows_reg_rhs)
        self.assertTrue(a100.supports_mma_sr)

        # Hopper H100 PTX ISA: wgmma.mma_async takes A in {Reg, SMEM}, B strictly in SMEM, C/D in Reg
        self.assertEqual(h100.mma_isa_kind, "wgmma")
        self.assertEqual(h100.mma_isa_a_tiers, ("reg", "smem"))
        self.assertEqual(h100.mma_isa_b_tiers, ("smem",))
        self.assertEqual(h100.mma_isa_c_tier, "reg")
        self.assertFalse(h100.dsl_gemm_allows_reg_rhs)
        self.assertFalse(h100.supports_mma_sr)

        # Default domain assignment must reflect exact ISA: B is smem_fixed ONLY on Hopper!
        fg_h = TileFlowGraph("domain_check_h100")
        fg_h.add_node(FlowNode(0, "A_elem", "elem"))
        fg_h.add_node(FlowNode(1, "B_dequant", "fp4_dequant"))
        fg_h.add_node(FlowNode(2, "gemm", "wgmma"))
        fg_h.add_edge(FlowEdge(0, 0, 2, operand_role="lhs"))
        fg_h.add_edge(FlowEdge(1, 1, 2, operand_role="rhs"))
        dom_h = fg_h.initialize_default_domains(hw=h100)
        self.assertEqual(dom_h[0], "dual_mode")
        self.assertEqual(dom_h[1], "smem_fixed")

        fg_a = TileFlowGraph("domain_check_a100")
        fg_a.add_node(FlowNode(0, "A_elem", "elem"))
        fg_a.add_node(FlowNode(1, "B_dequant", "fp4_dequant"))
        fg_a.add_node(FlowNode(2, "gemm", "wgmma"))
        fg_a.add_edge(FlowEdge(0, 0, 2, operand_role="lhs"))
        fg_a.add_edge(FlowEdge(1, 1, 2, operand_role="rhs"))
        dom_a = fg_a.initialize_default_domains(hw=a100)
        # On A100, mma.sync is Reg x Reg -> Reg, so NEITHER A nor B is pinned to smem_fixed!
        self.assertEqual(dom_a[0], "reg")
        self.assertEqual(dom_a[1], "reg")

        # Even when TileLang TIR tags T.gemm nodes as op_kind='wgmma', A100 MIO cost model must
        # account for ldmatrix LDS traffic + 1.45x SHFL MIO contention (not Hopper 0-LDS WGMMA-SS).
        from laypipe.schedule import UnifiedVerifier
        from laypipe.tuner import AMPERE_SIX_HARDWARE_REGIMES, SIX_HARDWARE_REGIMES, compute_mio_and_short_sb_cost

        fg_mio = TileFlowGraph("mio_wgmma_vs_a100")
        fg_mio.add_node(FlowNode(0, "ld_a", "load"))
        fg_mio.add_node(FlowNode(1, "gemm", "wgmma"))
        fg_mio.add_edge(FlowEdge(0, 0, 1, operand_role="lhs", tile_bytes=8192, in_loop=True))
        plan_mio = JointPlan(
            "mio_check",
            {0: NodeState(0, "load"), 1: NodeState(1, "wgmma")},
            {0: CarrierSpec(0, "RingSMEM", "stop1a_s2r", 2, "shared.dyn", "cp_async_ring", shfl_rounds=1)},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=2,
        )
        rep_h = UnifiedVerifier(h100).verify(fg_mio, plan_mio)
        rep_a = UnifiedVerifier(a100).verify(fg_mio, plan_mio)
        mio_h, _ = compute_mio_and_short_sb_cost(fg_mio, plan_mio, rep_h, SIX_HARDWARE_REGIMES[0], hw=h100)
        mio_a, _ = compute_mio_and_short_sb_cost(fg_mio, plan_mio, rep_a, AMPERE_SIX_HARDWARE_REGIMES[0], hw=a100)
        self.assertGreater(mio_a, mio_h)

    # ------------------------------------------------------------------
    # 2. Strategy 1: All 3 Propagation Directions in One Composite Graph
    # ------------------------------------------------------------------
    def test_02_strategy1_all_three_propagation_directions(self) -> None:
        # Part A: Binary Elem(X, G) + Downstream Store + Upstream G_load
        # Conflict on edge(G_load -> mul_xg):
        #   Dir 1 (Upstream):     G_load (Law 1 SMEM/G2R + Law 2 SHFL)
        #   Dir 3 (Sibling Turn): mul_xg -> X_load (elem_sibling_turn_up -> Law 1/HBM on X_load!)
        out_dims = {"c": 5, "r": 5}
        hbm_g = HybridAddressMap.from_strides(out_dims, [1, 32], elem_bits=16)
        hbm_x = HybridAddressMap.from_strides(out_dims, [1, 32], elem_bits=16)
        m_row = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, out_dims, F2Matrix.identity(10))
        # Transpose-like perm that keeps V_vec inside F1 so Law 1 + Law 2 + sibling turnaround all fire
        m_perm = LinearLayout(
            {"reg": 3, "lane": 5, "warp": 2},
            out_dims,
            F2Matrix.from_col_bits(10, [[0], [3], [1], [2], [4], [5], [6], [8], [7], [9]]),
        )
        fg = TileFlowGraph("strategy1_3dir_elem_composite")
        fg.add_node(
            FlowNode(
                0,
                "G_load",
                "load",
                anchor_layout=m_row,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm_g, elem_bits=16),
            )
        )
        fg.add_node(
            FlowNode(
                1,
                "X_load",
                "load",
                anchor_layout=m_perm,
                boundary_attr=TensorBoundaryAttr("static_weight", hbm_map=hbm_x, elem_bits=16, reuse_count_r=64),
            )
        )
        fg.add_node(FlowNode(2, "mul_xg", "elem", anchor_layout=m_perm))
        fg.add_node(FlowNode(3, "act_silu", "elem"))
        fg.add_node(
            FlowNode(
                4,
                "Y_store",
                "store",
                anchor_layout=m_row,
                permuted_store_layout=m_perm,
                boundary_attr=TensorBoundaryAttr("output_abi", hbm_map=hbm_g, elem_bits=16),
            )
        )
        fg.add_edge(FlowEdge(0, 0, 2, operand_role="rhs", tile_bytes=8192))
        fg.add_edge(FlowEdge(1, 1, 2, operand_role="lhs", tile_bytes=8192))
        fg.add_edge(FlowEdge(2, 2, 3, operand_role="data", tile_bytes=8192))
        fg.add_edge(FlowEdge(3, 3, 4, operand_role="out", tile_bytes=8192))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg)
        cr = [r for r in bundle.conflict_results if r.edge_id == 0][0]
        all_traces = [c.propagation_trace for c in cr.candidates]

        # Dir 1 (Upstream to G_load):
        self.assertTrue(any("law1_smem:G_load" in tr or "law1_g2r:G_load" in tr for tr in all_traces))
        # Dir 3 (Cross-branch sibling turnaround through binary Elem onto X_load!):
        self.assertTrue(
            any(
                any("elem_sibling_turn_up:mul_xg->X_load" in step for step in tr)
                and any("X_load" in step and step.startswith("law1_") for step in tr)
                for tr in all_traces
            ),
            f"Expected binary-Elem sibling turnaround to X_load in traces: {all_traces}",
        )

        # Part B: MMA contraction-axis P_K sibling turnaround across distinct (M,K) and (K,N) shapes!
        # A has dims (k=4, m=4) [8 bits]; B has dims (n=5, k=4) [9 bits, different total bits!]
        # P_K swaps k-bits [0,1,2,3] -> [2,3,0,1] on A; must lift cleanly onto B's k-bits [5,6,7,8]!
        m_a_src = LinearLayout({"reg": 3, "lane": 5}, {"k": 4, "m": 4}, F2Matrix.identity(8))
        m_a_dst = LinearLayout(
            {"reg": 3, "lane": 5},
            {"k": 4, "m": 4},
            F2Matrix.from_col_bits(8, [[2], [3], [0], [1], [4], [5], [6], [7]]),
        )
        hbm_b = HybridAddressMap.from_strides({"n": 5, "k": 4}, [1, 32], elem_bits=16)
        m_b_load = LinearLayout({"reg": 4, "lane": 5}, {"n": 5, "k": 4}, F2Matrix.identity(9))

        fg_mma = TileFlowGraph("strategy1_mma_pk_sibling_turn")
        fg_mma.add_node(FlowNode(0, "qk_mma", "wgmma", anchor_layout=m_a_src))
        fg_mma.add_node(
            FlowNode(
                1,
                "V_load",
                "load",
                anchor_layout=m_b_load,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm_b, elem_bits=16),
            )
        )
        fg_mma.add_node(FlowNode(2, "pv_mma", "wgmma", anchor_layout=m_a_dst, contraction_dim="k"))
        fg_mma.add_edge(FlowEdge(0, 0, 2, operand_role="lhs", tile_bytes=8192))
        fg_mma.add_edge(FlowEdge(1, 1, 2, operand_role="rhs", tile_bytes=16384))

        b_mma = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg_mma)
        cr_mma = [r for r in b_mma.conflict_results if r.edge_id == 0][0]
        mma_traces = [c.propagation_trace for c in cr_mma.candidates]
        self.assertTrue(
            any(
                any("mma_k_sibling_turn:pv_mma->V_load" in step for step in tr)
                and any("V_load" in step and step.startswith("law1_") for step in tr)
                for tr in mma_traces
            ),
            f"Expected MMA P_K sibling turnaround onto V_load in traces: {mma_traces}",
        )

        # Part C: Explicit Direction 2 (Downstream through unary Elem -> Store PreStore SHFL & WGMMA Duality)
        m_prestore_bad = LinearLayout(
            {"reg": 3, "lane": 5, "warp": 2},
            out_dims,
            F2Matrix.from_col_bits(10, [[3], [4], [2], [0], [1], [5], [6], [7], [8], [9]]),
        )
        fg_down = TileFlowGraph("strategy1_dir2_downstream")
        fg_down.add_node(
            FlowNode(
                0,
                "A_load",
                "load",
                anchor_layout=m_row,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm_g, elem_bits=16),
            )
        )
        fg_down.add_node(FlowNode(1, "unary_scale", "elem", anchor_layout=m_perm))
        fg_down.add_node(
            FlowNode(
                2,
                "Out_store",
                "store",
                anchor_layout=m_row,
                permuted_store_layout=m_prestore_bad,
                boundary_attr=TensorBoundaryAttr("output_abi", hbm_map=hbm_g, elem_bits=16),
            )
        )
        fg_down.add_edge(FlowEdge(0, 0, 1, tile_bytes=8192))
        fg_down.add_edge(FlowEdge(1, 1, 2, tile_bytes=8192))

        b_down = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg_down)
        cr_down = [r for r in b_down.conflict_results if r.edge_id == 0][0]
        down_traces = [c.propagation_trace for c in cr_down.candidates]
        # Dir 1 (Upstream to A_load) AND Dir 2 (Downstream through unary_scale -> Out_store) both found!
        self.assertTrue(any("law1_smem:A_load" in tr for tr in down_traces))
        self.assertTrue(
            any(
                any("elem_down:unary_scale" in step for step in tr)
                and any("law2_prestore:Out_store" in step for step in tr)
                for tr in down_traces
            ),
            f"Expected Direction 2 downstream trace through unary_scale -> Out_store, got: {down_traces}",
        )

    # ------------------------------------------------------------------
    # 3. Strategy 2: All Absorption Stop-Point Classes + Fallback
    # ------------------------------------------------------------------
    def test_03_strategy2_all_stop_classes_composite(self) -> None:
        # Graph with 3 conflicts covering EVERY stop-point class:
        #   Conflict A (Load -> Elem -> Store): Class A (stop1a_s2r, stop1b_g2r, stop2_prepack_hbm),
        #                                       Class B (stop1c_filtration_shfl, stop1c_prestore_shfl),
        #                                       Fallback (stop0_cvt)
        #   Conflict B (Elem -> Reduce):        Class C (paired_onchip, 0-cost Reduce kernel absorption)
        #   Conflict C (Dequant -> WGMMA rhs):  Class A/Duality (stop1d_carrier_duality on Hopper)
        out_dims = {"c": 5, "r": 5}
        hbm = HybridAddressMap.from_strides(out_dims, [1, 32], elem_bits=16)
        m_id = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, out_dims, F2Matrix.identity(10))
        m_mix = LinearLayout(
            {"reg": 3, "lane": 5, "warp": 2},
            out_dims,
            F2Matrix.from_col_bits(10, [[0], [3], [1], [2], [4], [5], [6], [8], [7], [9]]),
        )
        m_prestore_bad = LinearLayout(
            {"reg": 3, "lane": 5, "warp": 2},
            out_dims,
            F2Matrix.from_col_bits(10, [[3], [4], [2], [0], [1], [5], [6], [7], [8], [9]]),
        )

        fg = TileFlowGraph("strategy2_all_stops_composite")
        # Branch 1: Load(static) -> Elem -> Store(abi)
        fg.add_node(
            FlowNode(
                0,
                "W_load",
                "load",
                anchor_layout=m_id,
                boundary_attr=TensorBoundaryAttr("static_weight", hbm_map=hbm, elem_bits=16, reuse_count_r=64),
            )
        )
        fg.add_node(FlowNode(1, "post_elem", "elem", anchor_layout=m_mix))
        fg.add_node(
            FlowNode(
                2,
                "Y_store",
                "store",
                anchor_layout=m_id,
                permuted_store_layout=m_prestore_bad,
                boundary_attr=TensorBoundaryAttr("output_abi", hbm_map=hbm, elem_bits=16),
            )
        )
        fg.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384))
        fg.add_edge(FlowEdge(1, 1, 2, tile_bytes=16384))

        # Branch 2: Reduce zero-cost semantic absorption (Class C)
        red_dims = {"k": 4, "m": 4}
        m_r0 = LinearLayout({"reg": 3, "lane": 5}, red_dims, F2Matrix.identity(8))
        m_r1 = LinearLayout(
            {"reg": 3, "lane": 5},
            red_dims,
            F2Matrix.from_col_bits(8, [[2], [0], [3], [1], [4], [5], [6], [7]]),
        )
        fg.add_node(FlowNode(3, "R_in", "load", anchor_layout=m_r0))
        fg.add_node(FlowNode(4, "R_sum", "reduce", anchor_layout=m_r1, contraction_dim="k"))
        fg.add_edge(FlowEdge(2, 3, 4, tile_bytes=8192))

        # Branch 3: FP4 Dequant -> WGMMA RHS (triggers stop1d_carrier_duality on Hopper)
        fg.add_node(FlowNode(5, "W_fp4_deq", "fp4_dequant", anchor_layout=m_id))
        fg.add_node(FlowNode(6, "gemm_rhs", "wgmma", anchor_layout=m_mix))
        fg.add_edge(FlowEdge(3, 5, 6, operand_role="rhs", tile_bytes=16384))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg)
        stops_seen = {
            c.stop_point
            for cr in bundle.conflict_results
            for c in cr.candidates
        }
        expected_stops = {
            "stop0_cvt",
            "stop1a_s2r",
            "stop1b_g2r",
            "stop1c_filtration_shfl",
            "stop1c_prestore_shfl",
            "stop1d_carrier_duality",
            "stop2_prepack_hbm",
            "paired_onchip",
        }
        missing = expected_stops - stops_seen
        self.assertEqual(missing, set(), f"Missing expected stop classes: {missing} (seen: {stops_seen})")

        # Verify Branch 2 (Reduce) auto-collapsed 5D Pareto set to 1 zero-cost plan!
        cr_red = [r for r in bundle.conflict_results if r.edge_id == 2][0]
        self.assertEqual(len(cr_red.pareto_candidates), 1)
        self.assertTrue(cr_red.pareto_candidates[0].effective_cost_5d().is_zero())

    # ------------------------------------------------------------------
    # 4. Marlin FP4 (E2M1): Propagator + Live H100 WGMMA-RS Duality Check
    # ------------------------------------------------------------------
    def test_04_marlin_fp4_duality_propagator_and_h100_live_kernel(self) -> None:
        # 4a. Graph-level check: Hopper emits stop1d_carrier_duality + stop2_prepack_hbm; A100 does not emit duality!
        out_dims = {"k": 5, "n": 5}
        hbm_w = HybridAddressMap.from_strides(out_dims, [1, 32], elem_bits=4)
        m_load = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, out_dims, F2Matrix.identity(10))
        m_gemm = LinearLayout(
            {"reg": 3, "lane": 5, "warp": 2},
            out_dims,
            F2Matrix.from_col_bits(10, [[5], [6], [7], [8], [9], [0], [1], [2], [3], [4]]),
        )
        fg = TileFlowGraph("marlin_fp4_rhs_duality")
        fg.add_node(
            FlowNode(
                0,
                "Wp_load",
                "load",
                anchor_layout=m_load,
                boundary_attr=TensorBoundaryAttr("static_weight", hbm_map=hbm_w, elem_bits=4, reuse_count_r=64),
            )
        )
        fg.add_node(FlowNode(1, "fp4_decode", "fp4_dequant", anchor_layout=m_load))
        fg.add_node(FlowNode(2, "wgmma_core", "wgmma", anchor_layout=m_gemm))
        fg.add_edge(FlowEdge(0, 0, 1, operand_role="data", elem_bits=4, tile_bytes=4096))
        fg.add_edge(FlowEdge(1, 1, 2, operand_role="rhs", elem_bits=16, tile_bytes=16384))

        b_h100 = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg)
        cr_h = [r for r in b_h100.conflict_results if r.edge_id == 1][0]
        h_stops = {c.stop_point for c in cr_h.candidates}
        self.assertIn("stop1d_carrier_duality", h_stops)
        self.assertIn("stop2_prepack_hbm", h_stops)

        b_a100 = BoundedPermPropagator(hw=DEFAULT_AMPERE_SPEC).run(fg)
        cr_a = [r for r in b_a100.conflict_results if r.edge_id == 1][0]
        a_stops = {c.stop_point for c in cr_a.candidates}
        # On A100, mma.sync is Reg x Reg -> Reg natively, so Duality swap is NOT required!
        self.assertNotIn("stop1d_carrier_duality", a_stops)

        # 4b. Live Hopper H100 GPU execution: compile FP4 Marlin Linear -> WGMMA-RS via GemmDuality!
        if not torch.cuda.is_available():
            return
        major, _ = torch.cuda.get_device_capability()
        if major < 9:
            return

        M, N, K = 64, 128, 128
        raw = build_fp4_marlin_linear_prim_func(
            M=M, N=N, K=K, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128
        )
        backend = TileLangBackendA(target="cuda")
        plan = JointPlan(
            graph_name="fp4_marlin_test",
            node_states={0: NodeState(0, "wgmma")},
            carriers={0: CarrierSpec(0, "RegDirect", "stop1d_carrier_duality", 1, "local.fragment", "none")},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=2,
        )
        art_ss = backend.compile_prim_func(
            raw, plan=plan, variant="FP4_Native_SS", pipeline_num_stages=2, enable_gemm_duality=False
        )
        art_rs = backend.compile_prim_func(
            raw,
            plan=plan,
            variant="FP4_RS_Duality",
            buffer_scope_overrides={"Wf_s": "local.fragment"},
            pipeline_num_stages=2,
            enable_gemm_duality=True,
        )
        self.assertTrue(bool(art_rs.tir_after.get("gemm_duality_applied", False)))
        src_low = art_rs.cuda_source.lower()
        self.assertTrue("wgmma_rs" in src_low or "gemm_rs" in src_low)
        self.assertLess(art_rs.dyn_smem_bytes, art_ss.dyn_smem_bytes)

        # Exhaustive 16-nibble FP4 E2M1 bit-exact numerical check
        torch.manual_seed(0)
        A = torch.ones((M, K), device="cuda", dtype=torch.float16)
        nib_lo = (torch.arange(N * (K // 2), device="cuda") % 16).reshape(N, K // 2).to(torch.uint8)
        nib_hi = ((torch.arange(N * (K // 2), device="cuda") + 7) % 16).reshape(N, K // 2).to(torch.uint8)
        Wp = (nib_lo | (nib_hi << 4)).contiguous()
        Sc = torch.ones((N, K // 32), device="cuda", dtype=torch.float16) * 0.5
        C_ref = _fp4_reference(A, Wp, Sc)

        C_ss = torch.empty((M, N), device="cuda", dtype=torch.float16)
        C_rs = torch.empty((M, N), device="cuda", dtype=torch.float16)
        art_ss.kernel(A, Wp, Sc, C_ss)
        art_rs.kernel(A, Wp, Sc, C_rs)
        torch.cuda.synchronize()
        self.assertEqual((C_ss - C_ref).abs().max().item(), 0.0)
        self.assertEqual((C_rs - C_ref).abs().max().item(), 0.0)

    # ------------------------------------------------------------------
    # 5. Direction 3 Boundary Fixes: Sibling Identity in Stage 3 + Local Context Isolation
    # ------------------------------------------------------------------
    def test_05_direction3_sibling_identity_stage3_and_context_isolation(self) -> None:
        from laypipe.schedule.ws_constructor import ScheduleSpaceConfig, SymmetricScheduleConstructor

        # 5a. Gated Elem (X_load --e0(16KB)--> gate_mul <--e1(32KB)-- G_load):
        #     Both X_load (Dir 1) and G_load (Dir 3 sibling turnaround) produce distinct
        #     Pareto candidates that survive Stage 3 dedup, get distinct fingerprints, and
        #     materialize CarrierSpec onto the actual target edge (e0 vs e1)!
        dims = {"c": 4, "r": 4}
        m_id = LinearLayout({"reg": 3, "lane": 5}, dims, F2Matrix.identity(8))
        m_tr = LinearLayout(
            {"reg": 3, "lane": 5},
            dims,
            F2Matrix.from_col_bits(8, [[4], [5], [6], [7], [0], [1], [2], [3]]),
        )
        # X_load: row-major (1,16), G_load: col-major (16,1) so G_load matches m_tr while
        # pushing m_id onto G_load preserves 128b vs SMEM with asymmetric d1/d3 tradeoffs!
        hbm_row = HybridAddressMap.from_strides(dims, [1, 16], elem_bits=16)
        hbm_col = HybridAddressMap.from_strides(dims, [16, 1], elem_bits=16)

        fg_gate = TileFlowGraph("dir3_gated_stage3_identity")
        fg_gate.add_node(
            FlowNode(
                0,
                "X_load",
                "load",
                anchor_layout=m_id,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm_row, elem_bits=16, traffic_fraction=1.0),
            )
        )
        fg_gate.add_node(
            FlowNode(
                1,
                "G_load",
                "load",
                anchor_layout=m_tr,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm_col, elem_bits=16, traffic_fraction=1.0),
            )
        )
        fg_gate.add_node(FlowNode(2, "gate_mul", "elem", anchor_layout=m_tr, allow_ldsm_trans=True))
        fg_gate.add_edge(FlowEdge(0, 0, 2, operand_role="lhs", tile_bytes=16384))
        fg_gate.add_edge(FlowEdge(1, 1, 2, operand_role="gate", tile_bytes=32768))

        ctor = SymmetricScheduleConstructor(hw=DEFAULT_HOPPER_SPEC)
        cfg = ScheduleSpaceConfig(
            stage_depths=(1, 3),
            topologies=("single_wg",),
            num_warps=4,
            allow_relocatable_toggle=False,
        )
        pool = ctor.construct(fg_gate, config=cfg)
        self.assertGreater(len(pool.legal_plans), 0)

        # Must contain BOTH origin-branch (e0 -> X_load) AND sibling-redirected (e0->e1 -> G_load)
        # even when both share the exact same stop_point ("stop1a_s2r") and scope ("shared.dyn")!
        orig_plans = [
            vp for vp in pool.legal_plans
            if vp.plan.carriers[0].target_op_id == 0 and vp.plan.carriers[0].stop_point == "stop1a_s2r"
        ]
        sib_plans = [
            vp for vp in pool.legal_plans
            if vp.plan.carriers[1].target_op_id == 1
            and vp.plan.carriers[1].target_edge_id == 1
            and vp.plan.carriers[1].stop_point == "stop1a_s2r"
        ]
        self.assertGreater(len(orig_plans), 0, "Expected Stage 3 stop1a_s2r plans absorbing on origin X_load (e0)")
        self.assertGreater(len(sib_plans), 0, "Expected Stage 3 stop1a_s2r plans redirected to sibling G_load (e1)")

        # Check distinct fingerprints, sibling tag format e0->e1, and exact SMEM tile_bytes accounting (d=1):
        # At d=1, origin e0 RingSMEM(16KB) + default e1 RegDirect(0B) = 16KB,
        # whereas sibling redirect e0 RegDirect(0B) + e1 RingSMEM(32KB) = 32KB!
        self.assertTrue(any("e0->e1:" in vp.plan.plan_tag for vp in sib_plans))
        orig_fps = {vp.plan.fingerprint("sm_90a") for vp in orig_plans}
        sib_fps = {vp.plan.fingerprint("sm_90a") for vp in sib_plans}
        self.assertEqual(orig_fps & sib_fps, set(), "Origin and sibling plans must have distinct fingerprints")
        orig_d1 = [vp for vp in orig_plans if vp.plan.pipeline_stages == 1]
        sib_d1 = [vp for vp in sib_plans if vp.plan.pipeline_stages == 1]
        self.assertEqual(orig_d1[0].report.total_smem_bytes, 16384)
        self.assertEqual(sib_d1[0].report.total_smem_bytes, 32768)

        # 5b. Cross-shape MMA P_K sibling turnaround with 8-bit dst0.s2r_layout / ldmatrix_layout
        #     and 9-bit loop-invariant sibling V_load (origin is compute op -> orig g2r_base is None):
        #     Must NOT crash on 9x9 @ 8x8, must use V_load's own cp.async baseline & in_loop=False!
        a_dims = {"k": 4, "m": 4}  # 8-bit
        b_dims = {"k": 4, "n": 5}  # 9-bit
        m_a_id = LinearLayout({"reg": 3, "lane": 5}, a_dims, F2Matrix.identity(8))
        m_a_pk = LinearLayout(
            {"reg": 3, "lane": 5},
            a_dims,
            F2Matrix.from_col_bits(8, [[3], [1], [2], [0], [4], [5], [6], [7]]),
        )
        m_b_id = LinearLayout({"reg": 4, "lane": 5}, b_dims, F2Matrix.identity(9))
        hbm_v = HybridAddressMap.from_strides(b_dims, [1, 16], elem_bits=16)

        fg_xshape = TileFlowGraph("dir3_xshape_mma_context_isolation")
        # Origin producer is chained WGMMA1 (in_loop=True), so origin g2r_base is None!
        fg_xshape.add_node(FlowNode(0, "P_wgmma", "wgmma", in_loop=True, loop_depth=1, anchor_layout=m_a_pk))
        # Sibling V_load is 9-bit static_weight outside the loop (in_loop=False -> local_loop_mult=1.0)!
        fg_xshape.add_node(
            FlowNode(
                1,
                "V_load",
                "load",
                in_loop=False,
                loop_depth=0,
                anchor_layout=m_b_id,
                boundary_attr=TensorBoundaryAttr("static_weight", hbm_map=hbm_v, elem_bits=16, reuse_count_r=32),
            )
        )
        # Consumer WGMMA has 8-bit s2r_layout & ldmatrix_layout from operand A!
        fg_xshape.add_node(
            FlowNode(
                2,
                "wgmma_pv",
                "wgmma",
                in_loop=True,
                loop_depth=1,
                anchor_layout=m_a_id,
                s2r_layout=m_a_id,
                ldmatrix_layout=m_a_id,
                contraction_dim="k",
            )
        )
        fg_xshape.add_edge(FlowEdge(0, 0, 2, operand_role="lhs", in_loop=True, tile_bytes=8192))
        fg_xshape.add_edge(FlowEdge(1, 1, 2, operand_role="rhs", in_loop=False, tile_bytes=16384))

        b_x = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg_xshape)
        cr_x = [r for r in b_x.conflict_results if r.edge_id == 0][0]
        v_smem_cands = [c for c in cr_x.candidates if c.stop_point == "stop1a_s2r" and c.carrier_spec.target_op_id == 1]
        v_g2r_cands = [c for c in cr_x.candidates if c.stop_point == "stop1b_g2r" and c.carrier_spec.target_op_id == 1]
        v_prepack_cands = [c for c in cr_x.candidates if c.stop_point == "stop2_prepack_hbm" and c.carrier_spec.target_op_id == 1]
        self.assertGreater(len(v_smem_cands), 0, "Cross-shape 9-bit V_load Law1a SMEM must succeed without 9x9@8x8 crash")
        self.assertGreater(len(v_g2r_cands), 0, "Cross-shape 9-bit V_load Law1b G2R must succeed")
        self.assertGreater(len(v_prepack_cands), 0, "Cross-shape 9-bit V_load Law1-HBM must succeed without 8-bit ldmatrix crash")
        # V_load is in_loop=False, so its Law1a SMEM d=1 cost uses local_loop_mult=1.0 (<< 20 * 48 = 960)!
        self.assertLess(v_smem_cands[0].total_cost_d1, 200.0)
        # V_load's G2R swaps k bit 0<->1 (still 16B? Let's verify target_edge_id == 1 is set!)
        self.assertEqual(v_g2r_cands[0].carrier_spec.target_edge_id, 1)


if __name__ == "__main__":
    unittest.main()

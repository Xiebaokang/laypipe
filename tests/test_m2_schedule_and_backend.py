"""Milestone M2 tests: UnifiedVerifier, SymmetricScheduleConstructor, C++ Pass Plugin, Backend A on H100."""

import unittest

import torch

from laypipe.algebra import F2Matrix, HybridAddressMap, LinearLayout
from laypipe.backends import TileLangBackendA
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
from laypipe.schedule import (
    ScheduleSpaceConfig,
    SymmetricScheduleConstructor,
    UnifiedVerifier,
)


def _make_standard_4bit_layouts() -> tuple[LinearLayout, LinearLayout, LinearLayout]:
    """Same 16x16 4-bit Marlin test layouts as M1."""
    m_hbm = F2Matrix.identity(8)
    m_ldm = F2Matrix(
        num_rows=8,
        cols=[
            1 << 0,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 4,
            1 << 5,
            1 << 6,
            1 << 7,
        ],
    )
    m_marlin = F2Matrix(
        num_rows=8,
        cols=[
            1 << 0,
            1 << 4,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 5,
            1 << 6,
            1 << 7,
        ],
    )
    dims = {"reg": 3, "lane": 5}
    return (
        LinearLayout(in_dims=dims, out_dims={"k": 4, "n": 4}, matrix=m_hbm),
        LinearLayout(in_dims=dims, out_dims={"k": 4, "n": 4}, matrix=m_ldm),
        LinearLayout(in_dims=dims, out_dims={"k": 4, "n": 4}, matrix=m_marlin),
    )


class TestM2ScheduleAndBackend(unittest.TestCase):
    def test_01_verifier_exp4_smem_and_reg_2cta_cliffs(self) -> None:
        """Exp 4 physical cliffs: s=3 (114,688B, <=128r -> 2 CTA/SM) vs s=4 (163,840B -> 1 CTA/SM) vs Prop_X (194r -> 1 CTA/SM)."""
        fg = TileFlowGraph("exp4_gated_gemm")
        fg.add_node(FlowNode(op_id=0, name="X", op_kind="load"))
        fg.add_node(FlowNode(op_id=1, name="G", op_kind="load"))
        fg.add_node(FlowNode(op_id=2, name="W", op_kind="load"))
        fg.add_node(FlowNode(op_id=3, name="gate_mul", op_kind="elem"))
        fg.add_node(FlowNode(op_id=4, name="wgmma", op_kind="wgmma"))
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=3, operand_role="lhs", tile_bytes=16384))
        fg.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=3, operand_role="gate", tile_bytes=16384))
        fg.add_edge(FlowEdge(edge_id=2, src_op=3, dst_op=4, operand_role="lhs", tile_bytes=16384))
        fg.add_edge(FlowEdge(edge_id=3, src_op=2, dst_op=4, operand_role="rhs", tile_bytes=16384))

        nodes = {
            op_id: NodeState(op_id=op_id, op_kind=n.op_kind, warpgroup_id=0, issue_order=op_id, reg_quota=255)
            for op_id, n in fg.nodes.items()
        }

        def make_plan(ring_slots: int, base_regs: int, extra_addr: int, stages: int) -> JointPlan:
            return JointPlan(
                graph_name=fg.name,
                node_states=nodes,
                carriers={
                    0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", ring_slots, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3)),
                    1: CarrierSpec(1, "RingSMEM", "stop1a_s2r", ring_slots, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3)),
                    2: CarrierSpec(2, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none"),
                    3: CarrierSpec(3, "RingSMEM", "stop1c_g2s", ring_slots, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3)),
                },
                num_warps=8,
                topology="single_wg",
                pipeline_stages=stages,
                scratch_smem_bytes=0,
                base_regs_per_thread=base_regs,
                extra_addr_regs=extra_addr,
            )

        verifier = UnifiedVerifier()

        # s=3: 2 ring slots * (16+16+16 KiB) + 16 KiB scratch = 112 KiB = 114,688 B <= 116,224 B; 126 regs -> 2 CTA/SM!
        rep_s3_g = verifier.verify(fg, make_plan(ring_slots=2, base_regs=126, extra_addr=0, stages=3))
        self.assertTrue(rep_s3_g.is_legal)
        self.assertEqual(rep_s3_g.total_smem_bytes, 114_688)
        self.assertGreaterEqual(rep_s3_g.smem_margin_2cta, 0)
        self.assertEqual(rep_s3_g.reg_2cta_cliff, 128)
        self.assertEqual(rep_s3_g.est_regs_aligned, 128)
        self.assertEqual(rep_s3_g.est_cta_per_sm, 2)

        # s=4: 3 ring slots * 48 KiB + 16 KiB scratch = 160 KiB = 163,840 B > 116,224 B -> drops to 1 CTA/SM!
        rep_s4_g = verifier.verify(fg, make_plan(ring_slots=3, base_regs=126, extra_addr=0, stages=4))
        self.assertTrue(rep_s4_g.is_legal)
        self.assertEqual(rep_s4_g.total_smem_bytes, 163_840)
        self.assertLess(rep_s4_g.smem_margin_2cta, 0)
        self.assertEqual(rep_s4_g.max_cta_by_smem, 1)
        self.assertEqual(rep_s4_g.est_cta_per_sm, 1)

        # Prop_X_HBM at s=3: live regs = 194 > 128 -> reg cliff forces 1 CTA/SM!
        rep_s3_x = verifier.verify(fg, make_plan(ring_slots=2, base_regs=194, extra_addr=0, stages=3))
        self.assertTrue(rep_s3_x.is_legal)
        self.assertEqual(rep_s3_x.max_cta_by_smem, 2)
        self.assertEqual(rep_s3_x.max_cta_by_reg, 1)
        self.assertLess(rep_s3_x.reg_margin_2cta, 0)
        self.assertEqual(rep_s3_x.est_cta_per_sm, 1)

    def test_02_verifier_exp2a_smem_wall_async_and_deadlock(self) -> None:
        """Exp 2A SMEM wall (235,520B rejected vs 229,376B legal), async violation, and deadlock detection."""
        fg = TileFlowGraph("exp2a_w8a16")
        fg.add_node(FlowNode(op_id=0, name="A", op_kind="load"))
        fg.add_node(FlowNode(op_id=1, name="B", op_kind="load"))
        fg.add_node(FlowNode(op_id=2, name="Scale", op_kind="load"))
        fg.add_node(FlowNode(op_id=3, name="dequant_mma", op_kind="wgmma"))
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=3, operand_role="lhs", tile_bytes=32768))
        fg.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=3, operand_role="rhs", tile_bytes=32768))
        fg.add_edge(FlowEdge(edge_id=2, src_op=2, dst_op=3, operand_role="scale", tile_bytes=2048))

        nodes = {
            op_id: NodeState(op_id=op_id, op_kind=n.op_kind, warpgroup_id=0, issue_order=op_id)
            for op_id, n in fg.nodes.items()
        }
        verifier = UnifiedVerifier()

        # s=4 (3 ring slots) with Scale in RingSMEM: 3*(32+32+2) + 32 scratch = 230 KiB = 235,520 B > 232,448 B -> REJECTED!
        plan_scale_smem = JointPlan(
            graph_name=fg.name,
            node_states=nodes,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"),
                2: CarrierSpec(2, "RingSMEM", "stop1a_s2r", 3, "shared.dyn", "merged_ring_mbarrier"),
            },
            num_warps=8,
            pipeline_stages=4,
            scratch_smem_bytes=32768,
            base_regs_per_thread=96,
        )
        rep_fail = verifier.verify(fg, plan_scale_smem)
        self.assertFalse(rep_fail.is_legal)
        self.assertEqual(rep_fail.total_smem_bytes, 235_520)
        self.assertTrue(any("SMEM capacity wall" in v for v in rep_fail.violations))

        # Zero-SMEM Scale (RegDirect): 3*(32+32) + 32 scratch = 224 KiB = 229,376 B <= 232,448 B -> LEGAL!
        plan_scale_zero_smem = JointPlan(
            graph_name=fg.name,
            node_states=nodes,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"),
                2: CarrierSpec(2, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none"),
            },
            num_warps=8,
            pipeline_stages=4,
            scratch_smem_bytes=32768,
            base_regs_per_thread=96,
        )
        rep_ok = verifier.verify(fg, plan_scale_zero_smem)
        self.assertTrue(rep_ok.is_legal)
        self.assertEqual(rep_ok.total_smem_bytes, 229_376)

        # Illegal early_rs_release on shared.dyn (SS) consumer -> rejected by Law 3
        bad_early = JointPlan(
            graph_name=fg.name,
            node_states=nodes,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                2: CarrierSpec(2, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "early_rs_release"),
            },
            num_warps=8,
            pipeline_stages=3,
        )
        rep_async = verifier.verify(fg, bad_early)
        self.assertFalse(rep_async.is_legal)
        self.assertFalse(rep_async.async_contract_ok)

        # Inverted same-WG issue_order (consumer 3 scheduled BEFORE producer 0) -> deadlock cycle!
        bad_order_nodes = dict(nodes)
        bad_order_nodes[0] = NodeState(0, "load", warpgroup_id=0, issue_order=10)
        bad_order_nodes[3] = NodeState(3, "wgmma", warpgroup_id=0, issue_order=1)
        bad_deadlock = JointPlan(
            graph_name=fg.name,
            node_states=bad_order_nodes,
            carriers=plan_scale_zero_smem.carriers,
            num_warps=8,
            pipeline_stages=4,
            scratch_smem_bytes=32768,
        )
        rep_dead = verifier.verify(fg, bad_deadlock)
        self.assertFalse(rep_dead.is_legal)
        self.assertFalse(rep_dead.deadlock_free)

    def test_03_constructor_exp3b_fa3_rs_vs_ss_and_setmaxnreg(self) -> None:
        """Exp 3B BF16 FA3 2-WG: d=3 SS (262,144B) rejected, RS (229,376B) legal, WS setmaxnreg RF checked."""
        fg = TileFlowGraph("exp3b_fa3_2wg")
        fg.add_node(FlowNode(op_id=0, name="Q", op_kind="load", in_loop=False))
        fg.add_node(FlowNode(op_id=1, name="K", op_kind="load", in_loop=True))
        fg.add_node(FlowNode(op_id=2, name="V", op_kind="load", in_loop=True))
        fg.add_node(FlowNode(op_id=3, name="qk_gemm", op_kind="wgmma", in_loop=True))
        fg.add_node(FlowNode(op_id=4, name="pv_gemm", op_kind="wgmma", in_loop=True))
        fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=3, operand_role="lhs", tile_bytes=32768, in_loop=False))
        fg.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=3, operand_role="rhs", tile_bytes=32768, in_loop=True))
        fg.add_edge(FlowEdge(edge_id=2, src_op=3, dst_op=4, operand_role="lhs", tile_bytes=32768, relocatable=True, in_loop=True))
        fg.add_edge(FlowEdge(edge_id=3, src_op=2, dst_op=4, operand_role="rhs", tile_bytes=32768, in_loop=True))

        ctor = SymmetricScheduleConstructor()
        pool = ctor.construct(
            fg,
            config=ScheduleSpaceConfig(
                stage_depths=(2, 3),
                topologies=("ws_2cons",),
                ws_reg_profiles=((40, 240), (24, 240)),  # (40,240) exceeds 65,536 RF; (24,240) fits!
                ring_slot_policy="full_stages",
                base_regs_per_thread=144,
                allow_relocatable_toggle=True,
                allow_early_rs_release=True,
            ),
        )

        # At d=3, SS uses 32 + 3*(32+32) + 32 = 256 KiB = 262,144 B > 232,448 B -> must be rejected!
        d3_ss_rejected = [
            vp
            for vp in pool.rejected_plans
            if vp.plan.pipeline_stages == 3 and vp.plan.carriers[2].storage_scope == "shared.dyn"
        ]
        self.assertGreaterEqual(len(d3_ss_rejected), 1)
        self.assertTrue(all(vp.report.total_smem_bytes == 262_144 for vp in d3_ss_rejected))

        # At d=3, RS with (24, 240) uses 32 + 3*(32+32) = 224 KiB = 229,376 B <= 232,448 B -> LEGAL!
        d3_rs_legal = [
            vp
            for vp in pool.legal_plans
            if vp.plan.pipeline_stages == 3 and vp.plan.carriers[2].storage_scope == "local.fragment"
        ]
        self.assertGreaterEqual(len(d3_rs_legal), 1)
        self.assertTrue(all(vp.report.total_smem_bytes == 229_376 for vp in d3_rs_legal))
        self.assertTrue(any(vp.plan.carriers[2].sync_protocol == "early_rs_release" for vp in d3_rs_legal))

        # Every legal ws_2cons plan must satisfy CTA RF <= 65,536 (so (40, 240) was rejected!)
        for vp in pool.legal_plans:
            self.assertLessEqual(vp.report.cta_total_regs, 65_536)
            self.assertEqual(vp.plan.node_states[0].reg_quota, 24)

    def test_04_constructor_exp1b_lightweight_and_marlin_4bit_compressed_ring(self) -> None:
        """Exp 1B preserves zero-SMEM d=1 RegDirect; Marlin 4-bit gets 4-stage compressed-SMEM ring under 2-CTA cliff."""
        # Part A: Exp 1B lightweight matched filter
        fg_mf = TileFlowGraph("exp1b_matched_filter")
        fg_mf.add_node(FlowNode(op_id=0, name="signal", op_kind="load"))
        fg_mf.add_node(FlowNode(op_id=1, name="template", op_kind="load"))
        fg_mf.add_node(FlowNode(op_id=2, name="corr", op_kind="reduce"))
        fg_mf.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=2, tile_bytes=4096))
        fg_mf.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=2, tile_bytes=4096))

        ctor = SymmetricScheduleConstructor()
        pool_mf = ctor.construct(
            fg_mf,
            config=ScheduleSpaceConfig(
                stage_depths=(1, 3),
                topologies=("single_wg",),
                num_warps=2,
                base_regs_per_thread=32,
            ),
        )
        zero_smem_d1 = [
            vp
            for vp in pool_mf.legal_plans
            if vp.plan.pipeline_stages == 1 and vp.report.total_smem_bytes == 0
        ]
        self.assertGreaterEqual(len(zero_smem_d1), 1)
        self.assertEqual(zero_smem_d1[0].plan.carriers[0].carrier_kind, "RegDirect")

        # Part B: Marlin 4-bit compressed-SMEM 4-stage ring
        lay_hbm, lay_ldm, lay_marlin = _make_standard_4bit_layouts()
        fg_m = TileFlowGraph("marlin_4bit_gemm")
        fg_m.add_node(FlowNode(op_id=0, name="A_fp16", op_kind="load", in_loop=True))
        fg_m.add_node(
            FlowNode(
                op_id=1,
                name="W_int4",
                op_kind="load",
                in_loop=True,
                anchor_layout=lay_hbm,
                boundary_attr=TensorBoundaryAttr(
                    mutability="static_weight",
                    hbm_map=HybridAddressMap.from_strides({"k": 4, "n": 4}, (16, 1), elem_bits=4),
                    elem_bits=4,
                    reuse_count_r=1024,
                    tile_shape=(16, 16),
                    full_shape=(256, 256),
                ),
            )
        )
        fg_m.add_node(
            FlowNode(
                op_id=2,
                name="lop3_dequant",
                op_kind="lop3_dequant",
                in_loop=True,
                anchor_layout=lay_marlin,
                ldmatrix_layout=lay_ldm,
            )
        )
        fg_m.add_node(FlowNode(op_id=3, name="wgmma", op_kind="wgmma", in_loop=True))
        fg_m.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=3, operand_role="lhs", tile_bytes=16384))
        fg_m.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=2, operand_role="rhs", tile_bytes=4096, elem_bits=4))
        fg_m.add_edge(FlowEdge(edge_id=2, src_op=2, dst_op=3, operand_role="rhs", tile_bytes=16384))

        bpp = BoundedPermPropagator().run(fg_m)
        pool_m = ctor.construct(
            fg_m,
            bpp_bundle=bpp,
            config=ScheduleSpaceConfig(
                stage_depths=(2, 4),
                topologies=("single_wg", "ws_1cons"),
                ring_slot_policy="full_stages",
                base_regs_per_thread=72,
            ),
        )
        marlin_d4 = [
            vp
            for vp in pool_m.legal_plans
            if vp.plan.pipeline_stages == 4
            and any(rp.variant == "marlin_4bit" for rp in vp.plan.repacks)
            and vp.plan.carriers[1].version_count == 4
            and vp.plan.carriers[1].storage_scope == "shared.dyn"
        ]
        self.assertGreaterEqual(len(marlin_d4), 1)
        # 4 * (16 KiB + 4 KiB) = 80 KiB = 81,920 B << 116,224 B 2-CTA cliff!
        for vp in marlin_d4:
            self.assertEqual(vp.report.total_smem_bytes, 81_920)
            self.assertGreater(vp.report.smem_margin_2cta, 0)

    def test_05_cpp_plugin_swizzle_f2_equivalence_and_tir_pass(self) -> None:
        """Verify liblaypipe_tilelang.so C++ SwizzleMode <-> F2 equivalence and PrimFuncPass mutation."""
        backend = TileLangBackendA(target="cuda")

        # 1. Exact C++ F2Matrix <-> TileLang SwizzleMode equivalence across b=0..3 and dtypes
        for elem_bits, expected_u16 in [(16, 3), (8, 4), (4, 5)]:
            for b_bits, expected_width, expected_align in [
                (0, 1, 128),
                (1, 32, 256),
                (2, 64, 512),
                (3, 128, 1024),
            ]:
                eq = backend.verify_swizzle_equivalence(expected_u16 + 6, b_bits, elem_bits)
                self.assertEqual(eq["u16"], expected_u16)
                self.assertTrue(eq["f2_bijective"])
                self.assertTrue(eq["g2s_can_tma"])
                self.assertEqual(eq["tl_b_bits"], b_bits)
                self.assertEqual(eq["tl_byte_width"], expected_width)
                self.assertEqual(eq["tl_smem_align"], expected_align)

        # 2. C++ ApplyJointPlanPass injects deterministic swizzle + overrides pipeline num_stages
        func = backend.build_gated_gemm_prim_func(M=256, N=256, K=256, variant="Prop_G_SMEM")
        func_after, before, after = backend.apply_deterministic_pass(
            func,
            buffer_swizzle_b={"X_shared": 3, "G_shared": 3, "W_shared": 2},
            pipeline_num_stages=2,
        )
        self.assertFalse(before["deterministic_lowered"])
        self.assertTrue(after["deterministic_lowered"])
        self.assertEqual(before["pipelined_loops"][0]["num_stages"], 3)
        self.assertEqual(after["pipelined_loops"][0]["num_stages"], 2)

        ann_map = {a["buffer_name"]: a["swizzle_b"] for a in after["annotated_layouts"]}
        self.assertEqual(ann_map["X_shared"], 3)
        self.assertEqual(ann_map["G_shared"], 3)
        self.assertEqual(ann_map["W_shared"], 2)

        # 3. Overriding pipeline_num_stages=0 cleanly strips num_stages for d=1 execution
        _, _, after_d1 = backend.apply_deterministic_pass(func, pipeline_num_stages=0)
        self.assertEqual(len(after_d1["pipelined_loops"]), 0)

    def test_06_backend_a_h100_gated_gemm_all_variants_and_dual_gemm_rs_ss(self) -> None:
        """End-to-end H100 GPU compilation & numerical verification for GatedGEMM (4 variants) and DualGEMM (RS/SS)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")

        backend = TileLangBackendA(target="cuda")
        torch.manual_seed(42)

        # --- Part A: BF16 Gated GEMM Y = (X * G^T) @ W ---
        M, N, K = 256, 256, 256
        X = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25
        G = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.25
        W = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.25
        ref_y = ((X.float() * G.T.float()) @ W.float()).to(torch.bfloat16)

        G_packed = G.T.contiguous()
        X_packed = X.T.contiguous()

        dummy_nodes = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}
        variants_to_test = [
            ("Prop_G_SMEM", 3, (X, G, W)),
            ("Prop_G_SMEM", 1, (X, G, W)),
            ("Prop_G_HBM", 3, (X, G_packed, W)),
            ("Prop_X_HBM", 3, (X_packed, G, W)),
            ("StopAtLoad_DirectReg", 1, (X, G, W)),
        ]
        for variant, stages, inputs in variants_to_test:
            plan = JointPlan(
                graph_name=f"gated_gemm_{variant}_s{stages}",
                node_states=dummy_nodes,
                carriers={
                    0: CarrierSpec(
                        0,
                        "RingSMEM" if stages >= 2 else "RegDirect",
                        "stop1a_s2r",
                        max(1, stages - 1),
                        "shared.dyn" if stages >= 2 else "local.fragment",
                        "merged_ring_mbarrier" if stages >= 2 else "none",
                        common_swizzle=(3, 3, 3),
                    )
                },
                num_warps=8,
                topology="single_wg",
                pipeline_stages=stages,
            )
            art = backend.compile_gated_gemm_from_plan(
                plan,
                M=M,
                N=N,
                K=K,
                variant=variant,
            )
            self.assertTrue(art.tir_after["deterministic_lowered"])
            self.assertGreater(len(art.cuda_source), 100)
            out_y = art.kernel(*inputs)
            torch.cuda.synchronize()
            max_err = (out_y.float() - ref_y.float()).abs().max().item()
            self.assertTrue(
                torch.allclose(out_y.float(), ref_y.float(), atol=3e-2, rtol=3e-2),
                f"{variant} s={stages} max_abs_err={max_err:.5f}",
            )

        # --- Part B: Dual-GEMM Q @ K^T @ V switching intermediate P between RS and SS ---
        M_a, K_a, D_a = 128, 128, 64
        Q = torch.randn((M_a, D_a), device="cuda", dtype=torch.float16) * 0.2
        K_mat = torch.randn((K_a, D_a), device="cuda", dtype=torch.float16) * 0.2
        V_mat = torch.randn((K_a, D_a), device="cuda", dtype=torch.float16) * 0.2
        ref_o = ((Q.float() @ K_mat.T.float()) @ V_mat.float()).to(torch.float16)

        outs = {}
        for p_storage in ("RS", "SS"):
            func = backend.build_dual_gemm_rs_ss_prim_func(
                M=M_a, K=K_a, D=D_a, p_storage=p_storage
            )
            plan = JointPlan(
                graph_name=f"dual_gemm_{p_storage}",
                node_states=dummy_nodes,
                carriers={},
                num_warps=4,
                topology="single_wg",
                pipeline_stages=2,
            )
            art = backend.compile_prim_func(
                func,
                plan=plan,
                variant=p_storage,
                buffer_swizzle_b={"Q_shared": 3, "K_shared": 3, "V_shared": 3},
                out_idx=[3],
            )
            self.assertTrue(art.tir_after["deterministic_lowered"])
            out_o = art.kernel(Q, K_mat, V_mat)
            torch.cuda.synchronize()
            outs[p_storage] = out_o
            max_err = (out_o.float() - ref_o.float()).abs().max().item()
            self.assertTrue(
                torch.allclose(out_o.float(), ref_o.float(), atol=2e-2, rtol=2e-2),
                f"DualGEMM {p_storage} max_abs_err={max_err:.5f}",
            )
        self.assertTrue(
            torch.allclose(outs["RS"].float(), outs["SS"].float(), atol=2e-2, rtol=2e-2)
        )


if __name__ == "__main__":
    unittest.main()

"""Milestone M3 tests: C++17 6-Regime Interval Max-Plus Pruner & real nvcc ptxas-First Gate."""

import math
import unittest

import tvm_ffi

from laypipe._ffi import load_core
from laypipe.algebra import CopyAbsorptionReport
from laypipe.backends import TileLangBackendA
from laypipe.ir import CarrierSpec, FlowEdge, FlowNode, JointPlan, NodeState, TileFlowGraph
from laypipe.schedule import (
    ScheduleSpaceConfig,
    SymmetricScheduleConstructor,
    UnifiedVerifier,
    VerifiedPlan,
)
from laypipe.tuner import (
    IntervalMaxPlusPruner,
    PtxasCompileItem,
    PtxasFirstGate,
    PtxasGatePolicy,
    SIX_HARDWARE_REGIMES,
    compute_actual_cta_per_sm,
    compute_max_cycle_ratio_cpp,
    evaluate_plan_regimes,
)


class TestM3PruningAndPtxasGate(unittest.TestCase):
    def test_01_cpp_max_cycle_ratio_exact_math_and_deadlock(self) -> None:
        """Verify C++17 MaxPlusPruner::ComputeMaxCycleRatio matches Little's Law & detects deadlocks."""
        # Periodic pipeline graph:
        #   0 (load) -> 1 (compute) with RAW latency 900, k=0
        #   1 (compute) -> 0 (load) with WAR latency 300, k=d
        #   self-loops: 0->0 (w=100, k=1), 1->1 (w=300, k=1)
        expected = {1: 1200.0, 2: 600.0, 3: 400.0, 4: 300.0, 5: 300.0}
        for d, exp_ii in expected.items():
            ii = compute_max_cycle_ratio_cpp(
                num_nodes=2,
                src=[0, 1, 0, 1],
                dst=[1, 0, 0, 1],
                weights=[900.0, 300.0, 100.0, 300.0],
                dists=[0, d, 1, 1],
            )
            self.assertAlmostEqual(ii, exp_ii, places=5, msg=f"depth d={d}")

        # Early RS release shrinks WAR latency (300 -> 40) => d=2 drops from 600 -> 470!
        ii_early = compute_max_cycle_ratio_cpp(
            num_nodes=2,
            src=[0, 1, 0, 1],
            dst=[1, 0, 0, 1],
            weights=[900.0, 40.0, 100.0, 300.0],
            dists=[0, 2, 1, 1],
        )
        self.assertAlmostEqual(ii_early, 470.0, places=5)

        # Zero-iteration-distance positive cycle => +inf (deadlock)
        ii_dead = compute_max_cycle_ratio_cpp(
            num_nodes=2,
            src=[0, 1],
            dst=[1, 0],
            weights=[10.0, 5.0],
            dists=[0, 0],
        )
        self.assertTrue(math.isinf(ii_dead))

    def test_02_cpp_epsilon_pareto_zero_false_kill_and_safety_tiers(self) -> None:
        """Verify conservative epsilon-Pareto keeps cross-regime winners, near-ties, and higher safety tiers."""
        load_core()
        prune_fn = tvm_ffi.get_global_func("laypipe.pruning.epsilon_pareto_prune")

        # 5 candidates across 6 regimes:
        # 0: L2-Hot winner (tier=2, spill=0) -> KEEP
        # 1: HBM-Congested winner (tier=2, spill=0) -> KEEP
        # 2: Strictly dominated (>8% worse than #1 in ALL 6 regimes, tier=2, spill=0) -> PRUNE
        # 3: Within 4% of #1 across all regimes (< eps=0.08) -> KEEP (conservative no-false-kill)
        # 4: Slower than #1 (tier=1 -> no wait, let #1 be tier=1 and #4 be tier=2!)
        costs = [
            200.0, 210.0, 600.0, 610.0, 1200.0, 1210.0,  # cand 0 (L2-Hot best, tier=2)
            260.0, 270.0, 350.0, 360.0, 420.0, 430.0,    # cand 1 (HBM best, tier=1)
            400.0, 410.0, 500.0, 510.0, 600.0, 610.0,    # cand 2 (dominated by #1, tier=1 -> PRUNE!)
            268.0, 278.0, 362.0, 372.0, 434.0, 444.0,    # cand 3 (within ~3% of #1 -> KEEP!)
            320.0, 330.0, 420.0, 430.0, 520.0, 530.0,    # cand 4 (slower than #1, BUT tier=2 > tier=1 -> KEEP!)
        ]
        tiers = [2, 1, 1, 1, 2]
        spills = [0, 0, 0, 0, 0]

        kept = [int(x) for x in prune_fn(costs, 5, 6, tiers, spills, 0.08)]
        self.assertEqual(kept, [0, 1, 3, 4])
        self.assertNotIn(2, kept)

        # Also check spill protection: a spilling candidate (spill=1) cannot prune a non-spilling one (spill=0)
        costs2 = [
            100.0, 100.0, 100.0, 100.0, 100.0, 100.0,  # fast but spill=1
            200.0, 200.0, 200.0, 200.0, 200.0, 200.0,  # slower but spill=0
        ]
        kept2 = [int(x) for x in prune_fn(costs2, 2, 6, [2, 2], [1, 0], 0.08)]
        self.assertEqual(kept2, [0, 1])

    def test_03_exp4_exp1b_exp2b_exp3a_interval_pruning_behavior(self) -> None:
        """Verify 6-regime IntervalMaxPlusPruner reproduces Exp 4, Exp 1B, Exp 2B, Exp 3A physics."""
        verifier = UnifiedVerifier()
        pruner = IntervalMaxPlusPruner(regimes=SIX_HARDWARE_REGIMES, eps=0.08)

        # --- Case A: Exp 4 Gated GEMM ---
        fg4 = TileFlowGraph("exp4_gated_gemm")
        fg4.add_node(FlowNode(op_id=0, name="X", op_kind="load"))
        fg4.add_node(FlowNode(op_id=1, name="G", op_kind="load"))
        fg4.add_node(FlowNode(op_id=2, name="W", op_kind="load"))
        fg4.add_node(FlowNode(op_id=3, name="gate_mul", op_kind="elem"))
        fg4.add_node(FlowNode(op_id=4, name="wgmma", op_kind="wgmma"))
        fg4.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=3, tile_bytes=16384))
        fg4.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=3, tile_bytes=16384))
        fg4.add_edge(FlowEdge(edge_id=2, src_op=3, dst_op=4, tile_bytes=16384))
        fg4.add_edge(FlowEdge(edge_id=3, src_op=2, dst_op=4, tile_bytes=16384))
        n4 = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg4.nodes.items()}

        ldsm_ok = CopyAbsorptionReport(
            path_kind="S2R", selected_inst="LDSM.T", max_vec_bytes=16,
            can_cp_async=False, can_tma=False, tma_splits=1, gmem_sectors_32b=1,
            bank_conflict_way=1, free_broadcast_dim=0, breaks_subbyte=False,
            subbyte_unpack_ops=0, common_swizzle=(3, 3, 3), column_action=(),
            best_reordered_vec_bytes=16, downgrade_cost_cyc=0.0,
        )
        direct_2b = CopyAbsorptionReport(
            path_kind="G2R", selected_inst="LDG.16", max_vec_bytes=2,
            can_cp_async=False, can_tma=False, tma_splits=0, gmem_sectors_32b=32,
            bank_conflict_way=1, free_broadcast_dim=0, breaks_subbyte=False,
            subbyte_unpack_ops=0, common_swizzle=(0, 0, 0), column_action=(),
            best_reordered_vec_bytes=2, downgrade_cost_cyc=160.0,
        )

        p_g_smem_s3 = JointPlan(
            graph_name=fg4.name, node_states=n4,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RingSMEM", "stop1a_s2r", 2, "shared.dyn", "merged_ring_mbarrier", absorption=ldsm_ok, common_swizzle=(3, 3, 3)),
                2: CarrierSpec(2, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none"),
                3: CarrierSpec(3, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
            },
            num_warps=8, topology="single_wg", pipeline_stages=3, base_regs_per_thread=126, plan_tag="Prop_G_SMEM_s3",
        )
        p_g_smem_s4 = JointPlan(
            graph_name=fg4.name, node_states=n4,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RingSMEM", "stop1a_s2r", 3, "shared.dyn", "merged_ring_mbarrier", absorption=ldsm_ok, common_swizzle=(3, 3, 3)),
                2: CarrierSpec(2, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none"),
                3: CarrierSpec(3, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"),
            },
            num_warps=8, topology="single_wg", pipeline_stages=4, base_regs_per_thread=126, plan_tag="Prop_G_SMEM_s4",
        )
        p_x_hbm_s3 = JointPlan(
            graph_name=fg4.name, node_states=n4,
            carriers=p_g_smem_s3.carriers,
            num_warps=8, topology="single_wg", pipeline_stages=3, base_regs_per_thread=194, plan_tag="Prop_X_HBM_s3",
        )
        p_direct_s1 = JointPlan(
            graph_name=fg4.name, node_states=n4,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"),
                1: CarrierSpec(1, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none", absorption=direct_2b),
                2: CarrierSpec(2, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none"),
                3: CarrierSpec(3, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"),
            },
            num_warps=8, topology="single_wg", pipeline_stages=1, base_regs_per_thread=120, plan_tag="StopAtLoad_DirectReg",
        )

        vps4 = [VerifiedPlan(p, verifier.verify(fg4, p)) for p in (p_g_smem_s3, p_g_smem_s4, p_x_hbm_s3, p_direct_s1)]
        pool4 = pruner.prune(fg4, vps4, keep_bucket_seeds=False)
        tags4 = {sc.plan.plan_tag for sc in pool4.kept_candidates}
        # Prop_G_SMEM_s3 (2 CTA/SM) must survive and dominate Prop_X_HBM_s3 (1 CTA/SM, 194r) & StopAtLoad_DirectReg!
        self.assertIn("Prop_G_SMEM_s3", tags4)
        self.assertNotIn("Prop_X_HBM_s3", tags4)
        self.assertNotIn("StopAtLoad_DirectReg", tags4)

        # Verify Prop_G_SMEM_s3 strictly beats Prop_G_SMEM_s4 on HBM-Stream thanks to 2 CTA/SM!
        c_s3, _ = evaluate_plan_regimes(fg4, p_g_smem_s3, vps4[0].report, SIX_HARDWARE_REGIMES)
        c_s4, _ = evaluate_plan_regimes(fg4, p_g_smem_s4, vps4[1].report, SIX_HARDWARE_REGIMES)
        self.assertLess(c_s3[2], c_s4[2])  # HBM-Stream TC

        # --- Case B: Exp 1B lightweight matched filter (d=1 RegDirect wins L2-Hot and survives!) ---
        fg1b = TileFlowGraph("exp1b_matched_filter")
        fg1b.add_node(FlowNode(op_id=0, name="sig", op_kind="load"))
        fg1b.add_node(FlowNode(op_id=1, name="tpl", op_kind="load"))
        fg1b.add_node(FlowNode(op_id=2, name="corr", op_kind="reduce"))
        fg1b.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=2, tile_bytes=4096))
        fg1b.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=2, tile_bytes=4096))
        ctor = SymmetricScheduleConstructor()
        pool1b_raw = ctor.construct(
            fg1b,
            config=ScheduleSpaceConfig(stage_depths=(1, 3), topologies=("single_wg",), num_warps=2, base_regs_per_thread=32),
        )
        pool1b = pruner.prune(fg1b, pool1b_raw.legal_plans, keep_bucket_seeds=False)
        d1_cands = [sc for sc in pool1b.kept_candidates if sc.plan.pipeline_stages == 1]
        self.assertGreaterEqual(len(d1_cands), 1)
        # Under L2-Hot (regime 0), d=1 RegDirect beats d=3 RingSMEM!
        d3_all = [vp for vp in pool1b_raw.legal_plans if vp.plan.pipeline_stages == 3]
        c_d1 = d1_cands[0].regime_cycles[0]
        c_d3, _ = evaluate_plan_regimes(fg1b, d3_all[0].plan, d3_all[0].report, SIX_HARDWARE_REGIMES)
        self.assertLess(c_d1, c_d3[0])

        # --- Case C: Exp 2B FP8 MLA FanOut decouple dominates blocked async ---
        fg2b = TileFlowGraph("exp2b_fp8_mla")
        fg2b.add_node(FlowNode(op_id=0, name="kv_latent", op_kind="load"))
        fg2b.add_node(FlowNode(op_id=1, name="qk", op_kind="wgmma"))
        fg2b.add_node(FlowNode(op_id=2, name="pv", op_kind="wgmma"))
        fg2b.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, tile_bytes=8192, elem_bits=8))
        fg2b.add_edge(FlowEdge(edge_id=1, src_op=0, dst_op=2, tile_bytes=8192, elem_bits=8))
        n2b = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg2b.nodes.items()}
        p_native_fo = JointPlan(
            graph_name=fg2b.name, node_states=n2b,
            carriers={
                0: CarrierSpec(0, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt"),
                1: CarrierSpec(1, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt"),
            },
            num_warps=4, pipeline_stages=1, base_regs_per_thread=64, plan_tag="Native_FanOut",
        )
        p_decoupled_fo = JointPlan(
            graph_name=fg2b.name, node_states=n2b,
            carriers={
                0: CarrierSpec(0, "DecoupledFanOut", "fanout_decouple", 3, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none"),
            },
            num_warps=4, pipeline_stages=4, base_regs_per_thread=64, plan_tag="DecoupledFanOut_d4",
        )
        c_nat, _ = evaluate_plan_regimes(fg2b, p_native_fo, verifier.verify(fg2b, p_native_fo))
        c_dec, _ = evaluate_plan_regimes(fg2b, p_decoupled_fo, verifier.verify(fg2b, p_decoupled_fo))
        self.assertLess(c_dec[2], c_nat[2])  # HBM-Stream TC
        self.assertLess(c_dec[4], c_nat[4])  # HBM-Congested TC

        # --- Case D: Exp 3A FA3 RS vs SS with early_rs_release ---
        fg3a = TileFlowGraph("exp3a_fa3")
        fg3a.add_node(FlowNode(op_id=0, name="K", op_kind="load"))
        fg3a.add_node(FlowNode(op_id=1, name="qk", op_kind="wgmma"))
        fg3a.add_node(FlowNode(op_id=2, name="pv", op_kind="wgmma"))
        fg3a.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=1, tile_bytes=16384))
        fg3a.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=2, tile_bytes=16384, relocatable=True))
        n3a = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg3a.nodes.items()}
        p_rs_std = JointPlan(
            graph_name=fg3a.name, node_states=n3a,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none"),
            },
            num_warps=4, pipeline_stages=2, base_regs_per_thread=128,
        )
        p_rs_early = JointPlan(
            graph_name=fg3a.name, node_states=n3a,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "early_rs_release"),
            },
            num_warps=4, pipeline_stages=2, base_regs_per_thread=128,
        )
        _, ii_std = evaluate_plan_regimes(fg3a, p_rs_std, verifier.verify(fg3a, p_rs_std))
        _, ii_early = evaluate_plan_regimes(fg3a, p_rs_early, verifier.verify(fg3a, p_rs_early))
        self.assertLessEqual(ii_early[0], ii_std[0])

    def test_04_ptxas_gate_real_nvcc_clean_spill_and_cta_cliff(self) -> None:
        """Real nvcc 12.8 -arch=sm_90a + cuobjdump resource gate: pass clean, reject spill & CTA cliff drop."""
        clean_cu = r"""
extern "C" __global__ void clean_vec_add(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ c,
                                         int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}
"""
        spill_cu = r"""
extern "C" __global__ void forced_local_spill(const float* __restrict__ a,
                                              float* __restrict__ out,
                                              int idx) {
  float local_buf[256];
  int tid = threadIdx.x;
  #pragma unroll 1
  for (int i = 0; i < 256; ++i) {
    local_buf[i] = a[(tid + i) & 255] * 1.5f + float(i);
  }
  out[tid] = local_buf[(idx + tid) & 255];
}
"""
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(
                arch="sm_90a",
                max_stack_bytes=256,
                max_spill_bytes=0,
                min_cta_per_sm=1,
                reject_cta_drop_vs_est=True,
                max_workers=2,
            )
        )
        items = [
            PtxasCompileItem(
                plan_id="clean_2cta",
                cuda_source=clean_cu,
                num_warps=8,
                dyn_smem_bytes=114_688,  # <= 116,224 -> 2 CTA/SM
                est_cta_per_sm=2,
                use_tilelang_includes=False,
            ),
            PtxasCompileItem(
                plan_id="forced_spill",
                cuda_source=spill_cu,
                num_warps=8,
                dyn_smem_bytes=0,
                est_cta_per_sm=1,
                use_tilelang_includes=False,
            ),
            PtxasCompileItem(
                plan_id="smem_cliff_drop",
                cuda_source=clean_cu,
                num_warps=8,
                dyn_smem_bytes=163_840,  # > 116,224 -> drops to 1 CTA/SM < est 2!
                est_cta_per_sm=2,
                use_tilelang_includes=False,
            ),
        ]
        ledgers = gate.evaluate_batch(items)
        by_id = {l.plan_id: l for l in ledgers}

        # 1. Clean kernel passes with 0 stack, 0 spill, 2 CTA/SM!
        l_clean = by_id["clean_2cta"]
        self.assertTrue(l_clean.compile_ok, l_clean.reject_reason)
        self.assertTrue(l_clean.passed_gate, l_clean.reject_reason)
        self.assertGreater(l_clean.regs_per_thread, 0)
        self.assertEqual(l_clean.stack_frame_bytes, 0)
        self.assertEqual(l_clean.actual_cta_per_sm, 2)
        self.assertIn("REG:", l_clean.cuobjdump_summary)

        # 2. Spilling kernel compiles cleanly yet gets rejected by STACK > 256B!
        l_spill = by_id["forced_spill"]
        self.assertTrue(l_spill.compile_ok, l_spill.reject_reason)
        self.assertFalse(l_spill.passed_gate)
        self.assertGreaterEqual(l_spill.stack_frame_bytes, 1024)
        self.assertIn("STACK=", l_spill.reject_reason)

        # 3. Occupancy cliff drop (163,840 B -> ActualCTA=1 < est=2) rejected!
        l_drop = by_id["smem_cliff_drop"]
        self.assertTrue(l_drop.compile_ok)
        self.assertFalse(l_drop.passed_gate)
        self.assertEqual(l_drop.actual_cta_per_sm, 1)
        self.assertIn("Occupancy cliff drop", l_drop.reject_reason)

        # 4. Exact Hopper 8-reg alignment occupancy check (126r -> 2 CTA vs 134r -> 1 CTA)
        cta_126, al_126 = compute_actual_cta_per_sm(126, 114_688, num_warps=8)
        cta_134, al_134 = compute_actual_cta_per_sm(134, 114_688, num_warps=8)
        self.assertEqual((cta_126, al_126), (2, 128))
        self.assertEqual((cta_134, al_134), (1, 136))

    def test_05_ptxas_gate_parallel_on_real_tilelang_backend_a_kernels(self) -> None:
        """Compile real Backend A TileLang-generated CUDA sources through PtxasFirstGate in parallel."""
        backend = TileLangBackendA(target="cuda")
        dummy_nodes = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

        plan_s3 = JointPlan(
            graph_name="gated_gemm_s3",
            node_states=dummy_nodes,
            carriers={0: CarrierSpec(0, "RingSMEM", "stop1a_s2r", 2, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3))},
            num_warps=8, topology="single_wg", pipeline_stages=3,
        )
        plan_s1 = JointPlan(
            graph_name="gated_gemm_s1",
            node_states=dummy_nodes,
            carriers={0: CarrierSpec(0, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none")},
            num_warps=8, topology="single_wg", pipeline_stages=1,
        )
        art_g_smem = backend.compile_gated_gemm_from_plan(plan_s3, M=256, N=256, K=256, variant="Prop_G_SMEM")
        art_g_hbm = backend.compile_gated_gemm_from_plan(plan_s3, M=256, N=256, K=256, variant="Prop_G_HBM")
        art_direct = backend.compile_gated_gemm_from_plan(plan_s1, M=256, N=256, K=256, variant="StopAtLoad_DirectReg")

        plan_dual = JointPlan(
            graph_name="dual_gemm", node_states=dummy_nodes, carriers={},
            num_warps=4, topology="single_wg", pipeline_stages=2,
        )
        art_rs = backend.compile_prim_func(
            backend.build_dual_gemm_rs_ss_prim_func(M=128, K=128, D=64, p_storage="RS"),
            plan=plan_dual, variant="RS",
            buffer_swizzle_b={"Q_shared": 3, "K_shared": 3, "V_shared": 3}, out_idx=[3],
        )
        art_ss = backend.compile_prim_func(
            backend.build_dual_gemm_rs_ss_prim_func(M=128, K=128, D=64, p_storage="SS"),
            plan=plan_dual, variant="SS",
            buffer_swizzle_b={"Q_shared": 3, "K_shared": 3, "V_shared": 3}, out_idx=[3],
        )

        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(
                arch="sm_90a",
                max_stack_bytes=512,
                max_spill_bytes=512,
                min_cta_per_sm=1,
                max_workers=4,
            )
        )
        items = [
            PtxasCompileItem("Prop_G_SMEM_s3", art_g_smem.cuda_source, num_warps=8, use_tilelang_includes=True),
            PtxasCompileItem("Prop_G_HBM_s3", art_g_hbm.cuda_source, num_warps=8, use_tilelang_includes=True),
            PtxasCompileItem("StopAtLoad_DirectReg", art_direct.cuda_source, num_warps=8, use_tilelang_includes=True),
            PtxasCompileItem("DualGEMM_RS", art_rs.cuda_source, num_warps=4, use_tilelang_includes=True),
            PtxasCompileItem("DualGEMM_SS", art_ss.cuda_source, num_warps=4, use_tilelang_includes=True),
        ]
        ledgers = gate.evaluate_batch(items)
        for l in ledgers:
            self.assertTrue(l.compile_ok, f"{l.plan_id}: {l.reject_reason}")
            self.assertGreater(l.regs_per_thread, 0, f"{l.plan_id} should report real REG > 0")
            self.assertGreaterEqual(l.actual_cta_per_sm, 1, f"{l.plan_id} should have >=1 CTA/SM")
            self.assertIn("REG:", l.cuobjdump_summary)

        # Verify cache hit on repeat submission (0.0 ms compile time)
        cached_l = gate.evaluate_one(items[0])
        self.assertEqual(cached_l.compile_ms, 0.0)
        self.assertEqual(cached_l.regs_per_thread, ledgers[0].regs_per_thread)


if __name__ == "__main__":
    unittest.main()

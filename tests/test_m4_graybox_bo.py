"""Milestone M4 tests: Online MAP + Matern-5/2 ARD Gray-Box BO, 10 Symmetric Moves, Exp 1-4 & Live H100."""

import math
import unittest

import numpy as np
import torch

from laypipe.algebra import CopyAbsorptionReport
from laypipe.backends import TileLangBackendA
from laypipe.ir import CarrierSpec, FlowEdge, FlowNode, JointPlan, NodeState, TileFlowGraph
from laypipe.schedule import UnifiedVerifier, VerifiedPlan
from laypipe.tuner import (
    ALL_MOVE_NAMES,
    CalibratedPhysicsPrior,
    EvalOutcome,
    GrayBoxJointTuner,
    Matern52ArdGP,
    PtxasCompileItem,
    PtxasFirstGate,
    PtxasGatePolicy,
    PtxasResourceLedger,
    SymmetricMutationEngine,
    ValidityClassifier,
    extract_joint_features,
)


def _mock_ledger(
    plan_id: str,
    regs: int,
    smem: int,
    cta: int,
    stack: int = 0,
    spill: int = 0,
) -> PtxasResourceLedger:
    return PtxasResourceLedger(
        plan_id=plan_id,
        compile_ok=True,
        kernel_name=plan_id,
        regs_per_thread=regs,
        regs_aligned=((regs + 7) // 8) * 8,
        stack_frame_bytes=stack,
        spill_stores_bytes=spill,
        spill_loads_bytes=0,
        static_smem_bytes=0,
        dyn_smem_bytes=smem,
        total_smem_bytes=smem,
        cmem_bytes=0,
        actual_cta_per_sm=cta,
        passed_gate=(stack <= 256 and spill == 0 and cta >= 1),
        reject_reason="",
        compile_ms=1.0,
    )


def _build_exp4_graph_and_pool() -> tuple[TileFlowGraph, list[VerifiedPlan], dict[str, tuple[float, PtxasResourceLedger]]]:
    """Construct the exact 4x4 Exp 4 Gated GEMM pool + real H100 measured latency/ledger table."""
    fg = TileFlowGraph("exp4_gated_gemm_4x4")
    fg.add_node(FlowNode(op_id=0, name="X", op_kind="load"))
    fg.add_node(FlowNode(op_id=1, name="G", op_kind="load"))
    fg.add_node(FlowNode(op_id=2, name="W", op_kind="load"))
    fg.add_node(FlowNode(op_id=3, name="gate_mul", op_kind="elem"))
    fg.add_node(FlowNode(op_id=4, name="wgmma", op_kind="wgmma"))
    fg.add_edge(FlowEdge(edge_id=0, src_op=0, dst_op=3, operand_role="lhs", tile_bytes=16384))
    fg.add_edge(FlowEdge(edge_id=1, src_op=1, dst_op=3, operand_role="gate", tile_bytes=16384))
    fg.add_edge(FlowEdge(edge_id=2, src_op=3, dst_op=4, operand_role="lhs", tile_bytes=16384))
    fg.add_edge(FlowEdge(edge_id=3, src_op=2, dst_op=4, operand_role="rhs", tile_bytes=16384))
    nodes = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg.nodes.items()}

    ldsm_ok = CopyAbsorptionReport(
        "S2R", "LDSM.T", 16, False, False, 1, 1, 1, 0, False, 0, (3, 3, 3), (), 16, 0.0
    )
    cvt_bad = CopyAbsorptionReport(
        "S2R", "LDS.16", 2, False, False, 0, 16, 4, 0, False, 0, (0, 0, 0), (), 2, 120.0
    )

    # Real H100 measured 4x4 table anchored directly to README.md Section 1.2 Exp 4
    table = {
        # variant, stage: (latency_us, regs, smem, cta, stop_g, base_regs, extra_reg, rep)
        ("Prop_X_HBM", 1): (295.12, 124, 65_536, 2, "stop2_prepack_hbm", 124, 0, ldsm_ok),
        ("Prop_X_HBM", 2): (216.02, 128, 65_536, 2, "stop2_prepack_hbm", 128, 0, ldsm_ok),
        ("Prop_X_HBM", 3): (339.55, 194, 114_688, 1, "stop2_prepack_hbm", 194, 0, ldsm_ok),
        ("Prop_X_HBM", 4): (358.20, 196, 163_840, 1, "stop2_prepack_hbm", 196, 0, ldsm_ok),
        ("Prop_G_SMEM", 1): (315.90, 122, 65_536, 2, "stop1a_s2r", 122, 0, ldsm_ok),
        ("Prop_G_SMEM", 2): (186.50, 124, 65_536, 2, "stop1a_s2r", 124, 0, ldsm_ok),
        ("Prop_G_SMEM", 3): (154.73, 126, 114_688, 2, "stop1a_s2r", 126, 0, ldsm_ok),  # GLOBAL OPTIMUM!
        ("Prop_G_SMEM", 4): (168.32, 128, 163_840, 1, "stop1a_s2r", 128, 0, ldsm_ok),
        ("Prop_G_HBM", 1): (407.06, 122, 65_536, 2, "stop2_prepack_hbm", 122, 0, ldsm_ok),
        ("Prop_G_HBM", 2): (192.40, 124, 65_536, 2, "stop2_prepack_hbm", 124, 0, ldsm_ok),
        ("Prop_G_HBM", 3): (156.60, 126, 114_688, 2, "stop2_prepack_hbm", 126, 0, ldsm_ok),
        ("Prop_G_HBM", 4): (171.20, 128, 163_840, 1, "stop2_prepack_hbm", 128, 0, ldsm_ok),
        ("Native", 1): (462.00, 124, 65_536, 2, "stop0_cvt", 124, 0, cvt_bad),
        ("Native", 2): (328.40, 126, 65_536, 2, "stop0_cvt", 126, 0, cvt_bad),
        ("Native", 3): (295.12, 128, 114_688, 2, "stop0_cvt", 128, 0, cvt_bad),
        ("Native", 4): (312.50, 130, 163_840, 1, "stop0_cvt", 130, 0, cvt_bad),
    }

    verifier = UnifiedVerifier()
    vps: list[VerifiedPlan] = []
    truth: dict[str, tuple[float, PtxasResourceLedger]] = {}

    for (variant, stage), (lat, regs, smem, cta, stop_g, base_r, extra_r, rep) in table.items():
        slots = 1 if stage <= 1 else (stage - 1)
        sync = "merged_ring_mbarrier" if slots >= 2 else "none"
        # Distinguish Prop_X_HBM vs Prop_G_HBM cleanly in edge 0 vs edge 1 stop_point
        stop_x = "stop2_prepack_hbm" if variant == "Prop_X_HBM" else "stop1c_g2s"
        stop_g_eff = "stop1c_g2s" if variant == "Prop_X_HBM" else stop_g
        tag = f"{variant}|s{stage}"
        plan = JointPlan(
            graph_name=fg.name,
            node_states=nodes,
            carriers={
                0: CarrierSpec(0, "RingSMEM", stop_x, slots, "shared.dyn", sync, common_swizzle=(3, 3, 3)),
                1: CarrierSpec(
                    1,
                    "RingSMEM" if variant != "Native" else "ScratchSMEM",
                    stop_g_eff,
                    slots if variant != "Native" else 1,
                    "shared.dyn",
                    sync if variant != "Native" else "explicit_bar_cvt",
                    absorption=rep,
                    common_swizzle=(3, 3, 3) if variant != "Native" else (0, 0, 0),
                ),
                2: CarrierSpec(2, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none"),
                3: CarrierSpec(3, "RingSMEM", "stop1c_g2s", slots, "shared.dyn", sync, common_swizzle=(3, 3, 3)),
            },
            num_warps=8,
            topology="single_wg",
            pipeline_stages=stage,
            base_regs_per_thread=base_r,
            extra_addr_regs=extra_r,
            plan_tag=tag,
        )
        vrep = verifier.verify(fg, plan)
        assert vrep.is_legal, f"{tag} unexpectedly illegal: {vrep.violations}"
        vps.append(VerifiedPlan(plan=plan, report=vrep))
        truth[plan.fingerprint()] = (lat, _mock_ledger(tag, regs, smem, cta))

    return fg, vps, truth


class TestM4GrayBoxBO(unittest.TestCase):
    def test_01_online_map_prior_matern52_ard_gp_and_validity_classifier(self) -> None:
        """Verify online MAP regime identification, Matern-5/2 ARD GP accuracy, and p_valid suppression."""
        fg, vps, truth = _build_exp4_graph_and_pool()
        feats = [extract_joint_features(fg, vp.plan, vp.report) for vp in vps]

        # 1. Online MAP prior calibration distinguishes HBM-Congested vs L2-Hot workloads
        y_hbm = [math.log(truth[vp.plan.fingerprint()][0]) for vp in vps]
        prior_hbm = CalibratedPhysicsPrior()
        prior_hbm.fit(feats[:8], y_hbm[:8])
        # Calibrated predictions correlate positively with real Exp 4 log latencies
        preds = np.array([prior_hbm.predict(f) for f in feats])
        corr = float(np.corrcoef(preds, np.array(y_hbm))[0, 1])
        self.assertGreater(corr, 0.55)

        # Synthetic L2-Hot latency curve should calibrate onto an l2_hot mixture
        y_l2 = [math.log(max(10.0, f.regime_cycles[0] * 0.5)) for f in feats]
        prior_l2 = CalibratedPhysicsPrior()
        prior_l2.fit(feats[:8], y_l2[:8])
        self.assertIn("l2", prior_l2.regime_name)

        # 2. Matern-5/2 ARD GP accurately interpolates nonlinear residuals & gives larger std far away
        rng = np.random.default_rng(7)
        X_train = rng.normal(size=(12, 6))
        y_train = np.sin(X_train[:, 0]) + 0.5 * X_train[:, 1] ** 2
        gp = Matern52ArdGP()
        gp.fit(list(X_train), list(y_train))
        for i in range(12):
            mu, sd = gp.predict(X_train[i])
            self.assertAlmostEqual(mu, float(y_train[i]), delta=0.12)
            self.assertLess(sd, 0.20)
        _, sd_far = gp.predict(np.full(6, 8.0))
        _, sd_near = gp.predict(X_train[0])
        self.assertGreater(sd_far, sd_near * 2.0)

        # 3. ValidityClassifier suppresses failed neighborhood while preserving valid points
        vclf = ValidityClassifier(lengthscale=1.0)
        v_ok = np.zeros(6)
        v_fail = np.full(6, 5.0)
        vclf.fit([v_ok, v_ok + 0.1, v_fail, v_fail + 0.1], [True, True, False, False])
        self.assertGreater(vclf.predict_proba(v_ok), 0.85)
        self.assertLess(vclf.predict_proba(v_fail), 0.10)
        self.assertLess(vclf.predict_proba(v_fail + 0.2), 0.50)

    def test_02_ten_symmetric_moves_and_coupled_saddle_jumps(self) -> None:
        """Verify all 10 symmetric moves and single-step coupled jumps for Exp 3A and Exp 2A."""
        self.assertEqual(len(ALL_MOVE_NAMES), 10)
        engine = SymmetricMutationEngine()
        verifier = UnifiedVerifier()

        # 1. Exp 3A coupled_storage_reg: jump in 1 step from (paired_rs, single_wg, d=2) -> (paired_ss, overlap, d=2)
        fg3a = TileFlowGraph("exp3a_jump")
        fg3a.add_node(FlowNode(0, "Q", "load", in_loop=False))
        fg3a.add_node(FlowNode(1, "K", "load", in_loop=True))
        fg3a.add_node(FlowNode(2, "V", "load", in_loop=True))
        fg3a.add_node(FlowNode(3, "qk", "wgmma", in_loop=True))
        fg3a.add_node(FlowNode(4, "pv", "wgmma", in_loop=True))
        fg3a.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=16384, in_loop=False))
        fg3a.add_edge(FlowEdge(1, 1, 3, "rhs", tile_bytes=16384, in_loop=True))
        fg3a.add_edge(FlowEdge(2, 3, 4, "lhs", tile_bytes=16384, relocatable=True, in_loop=True))
        fg3a.add_edge(FlowEdge(3, 2, 4, "rhs", tile_bytes=16384, in_loop=True))
        n3a = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i, reg_quota=255) for i, n in fg3a.nodes.items()}

        saddle_rs = JointPlan(
            graph_name=fg3a.name,
            node_states=n3a,
            carriers={
                0: CarrierSpec(0, "ScratchSMEM", "stop1c_g2s", 1, "shared.dyn", "none"),
                1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                2: CarrierSpec(2, "RegDirect", "paired_onchip", 1, "local.fragment", "none"),
                3: CarrierSpec(3, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
            },
            num_warps=4,
            topology="single_wg",
            pipeline_stages=2,
            base_regs_per_thread=120,
            plan_tag="saddle_rs",
        )
        props_3a = engine.propose_neighbors(fg3a, saddle_rs)
        sr_jumps = [
            p
            for p in props_3a
            if p.move_name == "coupled_storage_reg"
            and p.verified.plan.carriers[2].storage_scope == "shared.dyn"
            and p.verified.plan.topology == "overlap"
        ]
        self.assertGreaterEqual(len(sr_jumps), 1)

        # 2. Exp 2A coupled_perm_stage: jump in 1 step from (Scale-SMEM, d=3) -> legal (Scale-RegDirect, d=4)!
        fg2a = TileFlowGraph("exp2a_jump")
        fg2a.add_node(FlowNode(0, "A", "load"))
        fg2a.add_node(FlowNode(1, "B", "load"))
        fg2a.add_node(FlowNode(2, "Scale", "load"))
        fg2a.add_node(FlowNode(3, "mma", "wgmma"))
        fg2a.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=32768))
        fg2a.add_edge(FlowEdge(1, 1, 3, "rhs", tile_bytes=32768))
        fg2a.add_edge(FlowEdge(2, 2, 3, "scale", tile_bytes=2048))
        n2a = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg2a.nodes.items()}

        saddle_scale_s3 = JointPlan(
            graph_name=fg2a.name,
            node_states=n2a,
            carriers={
                0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"),
                2: CarrierSpec(2, "RingSMEM", "stop1a_s2r", 2, "shared.dyn", "merged_ring_mbarrier"),
            },
            num_warps=8,
            topology="single_wg",
            pipeline_stages=3,
            scratch_smem_bytes=32768,
            base_regs_per_thread=96,
            plan_tag="scale_smem_s3",
        )
        self.assertTrue(verifier.verify(fg2a, saddle_scale_s3).is_legal)
        # Pure move_stage to d=4 with Scale still in SMEM exceeds 232,448B -> rejected!
        props_stage_only = engine.propose_neighbors(
            fg2a, saddle_scale_s3, allowed_moves=("move_stage",)
        )
        self.assertFalse(any(p.verified.plan.pipeline_stages == 4 for p in props_stage_only))

        # Coupled jump evicts Scale from SMEM AND moves to d=4 simultaneously -> 229,376B LEGAL!
        props_coupled = engine.propose_neighbors(
            fg2a, saddle_scale_s3, allowed_moves=("coupled_perm_stage",)
        )
        unlocked_d4 = [
            p
            for p in props_coupled
            if p.verified.plan.pipeline_stages == 4
            and p.verified.plan.carriers[2].storage_scope == "local.fragment"
            and p.verified.report.total_smem_bytes == 229_376
        ]
        self.assertGreaterEqual(len(unlocked_d4), 1)

    def test_03_exp4_4x4_saddle_benchmark_beats_order_a_and_order_b(self) -> None:
        """Exp 4 4x4 physical saddle: Gray-Box BO finds global optimum (Prop_G_SMEM, s=3, 154.73us) <= 12 evals."""
        fg, vps, truth = _build_exp4_graph_and_pool()

        def eval_exp4(plan: JointPlan, _rep) -> EvalOutcome:
            lat, ledger = truth[plan.fingerprint()]
            return EvalOutcome(ok=True, latency_us=lat, ledger=ledger)

        tuner = GrayBoxJointTuner()
        res = tuner.tune(
            fg,
            vps,
            eval_exp4,
            budget=12,
            init_batch_size=4,
            prune_initial_pool=False,
        )
        self.assertIsNotNone(res.best_plan)
        self.assertEqual(res.best_plan.plan_tag, "Prop_G_SMEM|s3")
        self.assertAlmostEqual(res.best_latency_us, 154.73, places=2)
        self.assertLessEqual(res.best_eval_step, 11)
        # Decisively beats Order A (216.02 us, -39.7% gap) & Order B (295.12 us, -90.5% gap)
        self.assertLess(res.best_latency_us, 216.02 * 0.75)

    def test_04_all_exp1_to_exp3_coupling_benchmarks_within_40_evals(self) -> None:
        """Verify GrayBoxJointTuner solves Exp 1A, 1B, 2A, 2B, 3A, 3B within <= 20 evals incl. crashes."""
        verifier = UnifiedVerifier()
        tuner = GrayBoxJointTuner()

        def run_benchmark(
            name: str,
            fg: TileFlowGraph,
            entries: list[tuple[JointPlan, EvalOutcome]],
            expected_best_tag: str,
            expected_best_us: float,
            budget: int = 16,
        ) -> None:
            vps: list[VerifiedPlan] = []
            outcomes: dict[str, EvalOutcome] = {}
            for plan, out in entries:
                rep = verifier.verify(fg, plan)
                assert rep.is_legal, f"{name}/{plan.plan_tag} illegal: {rep.violations}"
                vps.append(VerifiedPlan(plan, rep))
                outcomes[plan.fingerprint()] = out

            res = tuner.tune(
                fg,
                vps,
                lambda p, _r: outcomes[p.fingerprint()],
                budget=min(budget, len(vps)),
                init_batch_size=min(4, len(vps)),
                prune_initial_pool=False,
            )
            self.assertIsNotNone(res.best_plan, name)
            self.assertEqual(res.best_plan.plan_tag, expected_best_tag, f"{name} history={[(h.plan_tag, h.latency_us, h.ok) for h in res.history]}")
            self.assertAlmostEqual(res.best_latency_us, expected_best_us, places=2, msg=name)
            self.assertLessEqual(res.total_evals, 40)

        # --- Exp 1A: BF16 Gated Matmul ---
        fg1a = TileFlowGraph("exp1a")
        fg1a.add_node(FlowNode(0, "G", "load"))
        fg1a.add_node(FlowNode(1, "wgmma", "wgmma"))
        fg1a.add_edge(FlowEdge(0, 0, 1, "gate", tile_bytes=16384))
        n1a = {
            0: NodeState(0, "load", warpgroup_id=0, issue_order=0),
            1: NodeState(1, "wgmma", warpgroup_id=0, issue_order=1),
        }
        run_benchmark(
            "Exp1A",
            fg1a,
            [
                (JointPlan("exp1a", n1a, {0: CarrierSpec(0, "RingSMEM", "stop1a_s2r", 2, "shared.dyn", "merged_ring_mbarrier")}, pipeline_stages=3, plan_tag="Pipeline_SMEM_Bridge_s3"), EvalOutcome(True, 39.63)),
                (JointPlan("exp1a", n1a, {0: CarrierSpec(0, "PrepackHBM", "stop2_prepack_hbm", 2, "shared.dyn", "merged_ring_mbarrier")}, pipeline_stages=3, plan_tag="Full_HBM_Prepack_s3"), EvalOutcome(True, 39.87)),
                (JointPlan("exp1a", n1a, {0: CarrierSpec(0, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none")}, pipeline_stages=1, plan_tag="StopAtLoad_DirectReg"), EvalOutcome(True, 114.84)),
                (JointPlan("exp1a", n1a, {0: CarrierSpec(0, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt")}, pipeline_stages=1, plan_tag="Native_RowTrans"), EvalOutcome(True, 220.76)),
            ],
            "Pipeline_SMEM_Bridge_s3",
            39.63,
        )

        # --- Exp 1B: Channel Matched Filter (d=1 RegDirect wins!) ---
        fg1b = TileFlowGraph("exp1b")
        fg1b.add_node(FlowNode(0, "sig", "load"))
        fg1b.add_node(FlowNode(1, "tpl", "load"))
        fg1b.add_node(FlowNode(2, "corr", "reduce"))
        fg1b.add_edge(FlowEdge(0, 0, 2, tile_bytes=4096))
        fg1b.add_edge(FlowEdge(1, 1, 2, tile_bytes=4096))
        n1b = {
            0: NodeState(0, "load", warpgroup_id=0, issue_order=0),
            1: NodeState(1, "load", warpgroup_id=0, issue_order=1),
            2: NodeState(2, "reduce", warpgroup_id=0, issue_order=2),
        }
        run_benchmark(
            "Exp1B",
            fg1b,
            [
                (JointPlan("exp1b", n1b, {0: CarrierSpec(0, "RegDirect", "stop2_prepack_hbm", 1, "local.fragment", "none"), 1: CarrierSpec(1, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none")}, num_warps=2, pipeline_stages=1, base_regs_per_thread=32, plan_tag="signal_packed_s1"), EvalOutcome(True, 9.28)),
                (JointPlan("exp1b", n1b, {0: CarrierSpec(0, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none"), 1: CarrierSpec(1, "RegDirect", "stop2_prepack_hbm", 1, "local.fragment", "none")}, num_warps=2, pipeline_stages=1, base_regs_per_thread=32, plan_tag="template_packed_s1"), EvalOutcome(True, 9.56)),
                (JointPlan("exp1b", n1b, {0: CarrierSpec(0, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt"), 1: CarrierSpec(1, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none")}, num_warps=2, pipeline_stages=1, base_regs_per_thread=32, plan_tag="native_s1"), EvalOutcome(True, 10.80)),
                (JointPlan("exp1b", n1b, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RingSMEM", "stop2_prepack_hbm", 2, "shared.dyn", "merged_ring_mbarrier")}, num_warps=2, pipeline_stages=3, base_regs_per_thread=32, plan_tag="template_packed_s3"), EvalOutcome(True, 13.29)),
                (JointPlan("exp1b", n1b, {0: CarrierSpec(0, "RingSMEM", "stop2_prepack_hbm", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier")}, num_warps=2, pipeline_stages=3, base_regs_per_thread=32, plan_tag="signal_packed_s3"), EvalOutcome(True, 19.18)),
            ],
            "signal_packed_s1",
            9.28,
        )

        # --- Exp 2A: W8A16 Group-32 GEMM (includes OutOfResources failure at s=4!) ---
        fg2a = TileFlowGraph("exp2a")
        fg2a.add_node(FlowNode(0, "A", "load"))
        fg2a.add_node(FlowNode(1, "B", "load"))
        fg2a.add_node(FlowNode(2, "Scale", "load"))
        fg2a.add_node(FlowNode(3, "mma", "wgmma"))
        fg2a.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=32768))
        fg2a.add_edge(FlowEdge(1, 1, 3, "rhs", tile_bytes=32768))
        fg2a.add_edge(FlowEdge(2, 2, 3, "scale", tile_bytes=2048))
        n2a = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg2a.nodes.items()}
        run_benchmark(
            "Exp2A",
            fg2a,
            [
                (JointPlan("exp2a", n2a, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 2: CarrierSpec(2, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "none")}, pipeline_stages=1, plan_tag="S_kn_s1"), EvalOutcome(True, 422.7)),
                (JointPlan("exp2a", n2a, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 2: CarrierSpec(2, "RegDirect", "stop2_prepack_hbm", 1, "local.fragment", "none")}, pipeline_stages=1, plan_tag="S_nk_s1"), EvalOutcome(True, 433.7)),
                (JointPlan("exp2a", n2a, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 2: CarrierSpec(2, "RingSMEM", "stop0_cvt", 2, "shared.dyn", "merged_ring_mbarrier")}, pipeline_stages=3, plan_tag="S_kn_s3"), EvalOutcome(True, 418.1, _mock_ledger("S_kn_s3", 128, 165_888, 1, stack=24, spill=24))),
                (JointPlan("exp2a", n2a, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 2: CarrierSpec(2, "RegDirect", "stop2_prepack_hbm", 1, "local.fragment", "none")}, pipeline_stages=3, plan_tag="S_nk_s3"), EvalOutcome(True, 372.2, _mock_ledger("S_nk_s3", 120, 163_840, 1))),
                (JointPlan("exp2a", n2a, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"), 2: CarrierSpec(2, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none")}, pipeline_stages=4, scratch_smem_bytes=32768, plan_tag="ZeroSmem_s4"), EvalOutcome(True, 379.5, _mock_ledger("ZeroSmem_s4", 126, 229_376, 1))),
                (JointPlan("exp2a", n2a, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "merged_ring_mbarrier"), 2: CarrierSpec(2, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt")}, pipeline_stages=4, scratch_smem_bytes=28672, plan_tag="Fail_OutOfRes"), EvalOutcome(False, None, None, "OutOfResources")),
            ],
            "S_nk_s3",
            372.2,
        )

        # --- Exp 2B: FP8 MLA Shared KV FanOut ---
        fg2b = TileFlowGraph("exp2b")
        fg2b.add_node(FlowNode(0, "kv", "load"))
        fg2b.add_node(FlowNode(1, "qk", "wgmma"))
        fg2b.add_node(FlowNode(2, "pv", "wgmma"))
        fg2b.add_edge(FlowEdge(0, 0, 1, tile_bytes=8192, elem_bits=8))
        fg2b.add_edge(FlowEdge(1, 0, 2, tile_bytes=8192, elem_bits=8))
        n2b = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg2b.nodes.items()}
        run_benchmark(
            "Exp2B",
            fg2b,
            [
                (JointPlan("exp2b", n2b, {0: CarrierSpec(0, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt"), 1: CarrierSpec(1, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt")}, num_warps=4, pipeline_stages=1, plan_tag="Native_FanOut_s1"), EvalOutcome(True, 143.92)),
                (JointPlan("exp2b", n2b, {0: CarrierSpec(0, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt"), 1: CarrierSpec(1, "ScratchSMEM", "stop0_cvt", 1, "shared.dyn", "explicit_bar_cvt")}, num_warps=4, pipeline_stages=3, plan_tag="Native_FanOut_s3"), EvalOutcome(True, 143.95)),
                (JointPlan("exp2b", n2b, {0: CarrierSpec(0, "DecoupledFanOut", "fanout_decouple", 1, "shared.dyn", "none"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=4, pipeline_stages=1, plan_tag="SharedStage_s1"), EvalOutcome(True, 146.40)),
                (JointPlan("exp2b", n2b, {0: CarrierSpec(0, "DecoupledFanOut", "fanout_decouple", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=4, pipeline_stages=3, plan_tag="SharedStage_s3"), EvalOutcome(True, 91.50)),
                (JointPlan("exp2b", n2b, {0: CarrierSpec(0, "DecoupledFanOut", "fanout_decouple", 3, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=4, pipeline_stages=4, plan_tag="SharedStage_s4"), EvalOutcome(True, 91.06)),
            ],
            "SharedStage_s4",
            91.06,
        )

        # --- Exp 3A: TileLang FP8 FA3 HD256 (RS vs SS saddle!) ---
        fg3a = TileFlowGraph("exp3a")
        fg3a.add_node(FlowNode(0, "K", "load"))
        fg3a.add_node(FlowNode(1, "qk", "wgmma"))
        fg3a.add_node(FlowNode(2, "pv", "wgmma"))
        fg3a.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384, elem_bits=8))
        fg3a.add_edge(FlowEdge(1, 1, 2, tile_bytes=16384, elem_bits=8, relocatable=True))
        n3a_std = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i, reg_quota=255) for i, n in fg3a.nodes.items()}
        n3a_reg = {
            0: NodeState(0, "load", warpgroup_id=0, issue_order=0, reg_quota=40),
            1: NodeState(1, "wgmma", warpgroup_id=1, issue_order=1, reg_quota=232),
            2: NodeState(2, "wgmma", warpgroup_id=1, issue_order=2, reg_quota=232),
        }
        run_benchmark(
            "Exp3A",
            fg3a,
            [
                (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=4, topology="single_wg", pipeline_stages=1, base_regs_per_thread=128, plan_tag="paired_rs_serial"), EvalOutcome(True, 692.97)),
                (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 1: CarrierSpec(1, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")}, num_warps=4, topology="single_wg", pipeline_stages=1, base_regs_per_thread=128, plan_tag="paired_ss_serial"), EvalOutcome(True, 1179.24)),
                (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "early_rs_release")}, num_warps=4, topology="overlap", pipeline_stages=2, base_regs_per_thread=128, plan_tag="paired_rs_overlap_d2"), EvalOutcome(True, 616.70)),
                (JointPlan("exp3a", n3a_reg, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=8, topology="ws_1cons", pipeline_stages=2, base_regs_per_thread=180, plan_tag="paired_rs_overlap_d2_reg_spill"), EvalOutcome(True, 749.62, _mock_ledger("rs_spill", 232, 49_152, 1, stack=384, spill=128))),
                (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")}, num_warps=4, topology="overlap", pipeline_stages=2, base_regs_per_thread=128, plan_tag="paired_ss_overlap_d2_noreg"), EvalOutcome(True, 609.10)),
                (JointPlan("exp3a", n3a_reg, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")}, num_warps=8, topology="ws_1cons", pipeline_stages=2, base_regs_per_thread=160, plan_tag="paired_ss_overlap128_d2_reg"), EvalOutcome(True, 590.18, _mock_ledger("ss_opt", 196, 65_536, 1))),
            ],
            "paired_ss_overlap128_d2_reg",
            590.18,
        )

        # --- Exp 3B: BF16 FA3 3-WG (handles compile failure & finds RS setmaxnreg=160 -> 348.5us) ---
        fg3b = TileFlowGraph("exp3b_3wg")
        fg3b.add_node(FlowNode(0, "K", "load"))
        fg3b.add_node(FlowNode(1, "qk", "wgmma"))
        fg3b.add_node(FlowNode(2, "pv", "wgmma"))
        fg3b.add_edge(FlowEdge(0, 0, 1, tile_bytes=32768))
        fg3b.add_edge(FlowEdge(1, 1, 2, tile_bytes=32768, relocatable=True))
        n3b_160 = {
            0: NodeState(0, "load", warpgroup_id=0, issue_order=0, reg_quota=24),
            1: NodeState(1, "wgmma", warpgroup_id=1, issue_order=1, reg_quota=160),
            2: NodeState(2, "wgmma", warpgroup_id=1, issue_order=2, reg_quota=160),
        }
        n3b_noreg = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i, reg_quota=255) for i, n in fg3b.nodes.items()}
        run_benchmark(
            "Exp3B_3WG",
            fg3b,
            [
                (JointPlan("exp3b_3wg", n3b_noreg, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=16, topology="single_wg", pipeline_stages=2, base_regs_per_thread=96, plan_tag="rs_ws_d2_noreg_fail"), EvalOutcome(False, None, None, "ptxas reg overflow")),
                (JointPlan("exp3b_3wg", n3b_160, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")}, num_warps=16, topology="ws_3cons", pipeline_stages=2, base_regs_per_thread=120, plan_tag="ss_ws_d2_reg160"), EvalOutcome(True, 374.2)),
                (JointPlan("exp3b_3wg", n3b_160, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "early_rs_release")}, num_warps=16, topology="ws_3cons", pipeline_stages=2, base_regs_per_thread=120, plan_tag="rs_ws_d2_reg160"), EvalOutcome(True, 348.5)),
            ],
            "rs_ws_d2_reg160",
            348.5,
        )

    def test_05_live_h100_closed_loop_joint_tuning_with_backend_a_and_ptxas(self) -> None:
        """Full live H100 closed-loop tuning: Verifier -> Max-Plus -> ptxas Gate -> Backend A -> CUDA timing -> Gray-Box BO."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(
                arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1, max_workers=2
            )
        )
        verifier = UnifiedVerifier()

        M, N, K = 512, 512, 512
        torch.manual_seed(123)
        X = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.2
        G = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.2
        W = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.2
        ref_y = ((X.float() * G.T.float()) @ W.float()).to(torch.bfloat16)
        G_packed = G.T.contiguous()
        X_packed = X.T.contiguous()

        fg = TileFlowGraph("live_h100_gated_gemm")
        fg.add_node(FlowNode(0, "X", "load"))
        fg.add_node(FlowNode(1, "G", "load"))
        fg.add_node(FlowNode(2, "W", "load"))
        fg.add_node(FlowNode(3, "gate_mul", "elem"))
        fg.add_node(FlowNode(4, "wgmma", "wgmma"))
        fg.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=16384))
        fg.add_edge(FlowEdge(1, 1, 3, "gate", tile_bytes=16384))
        fg.add_edge(FlowEdge(2, 3, 4, "lhs", tile_bytes=16384))
        fg.add_edge(FlowEdge(3, 2, 4, "rhs", tile_bytes=16384))
        nodes = {i: NodeState(i, n.op_kind, warpgroup_id=0, issue_order=i) for i, n in fg.nodes.items()}

        specs = [
            ("Prop_G_SMEM", 1, "stop1a_s2r"),
            ("Prop_G_SMEM", 3, "stop1a_s2r"),
            ("Prop_G_HBM", 3, "stop2_prepack_hbm"),
            ("Prop_X_HBM", 3, "stop2_prepack_hbm"),
            ("StopAtLoad_DirectReg", 1, "stop1b_g2r"),
        ]
        vps: list[VerifiedPlan] = []
        plan_variant: dict[str, str] = {}
        for var, stg, stop_pt in specs:
            slots = 1 if stg <= 1 else (stg - 1)
            sync = "merged_ring_mbarrier" if slots >= 2 else "none"
            is_dir = var == "StopAtLoad_DirectReg"
            is_x_pack = var == "Prop_X_HBM"
            p = JointPlan(
                graph_name=fg.name,
                node_states=nodes,
                carriers={
                    0: CarrierSpec(
                        0,
                        "PrepackHBM" if is_x_pack else "RingSMEM",
                        "stop2_prepack_hbm" if is_x_pack else "stop1c_g2s",
                        slots,
                        "shared.dyn",
                        sync,
                        common_swizzle=(3, 3, 3),
                    ),
                    1: CarrierSpec(
                        1,
                        "RegDirect" if is_dir else ("PrepackHBM" if var == "Prop_G_HBM" else "RingSMEM"),
                        "stop1c_g2s" if is_x_pack else stop_pt,
                        1 if is_dir else slots,
                        "local.fragment" if is_dir else "shared.dyn",
                        "none" if is_dir else sync,
                        common_swizzle=(0, 0, 0) if is_dir else (3, 3, 3),
                    ),
                    2: CarrierSpec(2, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none"),
                    3: CarrierSpec(3, "RingSMEM", "stop1c_g2s", slots, "shared.dyn", sync, common_swizzle=(3, 3, 3)),
                },
                num_warps=8,
                topology="single_wg",
                pipeline_stages=stg,
                base_regs_per_thread=120,
                plan_tag=f"{var}|s{stg}",
            )
            rep = verifier.verify(fg, p)
            self.assertTrue(rep.is_legal)
            vps.append(VerifiedPlan(p, rep))
            plan_variant[p.fingerprint()] = var

        def live_h100_eval(plan: JointPlan, rep) -> EvalOutcome:
            var = plan_variant[plan.fingerprint()]
            art = backend.compile_gated_gemm_from_plan(plan, M=M, N=N, K=K, variant=var)
            ledger = gate.evaluate_one(
                PtxasCompileItem(
                    plan_id=plan.plan_tag,
                    cuda_source=art.cuda_source,
                    num_warps=plan.num_warps,
                    dyn_smem_bytes=rep.total_smem_bytes,
                    est_cta_per_sm=rep.est_cta_per_sm,
                    use_tilelang_includes=True,
                )
            )
            if not ledger.compile_ok:
                return EvalOutcome(False, None, ledger, ledger.reject_reason)

            inputs = (X, G_packed, W) if var == "Prop_G_HBM" else ((X_packed, G, W) if var == "Prop_X_HBM" else (X, G, W))
            out_y = art.kernel(*inputs)
            torch.cuda.synchronize()
            if not torch.allclose(out_y.float(), ref_y.float(), atol=5e-2, rtol=5e-2):
                return EvalOutcome(False, None, ledger, "Numerical mismatch")

            # Warmup + CUDA Event timing
            for _ in range(5):
                art.kernel(*inputs)
            torch.cuda.synchronize()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            iters = 20
            start_ev.record()
            for _ in range(iters):
                art.kernel(*inputs)
            end_ev.record()
            torch.cuda.synchronize()
            lat_us = (start_ev.elapsed_time(end_ev) * 1000.0) / iters
            return EvalOutcome(ok=True, latency_us=lat_us, ledger=ledger)

        tuner = GrayBoxJointTuner()
        res = tuner.tune(
            fg,
            vps,
            live_h100_eval,
            budget=5,
            init_batch_size=2,
            prune_initial_pool=False,
        )
        self.assertEqual(res.ok_evals, 5)
        self.assertEqual(res.fail_evals, 0)
        self.assertIsNotNone(res.best_plan)
        self.assertGreater(res.best_latency_us, 0.0)
        self.assertEqual(len(res.calibrated_weights), 5)


if __name__ == "__main__":
    unittest.main()

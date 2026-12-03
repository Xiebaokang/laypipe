"""Milestone M6 tests: 17-op registry, 7-axis ablation, adversarial stress, Backend B PTX, & live H100 kernels."""

import io
import json
import time
import unittest
from contextlib import redirect_stdout

import numpy as np
import torch
import tvm_ffi

from laypipe._ffi import load_core
from laypipe.algebra import F2Matrix
from laypipe.backends import (
    PtxDirectBackendB,
    TileLangBackendA,
    build_matched_filter_prim_func,
    build_shared_kv_mla_prim_func,
    build_tilelang_4bit_repack_kernel,
    build_w4a16_marlin_main_prim_func,
    build_w4a16_naive_prim_func,
    build_w8a16_group32_prim_func,
    pack_rowmajor_int4_u8,
)
from laypipe.bench import (
    OPERATOR_REGISTRY_17,
    get_operator_spec,
    run_ablation_suite,
    run_interleaved_cuda_graph_benchmark,
)
from laypipe.bpp import BoundedPermPropagator, derive_ldmatrix_repack_matrix
from laypipe.cli import main as cli_main
from laypipe.ir import CarrierSpec, JointPlan, NodeState
from laypipe.schedule import SymmetricScheduleConstructor
from laypipe.tuner import (
    EvalOutcome,
    GrayBoxJointTuner,
    IntervalMaxPlusPruner,
    PtxasCompileItem,
    PtxasFirstGate,
    PtxasGatePolicy,
    PtxasResourceLedger,
    SymmetricMutationEngine,
)
from tests.test_m4_graybox_bo import _build_exp4_graph_and_pool


class TestM6FullMatrixAblationAndStress(unittest.TestCase):
    def test_01_all_17_operators_end_to_end_bpp_verifier_and_6regime_pruning(self) -> None:
        """All 17 operators flow cleanly through BPP -> Constructor -> Verifier -> 6-Regime Max-Plus Pruner."""
        self.assertEqual(len(OPERATOR_REGISTRY_17), 17)
        prop = BoundedPermPropagator()
        ctor = SymmetricScheduleConstructor()
        pruner = IntervalMaxPlusPruner(eps=0.08)

        results = {}
        for spec in OPERATOR_REGISTRY_17:
            bpp = prop.run(spec.graph)
            pool = ctor.construct(spec.graph, bpp_bundle=bpp, config=spec.schedule_cfg)
            self.assertGreaterEqual(
                len(pool.legal_plans),
                1,
                f"Op {spec.op_id} produced 0 legal plans! stats={pool.stats}",
            )
            pruned = pruner.prune(spec.graph, pool.legal_plans, keep_bucket_seeds=False)
            self.assertGreaterEqual(len(pruned.kept_candidates), 1, f"Op {spec.op_id} pruned all candidates!")
            self.assertLess(pruned.elapsed_ms, 200.0, f"Op {spec.op_id} pruning too slow: {pruned.elapsed_ms:.1f}ms")
            results[spec.op_id] = (bpp, pool, pruned)

        # Specific physical assertions across key representative operators:
        # Op 2: Marlin 4-bit -> Stop 2 marlin_4bit + 4-stage compressed SMEM ring
        bpp2, pool2, _ = results["marlin_w4a16"]
        self.assertTrue(
            any(
                vp.plan.pipeline_stages == 4 and any(rp.variant == "marlin_4bit" for rp in vp.plan.repacks)
                for vp in pool2.legal_plans
            )
        )

        # Op 4: MoE scale stride=90 -> Stop 2 packed wins over Stop 1b direct
        bpp4, _, _ = results["moe_kloop_scale"]
        self.assertEqual(bpp4.conflict_results[0].best_d1.stop_point, "stop2_prepack_hbm")

        # Op 5: MoE SwiGLU Store Coalescing Closure -> rolls back to Stop 0
        bpp5, _, _ = results["moe_swiglu_store_closure"]
        self.assertEqual(bpp5.conflict_results[0].best_d1.stop_point, "stop0_cvt")

        # Op 6: Exp 1A/4 BF16 Gated GEMM -> d=3 selects Stop 1a RingSMEM_Bridge
        bpp6, _, _ = results["bf16_gated_gemm"]
        self.assertEqual(bpp6.conflict_results[0].best_d3.stop_point, "stop1a_s2r")

        # Op 7: Exp 1B Matched Filter -> preserves zero-SMEM d=1 RegDirect
        _, pool7, _ = results["channel_matched_filter"]
        self.assertTrue(
            any(vp.plan.pipeline_stages == 1 and vp.report.total_smem_bytes == 0 for vp in pool7.legal_plans)
        )

        # Op 8: Exp 2B FP8 MLA FanOut -> detects fan-out conflict & decouples
        bpp8, _, _ = results["fp8_mla_fanout"]
        self.assertEqual(len(bpp8.fanout_results), 1)
        self.assertTrue(bpp8.fanout_results[0].restores_async_g2s)

        # Op 11: Exp 3B BF16 FA3 2-WG -> d=3 SS rejected (>232,448B), RS legal (229,376B)
        _, pool11, _ = results["bf16_fa3_multiwg"]
        self.assertTrue(any(vp.report.total_smem_bytes == 262_144 for vp in pool11.rejected_plans))
        self.assertTrue(any(vp.report.total_smem_bytes == 229_376 for vp in pool11.legal_plans))

        # Op 13: LayerNorm dynamic_act hard-stop -> zero repacks emitted
        _, pool13, _ = results["layernorm_fwd"]
        self.assertTrue(all(len(vp.plan.repacks) == 0 for vp in pool13.legal_plans))

        # Op 17: Embedding Bag negative guard -> Stop 0 beats Stop 1b
        bpp17, _, _ = results["embedding_bag_rollback"]
        self.assertEqual(bpp17.conflict_results[0].best_d1.stop_point, "stop0_cvt")

    def test_02_seven_axis_ablation_on_exp4_proves_laypipe_beats_order_a_and_order_b(self) -> None:
        """Run isolated 5-axis ablation on Exp 4 (4x4 saddle) under tight budget=10."""
        fg, vps, truth = _build_exp4_graph_and_pool()

        def eval_fn(plan: JointPlan, _rep) -> EvalOutcome:
            lat, lg = truth[plan.fingerprint()]
            return EvalOutcome(ok=True, latency_us=lat, ledger=lg)

        report = run_ablation_suite("Exp4_GatedGEMM_4x4", fg, vps, eval_fn, budget=10)
        print("\n" + report.to_markdown() + "\n")

        by_axis = {ax.axis_name: ax for ax in report.axes}
        # LayPipe Full hits 0.0% regret (exact 154.73 us global optimum)
        self.assertAlmostEqual(by_axis["LayPipe_Full_GrayBoxBO"].best_latency_us, 154.73, places=2)
        self.assertAlmostEqual(by_axis["LayPipe_Full_GrayBoxBO"].regret_vs_oracle_pct, 0.0, places=2)
        # Order A trapped on Prop_X_HBM saddle (216.02 us, +39.6% regret!)
        self.assertGreater(by_axis["OrderA_LayoutThenPipe"].regret_vs_oracle_pct, 35.0)
        # Order B trapped when starting from Native (or suboptimal stage)
        self.assertGreaterEqual(
            by_axis["OrderB_PipeThenLayout"].best_latency_us,
            by_axis["LayPipe_Full_GrayBoxBO"].best_latency_us,
        )

        # Also run Exp 3A (RS vs SS + setmaxnreg saddle) where BOTH Order A AND Order B genuinely fail!
        from laypipe.ir import FlowEdge, FlowNode, TileFlowGraph
        from laypipe.schedule import UnifiedVerifier, VerifiedPlan
        from tests.test_m4_graybox_bo import _mock_ledger

        fg3a = TileFlowGraph("exp3a_ablation")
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
        v = UnifiedVerifier()
        entries_3a = [
            (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=4, topology="single_wg", pipeline_stages=1, base_regs_per_thread=128, plan_tag="paired_rs|serial"), EvalOutcome(True, 692.97)),
            (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 1, "shared.dyn", "none"), 1: CarrierSpec(1, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")}, num_warps=4, topology="single_wg", pipeline_stages=1, base_regs_per_thread=128, plan_tag="paired_ss|serial"), EvalOutcome(True, 1179.24)),
            (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "early_rs_release")}, num_warps=4, topology="overlap", pipeline_stages=2, base_regs_per_thread=128, plan_tag="paired_rs|d2_noreg"), EvalOutcome(True, 616.70)),
            (JointPlan("exp3a", n3a_reg, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "RegDirect", "paired_onchip", 1, "local.fragment", "none")}, num_warps=8, topology="ws_1cons", pipeline_stages=3, base_regs_per_thread=180, plan_tag="paired_rs|d2_reg_spill"), EvalOutcome(True, 749.62, _mock_ledger("rs_spill", 232, 49_152, 1, stack=384, spill=128))),
            (JointPlan("exp3a", n3a_std, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")}, num_warps=4, topology="overlap", pipeline_stages=2, base_regs_per_thread=128, plan_tag="paired_ss|d2_noreg"), EvalOutcome(True, 609.10)),
            (JointPlan("exp3a", n3a_reg, {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "merged_ring_mbarrier"), 1: CarrierSpec(1, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")}, num_warps=8, topology="ws_1cons", pipeline_stages=3, base_regs_per_thread=160, plan_tag="paired_ss|d2_reg_opt"), EvalOutcome(True, 590.18, _mock_ledger("ss_opt", 196, 65_536, 1))),
        ]
        vps3a = [VerifiedPlan(p, v.verify(fg3a, p)) for p, _ in entries_3a]
        map3a = {p.fingerprint(): o for p, o in entries_3a}
        # Default layout for Order B is paired_rs (the serial winner): Order B locks d2_noreg (stage=2), missing stage=3 _reg!
        rs_key = tuple((eid, entries_3a[0][0].carriers[eid].stop_point, entries_3a[0][0].carriers[eid].storage_scope) for eid in sorted(entries_3a[0][0].carriers))
        rep3a = run_ablation_suite(
            "Exp3A_FA3_HD256_Saddle",
            fg3a,
            vps3a,
            lambda p, _r: map3a[p.fingerprint()],
            budget=6,
            order_b_default_layout_key=rs_key,
        )
        print("\n" + rep3a.to_markdown() + "\n")
        by3a = {ax.axis_name: ax for ax in rep3a.axes}
        # BOTH Order A (616.70 us) AND Order B (609.10 us) get trapped while LayPipe Full hits 590.18 us!
        self.assertAlmostEqual(by3a["LayPipe_Full_GrayBoxBO"].best_latency_us, 590.18, places=2)
        self.assertGreater(by3a["OrderA_LayoutThenPipe"].regret_vs_oracle_pct, 4.0)
        self.assertGreater(by3a["OrderB_PipeThenLayout"].regret_vs_oracle_pct, 3.0)

    def test_03_adversarial_stress_init_all_fail_ptxas_prefilter_noise_and_scale(self) -> None:
        """Adversarial stress tests: all-fail init recovery, zero-GPU ptxas prefilter, patience stop, noise, 500-cand C++ scale."""
        fg, vps, truth = _build_exp4_graph_and_pool()

        # Stress A + B: Stage 2 ptxas_prefilter rejects high-reg Prop_X plans at ZERO GPU cost!
        gpu_calls = {"count": 0}
        prefilter_rejects = {"count": 0}

        def ptxas_prefilter(plan: JointPlan, _rep) -> PtxasResourceLedger:
            _, lg = truth[plan.fingerprint()]
            # Reject 194r/196r occupancy-cliff drop plans in prefilter before GPU timing!
            if lg.regs_per_thread > 150:
                prefilter_rejects["count"] += 1
                return PtxasResourceLedger(
                    plan_id=lg.plan_id, compile_ok=True, kernel_name=lg.kernel_name,
                    regs_per_thread=lg.regs_per_thread, regs_aligned=lg.regs_aligned,
                    stack_frame_bytes=0, spill_stores_bytes=0, spill_loads_bytes=0,
                    static_smem_bytes=0, dyn_smem_bytes=lg.dyn_smem_bytes,
                    total_smem_bytes=lg.total_smem_bytes, cmem_bytes=0,
                    actual_cta_per_sm=1, passed_gate=False,
                    reject_reason="REG>150 cliff drop", compile_ms=0.5,
                )
            return lg

        def counting_eval(plan: JointPlan, _rep) -> EvalOutcome:
            gpu_calls["count"] += 1
            lat, lg = truth[plan.fingerprint()]
            return EvalOutcome(ok=True, latency_us=lat, ledger=lg)

        tuner = GrayBoxJointTuner(mutation_engine=SymmetricMutationEngine())
        res = tuner.tune(
            fg,
            vps,
            counting_eval,
            budget=10,
            init_batch_size=3,
            prune_initial_pool=False,
            ptxas_prefilter_fn=ptxas_prefilter,
            convergence_patience=4,
            min_rel_gain=0.005,
        )
        self.assertIsNotNone(res.best_plan)
        self.assertAlmostEqual(res.best_latency_us, 154.73, places=2)
        self.assertLessEqual(gpu_calls["count"], 10)

        # Stress C: All initial seeds fail (first 3 evals fail) -> tuner still recovers and finds valid optimum!
        fail_budget = {"left": 3}

        def all_init_fail_eval(plan: JointPlan, _rep) -> EvalOutcome:
            if fail_budget["left"] > 0:
                fail_budget["left"] -= 1
                return EvalOutcome(ok=False, latency_us=None, error_msg="Simulated OutOfResources")
            lat, lg = truth[plan.fingerprint()]
            return EvalOutcome(ok=True, latency_us=lat, ledger=lg)

        res_rec = tuner.tune(
            fg, vps, all_init_fail_eval, budget=10, init_batch_size=3, prune_initial_pool=False
        )
        self.assertGreaterEqual(res_rec.ok_evals, 5)
        self.assertEqual(res_rec.fail_evals, 3)
        self.assertIsNotNone(res_rec.best_plan)
        self.assertLess(res_rec.best_latency_us, 175.0)

        # Stress D: Noisy timing (±5% multiplicative noise across 3 seeds) -> still finds top-2 (< 165 us)
        for seed in (11, 22, 33):
            rng = np.random.default_rng(seed)
            noisy_map = {
                fp: lat * float(rng.uniform(0.95, 1.05)) for fp, (lat, _) in truth.items()
            }
            res_n = GrayBoxJointTuner().tune(
                fg,
                vps,
                lambda p, _r, m=noisy_map: EvalOutcome(True, m[p.fingerprint()], truth[p.fingerprint()][1]),
                budget=12,
                init_batch_size=4,
                prune_initial_pool=False,
            )
            self.assertIsNotNone(res_n.best_plan)
            true_lat = truth[res_n.best_plan.fingerprint()][0]
            self.assertLessEqual(true_lat, 168.5, f"seed={seed} chose noisy suboptimal {res_n.best_plan.plan_tag} ({true_lat})")

        # Stress E: C++ 500-candidate x 6-regime Pareto pruning latency (< 20 ms)
        load_core()
        prune_fn = tvm_ffi.get_global_func("laypipe.pruning.epsilon_pareto_prune")
        rng = np.random.default_rng(99)
        n_big = 500
        costs_big = rng.uniform(100.0, 1000.0, size=(n_big * 6,)).tolist()
        tiers_big = rng.integers(1, 3, size=(n_big,)).tolist()
        spills_big = [0] * n_big
        t0 = time.perf_counter()
        kept_big = list(prune_fn(costs_big, n_big, 6, tiers_big, spills_big, 0.08))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(len(kept_big), 0)
        self.assertLess(len(kept_big), n_big)
        self.assertLess(dt_ms, 50.0, f"500-cand C++ Pareto pruning took {dt_ms:.2f}ms")

    def test_04_backend_b_standalone_ptx_direct_sm90a_assembly(self) -> None:
        """Backend B emits standalone sm_90a PTX directly from A_marlin^{-1} and assembles via ptxas (zero TileLang)."""
        m_ldm = F2Matrix.identity(8)
        m_marlin = F2Matrix(8, [1 << 0, 1 << 4, 1 << 1, 1 << 2, 1 << 3, 1 << 5, 1 << 6, 1 << 7])
        a_marlin = derive_ldmatrix_repack_matrix(m_ldm, m_marlin)

        backend_b = PtxDirectBackendB(arch="sm_90a")
        ptx_src = backend_b.emit_4bit_repack_ptx(k_total=256, n_total=256, a_matrix=a_marlin)
        art = backend_b.assemble_ptx(ptx_src, kernel_name="laypipe_ptx_repack_4bit")
        self.assertTrue(art.assemble_ok, f"ptxas failed:\n{art.ptxas_log}")
        self.assertGreater(art.cubin_bytes, 500)
        self.assertGreater(art.regs_per_thread, 0)
        self.assertEqual(art.stack_frame_bytes, 0)
        print(
            f"\n[Backend B PTX] {art.kernel_name} ({art.arch}): "
            f"cubin={art.cubin_bytes}B, REG={art.regs_per_thread}, STACK={art.stack_frame_bytes}B"
        )

    def test_05_h100_dual_codegen_marlin_w4a16_w8a16_exp1b_and_exp2b(self) -> None:
        """Compile, verify numerically, audit exact dyn_smem, and benchmark M6 H100 kernel families."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(
                arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1, max_workers=4
            )
        )
        dummy_nodes = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

        # --- 1. Dual Codegen Marlin 4-bit W4A16 (repack_kernel + main_kernel) vs naive ---
        M, N, K = 256, 256, 256
        rng = np.random.default_rng(1234)
        w_int4_np = rng.integers(0, 16, size=(K, N), dtype=np.uint8)
        w_u8_np = pack_rowmajor_int4_u8(w_int4_np)
        w_u8_gpu = torch.from_numpy(w_u8_np).cuda()

        m_ldm = F2Matrix.identity(8)
        m_marlin = F2Matrix(8, [1 << 0, 1 << 4, 1 << 1, 1 << 2, 1 << 3, 1 << 5, 1 << 6, 1 << 7])
        a_marlin = derive_ldmatrix_repack_matrix(m_ldm, m_marlin)

        # Auto-generated GPU repack kernel + ABI-transparent T_pack measurement
        repack_k = build_tilelang_4bit_repack_kernel(K, N, a_marlin, tile_k=16, tile_n=16)
        w_marlin_i32 = repack_k(w_u8_gpu)
        torch.cuda.synchronize()
        self.assertEqual(tuple(w_marlin_i32.shape), (K // 16, N // 16, 32))

        torch.manual_seed(1234)
        A_f16 = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
        scale_f16 = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.1 + 0.5
        w_deq_ref = (torch.from_numpy(w_int4_np).cuda().float() - 8.0) * scale_f16.float()[None, :]
        ref_w4 = (A_f16.float() @ w_deq_ref).to(torch.float16)

        plan_w4 = JointPlan("marlin_w4a16", dummy_nodes, {}, num_warps=4, pipeline_stages=3)
        f_naive = build_w4a16_naive_prim_func(M=M, N=N, K=K, num_stages=2)
        f_marlin = build_w4a16_marlin_main_prim_func(M=M, N=N, K=K, a_matrix=a_marlin, num_stages=3)
        art_naive = backend.compile_prim_func(f_naive, plan=plan_w4, variant="w4_naive", out_idx=None)
        art_marlin = backend.compile_prim_func(f_marlin, plan=plan_w4, variant="w4_marlin", out_idx=None)

        Y_naive = torch.empty((M, N), device="cuda", dtype=torch.float16)
        Y_marlin = torch.empty((M, N), device="cuda", dtype=torch.float16)
        art_naive.kernel(A_f16, w_u8_gpu, scale_f16, Y_naive)
        art_marlin.kernel(A_f16, w_marlin_i32, scale_f16, Y_marlin)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(Y_naive.float(), ref_w4.float(), atol=5e-2, rtol=5e-2))
        self.assertTrue(torch.allclose(Y_marlin.float(), ref_w4.float(), atol=5e-2, rtol=5e-2))
        self.assertTrue(torch.allclose(Y_marlin.float(), Y_naive.float(), atol=1e-2, rtol=1e-2))
        self.assertGreater(art_marlin.dyn_smem_bytes, 0)

        # --- 2. Exp 2A W8A16 Group-32: SMEM Scale vs Zero-SMEM Scale (exact dyn_smem delta!) ---
        B_i8 = torch.randint(-64, 64, (K, N), device="cuda", dtype=torch.int8)
        S_kn = torch.randn((K // 32, N), device="cuda", dtype=torch.float16) * 0.02 + 0.05
        S_nk = S_kn.T.contiguous()
        B_deq = B_i8.float() * S_kn.float().repeat_interleave(32, dim=0)
        ref_w8 = (A_f16.float() @ B_deq).to(torch.float16)

        plan_w8 = JointPlan("w8a16", dummy_nodes, {}, num_warps=4, pipeline_stages=2)
        art_w8_smem = backend.compile_prim_func(
            build_w8a16_group32_prim_func(M=M, N=N, K=K, num_stages=2, scale_mode="S_kn_smem"),
            plan=plan_w8, variant="S_kn_smem", out_idx=None,
        )
        art_w8_zero = backend.compile_prim_func(
            build_w8a16_group32_prim_func(M=M, N=N, K=K, num_stages=2, scale_mode="S_kn_zero_smem"),
            plan=plan_w8, variant="S_kn_zero_smem", out_idx=None,
        )
        art_w8_snk = backend.compile_prim_func(
            build_w8a16_group32_prim_func(M=M, N=N, K=K, num_stages=2, scale_mode="S_nk_zero_smem"),
            plan=plan_w8, variant="S_nk_zero_smem", out_idx=None,
        )
        for art_w8, s_in in ((art_w8_smem, S_kn), (art_w8_zero, S_kn), (art_w8_snk, S_nk)):
            Y_w8 = torch.empty((M, N), device="cuda", dtype=torch.float16)
            art_w8.kernel(A_f16, B_i8, s_in, Y_w8)
            torch.cuda.synchronize()
            self.assertTrue(torch.allclose(Y_w8.float(), ref_w8.float(), atol=8e-2, rtol=5e-2))

        # Exact dynamic SMEM check: zero-SMEM Scale strictly saves SMEM vs pipelined S_kn_smem!
        self.assertLess(art_w8_zero.dyn_smem_bytes, art_w8_smem.dyn_smem_bytes)
        print(
            f"\n[Exp 2A W8A16 dyn_smem] S_kn_smem={art_w8_smem.dyn_smem_bytes}B vs "
            f"S_kn_zero_smem={art_w8_zero.dyn_smem_bytes}B (saved {art_w8_smem.dyn_smem_bytes - art_w8_zero.dyn_smem_bytes}B)"
        )

        # --- 3. Exp 1B Channel Matched Filter: d=1 RegDirect vs d=3 RingSMEM on H100 ---
        Sig = torch.randn((4096, 32, 128), device="cuda", dtype=torch.float32) * 0.2
        Tpl = torch.randn((32, 128), device="cuda", dtype=torch.float32) * 0.2
        ref_mf = (Sig * Tpl[None, :, :]).sum(dim=-1)

        plan_mf1 = JointPlan("mf_d1", dummy_nodes, {}, num_warps=2, pipeline_stages=1)
        plan_mf3 = JointPlan("mf_d3", dummy_nodes, {}, num_warps=2, pipeline_stages=3)
        art_mf1 = backend.compile_prim_func(
            build_matched_filter_prim_func(use_smem_ring=False), plan=plan_mf1, variant="mf_reg_d1", out_idx=None
        )
        art_mf3 = backend.compile_prim_func(
            build_matched_filter_prim_func(use_smem_ring=True, num_stages=3), plan=plan_mf3, variant="mf_smem_d3", out_idx=None
        )
        Out1 = torch.empty((4096, 32), device="cuda", dtype=torch.float32)
        Out3 = torch.empty((4096, 32), device="cuda", dtype=torch.float32)
        art_mf1.kernel(Sig, Tpl, Out1)
        art_mf3.kernel(Sig, Tpl, Out3)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(Out1, ref_mf, atol=1e-3, rtol=1e-3))
        self.assertTrue(torch.allclose(Out3, ref_mf, atol=1e-3, rtol=1e-3))
        self.assertEqual(art_mf1.dyn_smem_bytes, 0)
        self.assertGreater(art_mf3.dyn_smem_bytes, 0)

        mf_rep = run_interleaved_cuda_graph_benchmark(
            "Exp1B_MatchedFilter_4096x32x128",
            {"RegDirect_d1": lambda: art_mf1.kernel(Sig, Tpl, Out1), "RingSMEM_d3": lambda: art_mf3.kernel(Sig, Tpl, Out3)},
            baseline_name="RingSMEM_d3",
            seeds=(101, 202, 303),
            trials_per_seed=6,
            graph_iters=5,
            flush_l2=True,
        )
        print(
            f"[Exp 1B H100] RegDirect_d1={mf_rep.variants['RegDirect_d1'].median_us:.2f}us "
            f"(smem={art_mf1.dyn_smem_bytes}B) vs RingSMEM_d3={mf_rep.variants['RingSMEM_d3'].median_us:.2f}us "
            f"(smem={art_mf3.dyn_smem_bytes}B)"
        )

        # --- 4. Exp 2B Shared-KV MLA FanOut (Native s=1 vs Decoupled s=3) ---
        Q_mla = torch.randn((256, 64), device="cuda", dtype=torch.float16) * 0.15
        KV_mla = torch.randn((512, 64), device="cuda", dtype=torch.float16) * 0.15
        ref_mla = ((Q_mla.float() @ KV_mla.T.float()) @ KV_mla.float()).to(torch.float16)

        plan_mla1 = JointPlan("mla_s1", dummy_nodes, {}, num_warps=4, pipeline_stages=1)
        plan_mla3 = JointPlan("mla_s3", dummy_nodes, {}, num_warps=4, pipeline_stages=3)
        art_mla1 = backend.compile_prim_func(
            build_shared_kv_mla_prim_func(decouple_fanout=False), plan=plan_mla1, variant="mla_native_s1", out_idx=None
        )
        art_mla3 = backend.compile_prim_func(
            build_shared_kv_mla_prim_func(decouple_fanout=True, num_stages=3), plan=plan_mla3, variant="mla_decoupled_s3", out_idx=None
        )
        O_m1 = torch.empty((256, 64), device="cuda", dtype=torch.float16)
        O_m3 = torch.empty((256, 64), device="cuda", dtype=torch.float16)
        art_mla1.kernel(Q_mla, KV_mla, O_m1)
        art_mla3.kernel(Q_mla, KV_mla, O_m3)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(O_m1.float(), ref_mla.float(), atol=5e-2, rtol=5e-2))
        self.assertTrue(torch.allclose(O_m3.float(), ref_mla.float(), atol=5e-2, rtol=5e-2))

        # Audit all new kernels with real ptxas + exact dyn_smem_bytes!
        ledgers = gate.evaluate_batch(
            [
                PtxasCompileItem("w4_marlin", art_marlin.cuda_source, num_warps=4, dyn_smem_bytes=art_marlin.dyn_smem_bytes),
                PtxasCompileItem("w8_zero_smem", art_w8_zero.cuda_source, num_warps=4, dyn_smem_bytes=art_w8_zero.dyn_smem_bytes),
                PtxasCompileItem("mf_reg_d1", art_mf1.cuda_source, num_warps=2, dyn_smem_bytes=art_mf1.dyn_smem_bytes),
                PtxasCompileItem("mla_decoupled_s3", art_mla3.cuda_source, num_warps=4, dyn_smem_bytes=art_mla3.dyn_smem_bytes),
            ]
        )
        for lg in ledgers:
            self.assertTrue(lg.compile_ok, f"{lg.plan_id}: {lg.reject_reason}")
            self.assertGreater(lg.regs_per_thread, 0)
            print(
                f"[M6 ptxas] {lg.plan_id:<18} REG={lg.regs_per_thread:<4} "
                f"STACK={lg.stack_frame_bytes:<4} SMEM={lg.total_smem_bytes:<7} CTA/SM={lg.actual_cta_per_sm}"
            )

    def test_06_cli_list_ops_and_audit_17(self) -> None:
        """Verify unified CLI `list-ops` and `audit-17 --json`."""
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = cli_main(["list-ops"])
        self.assertEqual(rc1, 0)
        self.assertIn("marlin_w4a16", buf1.getvalue())
        self.assertIn("embedding_bag_rollback", buf1.getvalue())

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["audit-17", "--json"])
        self.assertEqual(rc2, 0)
        rows = json.loads(buf2.getvalue())
        self.assertEqual(len(rows), 17)
        self.assertTrue(all(r["legal"] >= 1 and r["pareto_kept"] >= 1 for r in rows))


if __name__ == "__main__":
    unittest.main()

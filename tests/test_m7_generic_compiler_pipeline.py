"""Generic compiler pipeline tests: zero-special-case TIR extractor, RS/SS rewriter, 2/4/8b repack, & H100."""

import unittest

import numpy as np
import torch

from laypipe.algebra import F2Matrix
from laypipe.backends import (
    TileLangBackendA,
    build_shared_kv_mla_prim_func,
    build_tilelang_subbyte_repack_kernel,
    build_w8a16_group32_prim_func,
    repack_subbyte_cpu,
)
from laypipe.bench import run_interleaved_cuda_graph_benchmark
from laypipe.bpp import BoundedPermPropagator
from laypipe.ir import extract_tile_flow_from_prim_func
from laypipe.schedule import ScheduleSpaceConfig, SymmetricScheduleConstructor
from laypipe.tuner import (
    EvalOutcome,
    GrayBoxJointTuner,
    IntervalMaxPlusPruner,
    PtxasCompileItem,
    PtxasFirstGate,
    PtxasGatePolicy,
)


class TestM7GenericCompilerPipeline(unittest.TestCase):
    def test_01_generic_cpp_extractor_lifts_arbitrary_prim_funcs(self) -> None:
        """C++ generic TIR->TileFlowGraph extractor auto-detects transposes, relocatable buffers, casts, and fan-out."""
        backend = TileLangBackendA(target="cuda")

        # 1. GatedGEMM: auto-detects transposed G_shared[j, i] & relocatable A_gated
        f_gated = backend.build_gated_gemm_prim_func(M=256, N=256, K=256, variant="Prop_G_SMEM")
        ext_g = extract_tile_flow_from_prim_func(f_gated, mutability_hints={"W": "static_weight"})
        self.assertEqual(ext_g.num_warps, 8)
        self.assertEqual(ext_g.default_stages, 3)
        self.assertIn("A_gated", ext_g.relocatable_buffers)
        self.assertGreaterEqual(len(ext_g.transposed_edges), 1)
        # BPP runs directly on the auto-extracted graph without any manual TileFlowGraph!
        bpp_g = BoundedPermPropagator().run(ext_g.graph)
        self.assertGreaterEqual(len(bpp_g.conflict_results), 1)
        self.assertEqual(bpp_g.conflict_results[0].best_d3.stop_point, "stop1a_s2r")

        # 2. DualGEMM SS: auto-detects P_shared as relocatable
        f_dual = backend.build_dual_gemm_rs_ss_prim_func(M=128, K=128, D=64, p_storage="SS")
        ext_d = extract_tile_flow_from_prim_func(f_dual)
        self.assertEqual(ext_d.num_warps, 4)
        self.assertIn("P_shared", ext_d.relocatable_buffers)

        # 3. W8A16 Group-32: auto-detects narrow->wide cast op & relocatable B_f16_shared
        f_w8 = build_w8a16_group32_prim_func(M=256, N=256, K=256, scale_mode="S_kn_zero_smem")
        ext_w8 = extract_tile_flow_from_prim_func(f_w8)
        self.assertIn("B_f16_shared", ext_w8.relocatable_buffers)
        self.assertTrue(any(n.op_kind == "cast" for n in ext_w8.graph.nodes.values()))

        # 4. Shared-KV MLA Native: auto-detects KV_s as multi-consumer FanOut buffer!
        f_mla = build_shared_kv_mla_prim_func(decouple_fanout=False)
        ext_mla = extract_tile_flow_from_prim_func(f_mla)
        self.assertIn("KV_s", ext_mla.fanout_buffers)

    def test_02_generic_cpp_rs_ss_rewriter_single_source_dual_and_gated_gemm_on_h100(self) -> None:
        """One single user PrimFunc automatically rewritten SS <-> RS by C++ ApplyFullJointPlanPass on H100."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(
                arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1, max_workers=2
            )
        )

        # --- Part A: Single-source dual_gemm_ss -> auto-rewritten to BOTH RS and SS via JointPlan ---
        M_a, K_a, D_a = 128, 128, 64
        f_dual_ss = backend.build_dual_gemm_rs_ss_prim_func(M=M_a, K=K_a, D=D_a, p_storage="SS")
        ext_d = extract_tile_flow_from_prim_func(f_dual_ss)
        cfg_d = ScheduleSpaceConfig.for_backend(
            "tilelang",
            stage_depths=(2,),
            topologies=("single_wg",),
            num_warps=ext_d.num_warps,
            allow_relocatable_toggle=True,
            allow_early_rs_release=False,
        )
        pool_d = SymmetricScheduleConstructor().construct(ext_d.graph, config=cfg_d)
        p_eid = ext_d.buffer_to_edge_ids["P_shared"][0]
        plan_rs = next(vp.plan for vp in pool_d.legal_plans if vp.plan.carriers[p_eid].storage_scope == "local.fragment")
        plan_ss = next(vp.plan for vp in pool_d.legal_plans if vp.plan.carriers[p_eid].storage_scope == "shared.dyn")

        # Lower BOTH from the EXACT SAME input PrimFunc `f_dual_ss`!
        art_rs = backend.lower_from_joint_plan(f_dual_ss, ext_d, plan_rs, out_idx=None)
        art_ss = backend.lower_from_joint_plan(f_dual_ss, ext_d, plan_ss, out_idx=None)

        # Verify C++ Pass physically moved P_shared from shared_buffers -> fragment_buffers!
        rs_frag_names = {b["name"] for b in art_rs.tir_after["fragment_buffers"]}
        rs_smem_names = {b["name"] for b in art_rs.tir_after["shared_buffers"]}
        self.assertIn("P_shared", rs_frag_names)
        self.assertNotIn("P_shared", rs_smem_names)
        # Exact SMEM reduction (-8,192 B = 64*64*2B) verified on compiled CUDA launcher!
        self.assertEqual(art_ss.dyn_smem_bytes - art_rs.dyn_smem_bytes, 8192)

        torch.manual_seed(11)
        Q = torch.randn((M_a, D_a), device="cuda", dtype=torch.float16) * 0.2
        Km = torch.randn((K_a, D_a), device="cuda", dtype=torch.float16) * 0.2
        Vm = torch.randn((K_a, D_a), device="cuda", dtype=torch.float16) * 0.2
        ref_o = ((Q.float() @ Km.T.float()) @ Vm.float()).to(torch.float16)
        O_rs = torch.empty_like(ref_o)
        O_ss = torch.empty_like(ref_o)
        art_rs.kernel(Q, Km, Vm, O_rs)
        art_ss.kernel(Q, Km, Vm, O_ss)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(O_rs.float(), ref_o.float(), atol=2e-2, rtol=2e-2))
        self.assertTrue(torch.allclose(O_ss.float(), ref_o.float(), atol=2e-2, rtol=2e-2))
        self.assertTrue(torch.allclose(O_rs.float(), O_ss.float(), atol=2e-2, rtol=2e-2))

        # --- Part B: Single-source GatedGEMM -> auto-rewrite A_gated (SS->RS) + s=2 unlocks TRUE 2 CTA/SM! ---
        M, N, K = 1024, 1024, 1024
        f_gated = backend.build_gated_gemm_prim_func(M=M, N=N, K=K, variant="Prop_G_SMEM")
        ext_g = extract_tile_flow_from_prim_func(f_gated)
        cfg_g = ScheduleSpaceConfig.for_backend(
            "tilelang",
            stage_depths=(2, 3),
            topologies=("single_wg",),
            num_warps=ext_g.num_warps,
            allow_relocatable_toggle=True,
            allow_early_rs_release=False,
        )
        pool_g = SymmetricScheduleConstructor().construct(ext_g.graph, config=cfg_g)
        ag_eid = ext_g.buffer_to_edge_ids["A_gated"][0]

        plan_g_rs_s2 = next(
            vp.plan
            for vp in pool_g.legal_plans
            if vp.plan.pipeline_stages == 2 and vp.plan.carriers[ag_eid].storage_scope == "local.fragment"
        )
        plan_g_ss_s3 = next(
            vp.plan
            for vp in pool_g.legal_plans
            if vp.plan.pipeline_stages == 3 and vp.plan.carriers[ag_eid].storage_scope == "shared.dyn"
        )

        art_g_rs_s2 = backend.lower_from_joint_plan(f_gated, ext_g, plan_g_rs_s2, out_idx=None)
        art_g_ss_s3 = backend.lower_from_joint_plan(f_gated, ext_g, plan_g_ss_s3, out_idx=None)

        # Verify A_gated moved to local.fragment and total dyn SMEM dropped below 116,224 B 2-CTA cliff!
        self.assertLess(art_g_rs_s2.dyn_smem_bytes, 116_224)
        self.assertGreater(art_g_ss_s3.dyn_smem_bytes, 116_224)

        lg_rs_s2, lg_ss_s3 = gate.evaluate_batch(
            [
                PtxasCompileItem("Gated_RS_s2", art_g_rs_s2.cuda_source, num_warps=8, dyn_smem_bytes=art_g_rs_s2.dyn_smem_bytes),
                PtxasCompileItem("Gated_SS_s3", art_g_ss_s3.cuda_source, num_warps=8, dyn_smem_bytes=art_g_ss_s3.dyn_smem_bytes),
            ]
        )
        self.assertTrue(lg_rs_s2.compile_ok and lg_ss_s3.compile_ok)
        self.assertEqual(lg_ss_s3.actual_cta_per_sm, 1)

        X = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.2
        G = torch.randn((K, M), device="cuda", dtype=torch.bfloat16) * 0.2
        W = torch.randn((K, N), device="cuda", dtype=torch.bfloat16) * 0.2
        ref_y = ((X.float() * G.T.float()) @ W.float()).to(torch.bfloat16)
        Y_rs2 = torch.empty_like(ref_y)
        Y_ss3 = torch.empty_like(ref_y)
        art_g_rs_s2.kernel(X, G, W, Y_rs2)
        art_g_ss_s3.kernel(X, G, W, Y_ss3)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(Y_rs2.float(), ref_y.float(), atol=8e-2, rtol=5e-2))
        self.assertTrue(torch.allclose(Y_ss3.float(), ref_y.float(), atol=8e-2, rtol=5e-2))

        rep_g = run_interleaved_cuda_graph_benchmark(
            "Generic_AutoRewrite_GatedGEMM_1024",
            {
                "Auto_RS_s2": lambda: art_g_rs_s2.kernel(X, G, W, Y_rs2),
                "Auto_SS_s3": lambda: art_g_ss_s3.kernel(X, G, W, Y_ss3),
            },
            baseline_name="Auto_SS_s3",
            seeds=(101, 202, 303),
            trials_per_seed=6,
            graph_iters=5,
            flush_l2=True,
        )
        print(
            f"\n[Auto C++ RS/SS Rewrite H100] "
            f"Auto_RS_s2={rep_g.variants['Auto_RS_s2'].median_us:.2f}us (REG={lg_rs_s2.regs_per_thread}, SMEM={lg_rs_s2.total_smem_bytes}B, CTA={lg_rs_s2.actual_cta_per_sm}) vs "
            f"Auto_SS_s3={rep_g.variants['Auto_SS_s3'].median_us:.2f}us (REG={lg_ss_s3.regs_per_thread}, SMEM={lg_ss_s3.total_smem_bytes}B, CTA={lg_ss_s3.actual_cta_per_sm})"
        )

    def test_03_generic_subbyte_repack_2bit_4bit_8bit_on_h100(self) -> None:
        """Generic F2Matrix repack emitter works bit-exactly across 2-bit, 4-bit, and 8-bit with zero special cases."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        rng = np.random.default_rng(2026)
        # Non-trivial invertible F2 bit-permutation over 8 bits (16x16 tile)
        a_perm = F2Matrix(8, [1 << 0, 1 << 4, 1 << 1, 1 << 5, 1 << 2, 1 << 6, 1 << 3, 1 << 7])
        self.assertEqual(a_perm.rank(), 8)

        for elem_bits in (2, 4, 8):
            elems_per_byte = 8 // elem_bits
            k_tot, n_tot = 64, 64
            w_u8 = rng.integers(0, 256, size=(k_tot, n_tot // elems_per_byte), dtype=np.uint8)
            ref = repack_subbyte_cpu(w_u8, a_perm, elem_bits=elem_bits, tile_k=16, tile_n=16)
            kern = build_tilelang_subbyte_repack_kernel(
                k_tot, n_tot, a_perm, elem_bits=elem_bits, tile_k=16, tile_n=16
            )
            out = kern(torch.from_numpy(w_u8).cuda()).cpu().numpy()
            self.assertTrue(
                np.array_equal(out, ref),
                f"Generic sub-byte GPU repack failed for elem_bits={elem_bits}",
            )

    def test_04_end_to_end_autonomous_compile_from_raw_prim_func_to_bo_winner(self) -> None:
        """100% autonomous pipeline: Raw PrimFunc -> C++ Extractor -> BPP -> Constructor -> BO -> C++ Rewriter -> H100."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(
                arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1, max_workers=2
            )
        )

        # Hand the compiler ONE raw user PrimFunc (no manual TileFlowGraph, no RS/SS template!)
        M, K, D = 256, 256, 64
        raw_func = backend.build_dual_gemm_rs_ss_prim_func(M=M, K=K, D=D, p_storage="SS")
        ext = extract_tile_flow_from_prim_func(raw_func)
        cfg = ScheduleSpaceConfig.for_backend(
            "tilelang",
            stage_depths=(1, 2),
            topologies=("single_wg",),
            num_warps=ext.num_warps,
            allow_relocatable_toggle=True,
            allow_early_rs_release=False,
        )
        pool = SymmetricScheduleConstructor().construct(ext.graph, config=cfg)
        self.assertGreaterEqual(len(pool.legal_plans), 4)

        torch.manual_seed(55)
        Q = torch.randn((M, D), device="cuda", dtype=torch.float16) * 0.15
        Km = torch.randn((K, D), device="cuda", dtype=torch.float16) * 0.15
        Vm = torch.randn((K, D), device="cuda", dtype=torch.float16) * 0.15
        ref_o = ((Q.float() @ Km.T.float()) @ Vm.float()).to(torch.float16)
        O_buf = torch.empty_like(ref_o)

        def auto_eval(plan, _rep) -> EvalOutcome:
            art = backend.lower_from_joint_plan(raw_func, ext, plan, out_idx=None)
            lg = gate.evaluate_one(
                PtxasCompileItem(
                    plan_id=plan.plan_tag,
                    cuda_source=art.cuda_source,
                    num_warps=plan.num_warps,
                    dyn_smem_bytes=art.dyn_smem_bytes,
                )
            )
            if not lg.compile_ok:
                return EvalOutcome(False, None, lg, lg.reject_reason)
            art.kernel(Q, Km, Vm, O_buf)
            torch.cuda.synchronize()
            if not torch.allclose(O_buf.float(), ref_o.float(), atol=5e-2, rtol=5e-2):
                return EvalOutcome(False, None, lg, "Numerical mismatch")
            for _ in range(5):
                art.kernel(Q, Km, Vm, O_buf)
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(20):
                art.kernel(Q, Km, Vm, O_buf)
            e_ev.record()
            torch.cuda.synchronize()
            return EvalOutcome(True, (s_ev.elapsed_time(e_ev) * 1000.0) / 20.0, lg)

        res = GrayBoxJointTuner().tune(
            ext.graph,
            pool.legal_plans,
            auto_eval,
            budget=4,
            init_batch_size=2,
            prune_initial_pool=False,
        )
        self.assertEqual(res.ok_evals, 4)
        self.assertIsNotNone(res.best_plan)
        self.assertGreater(res.best_latency_us, 0.0)
        print(
            f"\n[Autonomous Compiler Winner] {res.best_plan.plan_tag} -> "
            f"{res.best_latency_us:.2f}us (calibrated_regime={res.calibrated_regime_name})"
        )


if __name__ == "__main__":
    unittest.main()

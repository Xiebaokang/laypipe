"""M8 Tests: Generic C++ Algebraic GEMM Duality Pass, Sub-Byte RS WGMMA, Coalesced Exp 1B, and Cross-Framework H100 Verification."""

import unittest

import numpy as np
import tilelang.language as T
import torch

from laypipe.algebra import F2Matrix
from laypipe.backends import (
    TileLangBackendA,
    build_subbyte_linear_prim_func,
    build_tilelang_4bit_repack_kernel,
    build_w4a16_marlin_main_prim_func,
    pack_rowmajor_int4_u8,
)
from laypipe.bench import (
    bench_cross_exp1b_matched_filter_ctb,
    bench_cross_fp16_dual_gemm,
    bench_cross_w4a16_linear,
)
from laypipe.bpp import derive_ldmatrix_repack_matrix
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func
from laypipe.schedule import ScheduleSpaceConfig, SymmetricScheduleConstructor
from laypipe.tuner import (
    EvalOutcome,
    GrayBoxJointTuner,
    PtxasCompileItem,
    PtxasFirstGate,
    PtxasGatePolicy,
)


def _build_w8_fused_epilogue(M: int = 256, N: int = 256, K: int = 256, BM: int = 64, BN: int = 128, BK: int = 64):
    @T.prim_func
    def w8_fused_epi(
        A: T.Tensor((M, K), "float16"),
        Bq: T.Tensor((K, N), "int8"),
        Sc: T.Tensor((K // 32, N), "float16"),
        Bias: T.Tensor((N,), "float16"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float16")
            Bq_s = T.alloc_shared((BK, BN), "int8")
            Bf_s = T.alloc_shared((BK, BN), "float16")
            C_loc = T.alloc_fragment((BM, BN), "float32")
            T.clear(C_loc)
            for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(A[by * BM, ko * BK], A_s)
                T.copy(Bq[ko * BK, bx * BN], Bq_s)
                for k, n in T.Parallel(BK, BN):
                    Bf_s[k, n] = T.cast(Bq_s[k, n], "float16") * Sc[(ko * BK + k) // 32, bx * BN + n]
                T.gemm(A_s, Bf_s, C_loc)
            for m, n in T.Parallel(BM, BN):
                v = C_loc[m, n] + T.cast(Bias[bx * BN + n], "float32")
                C[by * BM + m, bx * BN + n] = T.cast(T.max(v, T.float32(0.0)), "float16")

    return w8_fused_epi


class TestM8DualityAndCrossFramework(unittest.TestCase):
    def test_01_cpp_gemm_duality_2bit_4bit_8bit_and_decode_m32(self) -> None:
        """Generic C++ Algebraic GEMM Duality Pass upgrades vanilla SS sub-byte kernels -> Hopper wgmma_rs."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        torch.manual_seed(101)
        backend = TileLangBackendA(target="cuda")
        dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

        cases = [
            (2, 256, 256, 256, 128, 128, 64),
            (4, 256, 256, 256, 128, 128, 64),
            (8, 256, 256, 256, 128, 128, 64),
            (4, 32, 256, 256, 32, 128, 64),  # Small-batch LLM decode (BM=32 < 64): unlocks Hopper WGMMA!
        ]
        for elem_bits, M, N, K, BM, BN, BK in cases:
            pack = 8 // elem_bits
            zp = float(1 << (elem_bits - 1))
            A = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.2
            Wq = torch.randint(0, 1 << elem_bits, (N, K), device="cuda", dtype=torch.uint8)
            Wp = torch.zeros((N, K // pack), device="cuda", dtype=torch.uint8)
            for p in range(pack):
                Wp |= Wq[:, p::pack] << (p * elem_bits)
            Sc = torch.rand((N, K // 32), device="cuda", dtype=torch.float16) * 0.08 + 0.04
            W_deq = (Wq.to(torch.float16) - zp) * Sc.repeat_interleave(32, dim=1)
            ref = (A.float() @ W_deq.T.float()).to(torch.float16)

            raw_ss = build_subbyte_linear_prim_func(
                M=M, N=N, K=K, elem_bits=elem_bits, block_M=BM, block_N=BN, block_K=BK, num_stages=2
            )
            ext = extract_tile_flow_from_prim_func(raw_ss)
            self.assertIn("Wf_s", ext.relocatable_buffers)
            wf_eid = ext.buffer_to_edge_ids["Wf_s"][0]

            plan_ss = JointPlan(
                f"w{elem_bits}_m{M}_ss",
                dummy,
                {wf_eid: CarrierSpec(wf_eid, "RingSMEM", "none", 2, "shared.dyn", "none")},
                num_warps=4,
                pipeline_stages=2,
            )
            plan_rs = JointPlan(
                f"w{elem_bits}_m{M}_rs",
                dummy,
                {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
                num_warps=4,
                pipeline_stages=2,
            )
            art_ss = backend.lower_from_joint_plan(raw_ss, ext, plan_ss, out_idx=None)
            art_rs = backend.lower_from_joint_plan(raw_ss, ext, plan_rs, out_idx=None)

            self.assertFalse(art_ss.tir_after.get("gemm_duality_applied", False))
            self.assertTrue(art_rs.tir_after.get("gemm_duality_applied", False))
            self.assertIn("wgmma_rs", art_rs.cuda_source.lower())
            self.assertNotIn("mma_sync", art_rs.cuda_source.lower())
            # Zero dequant SMEM buffer saves >= 16 KB at same stage depth!
            self.assertLess(art_rs.dyn_smem_bytes, art_ss.dyn_smem_bytes)

            C_out = torch.empty_like(ref)
            art_rs.kernel(A, Wp, Sc, C_out)
            torch.cuda.synchronize()
            rel_err = float(((C_out - ref).abs() / ref.abs().clamp_min(1.0)).max().item())
            self.assertLess(rel_err, 0.02, f"Dual-RS mismatch for elem_bits={elem_bits}, M={M}: rel={rel_err}")

    def test_02_cpp_duality_fused_epilogue_and_marlin_zero_dequant_smem(self) -> None:
        """Verify C++ duality handles fused T.Parallel epilogue AND upgrades Marlin main_kernel to zero-dequant-SMEM RS."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        torch.manual_seed(202)
        backend = TileLangBackendA(target="cuda")
        dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

        # Part A: Fused Bias + ReLU epilogue on non-square BM=64, BN=128
        M, N, K = 256, 256, 256
        A = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.2
        Bq = torch.randint(-8, 7, (K, N), device="cuda", dtype=torch.int8)
        Sc = torch.rand((K // 32, N), device="cuda", dtype=torch.float16) * 0.1 + 0.05
        Bias = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.4
        ref_fused = torch.relu(
            (A.float() @ (Bq.to(torch.float16) * Sc.repeat_interleave(32, dim=0)).float()) + Bias.float()
        ).to(torch.float16)

        raw_fused = _build_w8_fused_epilogue(M=M, N=N, K=K, BM=64, BN=128, BK=64)
        ext_f = extract_tile_flow_from_prim_func(raw_fused)
        bf_eid = ext_f.buffer_to_edge_ids["Bf_s"][0]
        plan_f_rs = JointPlan(
            "fused_rs",
            dummy,
            {bf_eid: CarrierSpec(bf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4,
            pipeline_stages=2,
        )
        art_f = backend.lower_from_joint_plan(raw_fused, ext_f, plan_f_rs, out_idx=None)
        self.assertTrue(art_f.tir_after.get("gemm_duality_applied", False))
        self.assertIn("wgmma_rs", art_f.cuda_source.lower())
        C_f = torch.empty_like(ref_fused)
        art_f.kernel(A, Bq, Sc, Bias, C_f)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(C_f.float(), ref_fused.float(), atol=5e-2, rtol=3e-2))

        # Part B: Upgrade existing Marlin 4-bit Dual-Codegen main_kernel to zero-dequant-SMEM Hopper wgmma_rs!
        rng = np.random.default_rng(88)
        m_ldm = F2Matrix.identity(8)
        m_marlin = F2Matrix(8, [1 << 0, 1 << 4, 1 << 1, 1 << 2, 1 << 3, 1 << 5, 1 << 6, 1 << 7])
        a_marlin = derive_ldmatrix_repack_matrix(m_ldm, m_marlin)
        w4_np = rng.integers(0, 16, size=(256, 256), dtype=np.uint8)
        w4_packed = build_tilelang_4bit_repack_kernel(256, 256, a_marlin, tile_k=16, tile_n=16)(
            torch.from_numpy(pack_rowmajor_int4_u8(w4_np)).cuda()
        )
        S_m = torch.rand((256,), device="cuda", dtype=torch.float16) * 0.1 + 0.05
        ref_m = (A.float() @ ((torch.from_numpy(w4_np).cuda().float() - 8.0) * S_m.float()[None, :])).to(torch.float16)

        raw_marlin = build_w4a16_marlin_main_prim_func(
            M=256, N=256, K=256, a_matrix=a_marlin, block_M=64, block_N=64, block_K=64, num_stages=2
        )
        ext_m = extract_tile_flow_from_prim_func(raw_marlin)
        self.assertIn("W_f16_shared", ext_m.relocatable_buffers)
        wf_m_eid = ext_m.buffer_to_edge_ids["W_f16_shared"][0]
        plan_m_ss = JointPlan(
            "marlin_ss", dummy, {wf_m_eid: CarrierSpec(wf_m_eid, "RingSMEM", "none", 2, "shared.dyn", "none")},
            num_warps=4, pipeline_stages=2
        )
        plan_m_rs = JointPlan(
            "marlin_rs", dummy, {wf_m_eid: CarrierSpec(wf_m_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4, pipeline_stages=2
        )
        art_m_ss = backend.lower_from_joint_plan(raw_marlin, ext_m, plan_m_ss, out_idx=None)
        art_m_rs = backend.lower_from_joint_plan(raw_marlin, ext_m, plan_m_rs, out_idx=None)
        self.assertTrue(art_m_rs.tir_after.get("gemm_duality_applied", False))
        self.assertIn("wgmma_rs", art_m_rs.cuda_source.lower())
        self.assertLess(art_m_rs.dyn_smem_bytes, art_m_ss.dyn_smem_bytes)
        Y_m = torch.empty_like(ref_m)
        art_m_rs.kernel(A, w4_packed, S_m, Y_m)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(Y_m.float(), ref_m.float(), atol=5e-2, rtol=3e-2))

    def test_03_autonomous_bo_discovers_dual_rs_on_w4a16_decode(self) -> None:
        """100% autonomous pipeline: Raw SS W4A16 Decode -> Extractor -> Constructor -> GrayBox BO -> Dual-RS winner."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        torch.manual_seed(303)
        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(
                arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1, max_workers=2
            )
        )
        M, N, K = 32, 1024, 1024
        A = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.25
        Wq = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.uint8)
        Wp = (Wq[:, 0::2] | (Wq[:, 1::2] << 4)).contiguous()
        Sc = torch.rand((N, K // 32), device="cuda", dtype=torch.float16) * 0.1 + 0.05
        ref = (A.float() @ ((Wq.to(torch.float16) - 8.0) * Sc.repeat_interleave(32, dim=1)).T.float()).to(torch.float16)
        C_buf = torch.empty_like(ref)

        raw_ss = build_subbyte_linear_prim_func(
            M=M, N=N, K=K, elem_bits=4, block_M=32, block_N=128, block_K=64, num_stages=2
        )
        ext = extract_tile_flow_from_prim_func(raw_ss)
        wf_eid = ext.buffer_to_edge_ids["Wf_s"][0]
        cfg = ScheduleSpaceConfig.for_backend(
            "tilelang",
            stage_depths=(2, 3),
            topologies=("single_wg",),
            num_warps=ext.num_warps,
            allow_relocatable_toggle=True,
            allow_early_rs_release=False,
        )
        pool = SymmetricScheduleConstructor().construct(ext.graph, config=cfg)

        def eval_fn(plan, _rep) -> EvalOutcome:
            art = backend.lower_from_joint_plan(raw_ss, ext, plan, out_idx=None)
            lg = gate.evaluate_one(
                PtxasCompileItem(plan.plan_tag, art.cuda_source, num_warps=plan.num_warps, dyn_smem_bytes=art.dyn_smem_bytes)
            )
            if not lg.compile_ok:
                return EvalOutcome(False, None, lg, lg.reject_reason)
            art.kernel(A, Wp, Sc, C_buf)
            torch.cuda.synchronize()
            if not torch.allclose(C_buf.float(), ref.float(), atol=5e-2, rtol=3e-2):
                return EvalOutcome(False, None, lg, "numerical_mismatch")
            for _ in range(5):
                art.kernel(A, Wp, Sc, C_buf)
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            for _ in range(25):
                art.kernel(A, Wp, Sc, C_buf)
            ev1.record()
            torch.cuda.synchronize()
            return EvalOutcome(True, ev0.elapsed_time(ev1) * 1000.0 / 25.0, lg)

        res = GrayBoxJointTuner().tune(
            ext.graph,
            pool.legal_plans,
            eval_fn,
            budget=6,
            init_batch_size=4,
            prune_initial_pool=False,
        )
        self.assertIsNotNone(res.best_plan)
        assert res.best_plan is not None
        # Autonomous BO must discover the local.fragment Dual-RS Hopper WGMMA winner!
        self.assertEqual(res.best_plan.carriers[wf_eid].storage_scope, "local.fragment")
        self.assertLess(res.best_latency_us, 25.0)
        print(
            f"\n[Autonomous W4A16 Decode Winner] {res.best_plan.plan_tag} -> "
            f"{res.best_latency_us:.2f}us (regime={res.calibrated_regime_name})"
        )

    def test_04_coalesced_exp1b_and_cross_framework_95ci(self) -> None:
        """Verify coalesced Exp 1B RegDirect beats RingSMEM AND LayPipe beats Native TileLang & Triton with 95% CI."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        res_exp1b = bench_cross_exp1b_matched_filter_ctb(
            B=2048, C=32, T_len=128, flush_l2=False, trials_per_seed=5, graph_iters=8
        )
        sp_reg = res_exp1b.report.paired_vs_baseline["LayPipe_RegDirect_d1"]
        self.assertEqual(res_exp1b.extra_metrics["reg_direct_dyn_smem_bytes"], 0)
        self.assertTrue(
            sp_reg.significant_faster,
            f"Expected RegDirect d=1 to beat RingSMEM d=3 on coalesced CTB, got {sp_reg}",
        )

        res_dec = bench_cross_w4a16_linear(
            M=32, N=1024, K=1024, block_M=32, block_N=128, block_K=64,
            label="W4A16_Decode_M32_Test", trials_per_seed=5, graph_iters=5
        )
        sp_dec = res_dec.report.paired_vs_baseline["LayPipe_Auto_DualRS_d3"]
        self.assertGreater(sp_dec.ratio_ci95_low, 1.8)
        if "Triton_3.7_W4A16" in res_dec.report.variants:
            self.assertLess(
                res_dec.report.variants["LayPipe_Auto_DualRS_d3"].ci95_high_us,
                res_dec.report.variants["Triton_3.7_W4A16"].ci95_low_us,
            )

        res_dual = bench_cross_fp16_dual_gemm(M=256, K=256, D=64, trials_per_seed=5, graph_iters=8)
        sp_dual = res_dual.report.paired_vs_baseline["LayPipe_Auto_RS_d2"]
        self.assertTrue(sp_dual.significant_faster)
        self.assertEqual(res_dual.extra_metrics["smem_saved_bytes"], 8192)


if __name__ == "__main__":
    unittest.main()

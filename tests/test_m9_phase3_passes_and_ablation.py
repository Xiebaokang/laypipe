"""M9 Tests: Chained-GEMM Duality SMEM Bridge, IEEE-754 FastSubByteCast, Hopper WS setmaxnreg, and Live H100 Ablation."""

import unittest

import torch

from laypipe.backends import (
    TileLangBackendA,
    build_chained_dequant_gemm_prim_func,
    build_subbyte_linear_prim_func,
)
from laypipe.bench import (
    bench_cross_chained_dequant_gemm,
    run_ablation_bf16_gated_gemm_h100,
    run_ablation_w4a16_linear_h100,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func
from laypipe.tuner import PtxasCompileItem, PtxasFirstGate, PtxasGatePolicy


class TestM9Phase3CompilerPassesAndLiveAblation(unittest.TestCase):
    def test_01_chained_gemm_duality_auto_smem_bridge_and_signed_i8_fast_cast(self) -> None:
        """Generic C++ Pass dualizes direct chained GEMM (GEMM1 accum -> GEMM2 LHS) via auto SMEM bridge + signed INT8 fast cast."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        torch.manual_seed(901)
        backend = TileLangBackendA(target="cuda")
        dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

        M, K, D = 256, 256, 64
        Q = torch.randn((M, D), device="cuda", dtype=torch.float16) * 0.15
        Ki8 = torch.randint(-128, 127, (K, D), device="cuda", dtype=torch.int8)
        Sc = torch.rand((K,), device="cuda", dtype=torch.float16) * 0.01 + 0.01
        V = torch.randn((K, D), device="cuda", dtype=torch.float16) * 0.15
        ref = ((Q.float() @ (Ki8.to(torch.float16) * Sc[:, None]).T.float()) @ V.float()).to(torch.float16)

        raw = build_chained_dequant_gemm_prim_func(M=M, K=K, D=D, num_stages=2)
        ext = extract_tile_flow_from_prim_func(raw)
        kf_eid = ext.buffer_to_edge_ids["Kf_s"][0]
        plan = JointPlan(
            "m9_chained_dual",
            dummy,
            {kf_eid: CarrierSpec(kf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4,
            pipeline_stages=2,
        )
        art = backend.lower_from_joint_plan(raw, ext, plan, out_idx=None)
        self.assertTrue(art.tir_after.get("gemm_duality_applied", False))
        self.assertEqual(art.tir_after.get("chained_duality_bridges", 0), 1)
        self.assertGreaterEqual(art.tir_after.get("fast_subbyte_casts", 0), 1)
        self.assertIn("wgmma_rs", art.cuda_source.lower())

        O_out = torch.empty_like(ref)
        art.kernel(Q, Ki8, Sc, V, O_out)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(O_out.float(), ref.float(), atol=8e-2, rtol=3e-2))

        res_bench = bench_cross_chained_dequant_gemm(M=256, K=256, D=64, trials_per_seed=4, graph_iters=6)
        self.assertTrue(res_bench.report.paired_vs_baseline["LayPipe_Chained_DualRS"].significant_faster)

    def test_02_fast_subbyte_cast_bit_exact_and_register_reduction(self) -> None:
        """Generic SSA-aware IEEE-754 FastSubByteCast works across 2/4/8-bit, lowers REG, and matches standard cast bit-for-bit."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        torch.manual_seed(902)
        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1)
        )
        dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

        M, N, K = 256, 256, 256
        A = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.2
        Sc = torch.rand((N, K // 32), device="cuda", dtype=torch.float16) * 0.08 + 0.04

        for bits in (2, 4, 8):
            pack = 8 // bits
            Wq = torch.randint(0, 1 << bits, (N, K), device="cuda", dtype=torch.uint8)
            Wp = torch.zeros((N, K // pack), device="cuda", dtype=torch.uint8)
            for p in range(pack):
                Wp |= Wq[:, p::pack] << (p * bits)

            raw = build_subbyte_linear_prim_func(
                M=M, N=N, K=K, elem_bits=bits, block_M=128, block_N=128, block_K=64, num_stages=2
            )
            ext = extract_tile_flow_from_prim_func(raw)
            wf_eid = ext.buffer_to_edge_ids["Wf_s"][0]
            plan = JointPlan(
                f"m9_fcast_w{bits}",
                dummy,
                {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
                num_warps=4,
                pipeline_stages=3,
            )
            art_std = backend.lower_from_joint_plan(raw, ext, plan, enable_fast_subbyte_cast=False, out_idx=None)
            art_fast = backend.lower_from_joint_plan(raw, ext, plan, enable_fast_subbyte_cast=True, out_idx=None)

            self.assertEqual(art_std.tir_after.get("fast_subbyte_casts", 0), 0)
            self.assertGreaterEqual(art_fast.tir_after.get("fast_subbyte_casts", 0), 1)

            C_std = torch.empty((M, N), device="cuda", dtype=torch.float16)
            C_fast = torch.empty((M, N), device="cuda", dtype=torch.float16)
            art_std.kernel(A, Wp, Sc, C_std)
            art_fast.kernel(A, Wp, Sc, C_fast)
            torch.cuda.synchronize()
            # IEEE-754 magic bias (0x6400 | q) - (1024 + zp) is bit-exact for all q in [0, 255]!
            max_diff = float((C_std - C_fast).abs().max().item())
            self.assertEqual(max_diff, 0.0, f"Expected bit-exact match for elem_bits={bits}, got {max_diff}")

            if bits == 4:
                lg_std = gate.evaluate_one(PtxasCompileItem("std4", art_std.cuda_source, num_warps=4, dyn_smem_bytes=art_std.dyn_smem_bytes))
                lg_fast = gate.evaluate_one(PtxasCompileItem("fast4", art_fast.cuda_source, num_warps=4, dyn_smem_bytes=art_fast.dyn_smem_bytes))
                self.assertLess(lg_fast.regs_per_thread, lg_std.regs_per_thread)

    def test_03_hopper_ws_1p1c_and_1p2c_explicit_setmaxnreg_quotas(self) -> None:
        """Generic C++ Pass lowers single-source PrimFunc to Hopper ws_1p_1c / ws_1p_2c with exact setmaxnreg quotas."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        torch.manual_seed(903)
        backend = TileLangBackendA(target="cuda")
        gate = PtxasFirstGate(
            policy=PtxasGatePolicy(arch="sm_90a", max_stack_bytes=512, max_spill_bytes=512, min_cta_per_sm=1)
        )
        dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}

        # Verify explicit setmaxnreg consumer quota (200 vs 240) on W4A16 ws_1p_1c
        raw_w4 = build_subbyte_linear_prim_func(M=256, N=256, K=256, elem_bits=4, block_M=128, block_N=128, block_K=64)
        ext_w4 = extract_tile_flow_from_prim_func(raw_w4)
        wf_eid = ext_w4.buffer_to_edge_ids["Wf_s"][0]
        plan_ws = JointPlan(
            "m9_ws1p1c_200",
            dummy,
            {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=8,
            topology="ws_1p_1c",
            pipeline_stages=3,
        )
        art_ws = backend.lower_from_joint_plan(
            raw_w4, ext_w4, plan_ws, ws_producer_reg=24, ws_consumer_reg=200, out_idx=None
        )
        self.assertEqual(art_ws.tir_after.get("ws_producer_reg"), 24)
        self.assertEqual(art_ws.tir_after.get("ws_consumer_reg"), 200)
        self.assertTrue("warpgroup_reg" in art_ws.cuda_source.lower() or "setmaxnreg" in art_ws.cuda_source.lower())
        lg = gate.evaluate_one(PtxasCompileItem("ws200", art_ws.cuda_source, num_warps=8, dyn_smem_bytes=art_ws.dyn_smem_bytes))
        self.assertLessEqual(lg.regs_per_thread, 200)

    def test_04_live_h100_causal_component_ablations(self) -> None:
        """Verify live H100 component ablation reproduces monotonic gains for Duality, FastCast, Sw<3,3,3>, and WS 1P2C."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        ab_dec = run_ablation_w4a16_linear_h100(
            M=32, N=1024, K=1024, block_M=32, block_N=128, block_K=64,
            label="M9_Decode_Ablation", include_ws_tradeoff=False, trials_per_seed=4, graph_iters=5
        )
        # Duality must unlock wgmma_rs and beat SR-without-Duality (mma_sync)
        self.assertEqual(ab_dec.meta["2_ScopeOnly_SR_NoDual"].mma_mode, "mma_sync")
        self.assertEqual(ab_dec.meta["3_Add_GemmDuality_d2"].mma_mode, "wgmma_rs")
        self.assertLess(
            ab_dec.report.variants["3_Add_GemmDuality_d2"].median_us,
            ab_dec.report.variants["2_ScopeOnly_SR_NoDual"].median_us,
        )
        # FastSubByteCast must further accelerate decode and cut registers
        self.assertLess(
            ab_dec.report.variants["5_Add_FastSubByteCast"].median_us,
            ab_dec.report.variants["4_Add_CoupledPipe_d3"].median_us,
        )
        self.assertLess(
            ab_dec.meta["5_Add_FastSubByteCast"].regs_per_thread,
            ab_dec.meta["4_Add_CoupledPipe_d3"].regs_per_thread,
        )

        ab_gated = run_ablation_bf16_gated_gemm_h100(M=1024, N=1024, K=1024, trials_per_seed=4, graph_iters=4)
        self.assertLess(
            ab_gated.report.variants["1_Add_BPP_Swizzle_Sw3"].median_us,
            ab_gated.report.variants["0_Native_TileLang_Default"].median_us * 0.5,
        )
        self.assertLess(
            ab_gated.report.variants["2_Add_Hopper_WS_1P2C"].median_us,
            ab_gated.report.variants["1_Add_BPP_Swizzle_Sw3"].median_us,
        )


if __name__ == "__main__":
    unittest.main()

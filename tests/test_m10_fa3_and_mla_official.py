"""M10 Tests: Official TileLang FA3 (FP16 D=128/256 & FP8 Rescue), Row-Width Swizzle Clamp, and Official FP8-KV MLA."""

import unittest

import tilelang
import torch
import torch.nn.functional as F

from laypipe.backends import TileLangBackendA
from laypipe.bench import (
    bench_fa3_fp16_h100,
    bench_fa3_fp8_h100,
    bench_official_mla_fp8kv_h100,
    build_fa3_fp8_prim_func,
    build_official_mla_fp8kv_prim_func,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func


class TestM10OfficialFA3AndMLA(unittest.TestCase):
    def test_01_official_mla_fanout_detection_and_h100_speedup(self) -> None:
        """Generic TIR extractor detects multi-consumer shared KV_shared fan-out (from cast), and LayPipe beats Official MLA."""
        raw_mla = build_official_mla_fp8kv_prim_func(batch=16, heads=128, seqlen_kv=1024, dim=512, pe_dim=64)
        ext = extract_tile_flow_from_prim_func(raw_mla)
        self.assertIn("KV_shared", ext.fanout_buffers)
        self.assertIn("S_shared", ext.relocatable_buffers)

        if not torch.cuda.is_available():
            return
        res = bench_official_mla_fp8kv_h100(batch=64, heads=128, seqlen_kv=1024, trials_per_seed=4, graph_iters=3)
        sp = res.report.paired_vs_baseline["LayPipe_Auto_MLA_Single2WG"]
        self.assertTrue(sp.significant_faster, f"Expected LayPipe to beat Official FP8-KV MLA, got {sp}")
        self.assertGreater(sp.ratio_median, 1.05)

    def test_02_fp8_fa3_row_width_swizzle_clamp_and_rs_crash_rescue(self) -> None:
        """C++ swizzle row-width clamp makes 64B-wide FP8 BN=64 legal, and generic RS->SS rescues crashing Native FP8 FA3."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        torch.manual_seed(1002)
        backend = TileLangBackendA(target="cuda")
        dummy = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}
        B, H, S, D = 2, 8, 512, 128
        Qf = (torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
        Kf = (torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
        Vf = (torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
        Vf_T = Vf.transpose(-1, -2).contiguous()
        ref = F.scaled_dot_product_attention(Qf.to(torch.float16), Kf.to(torch.float16), Vf.to(torch.float16))

        # 64-byte-wide FP8 tile (BN=64): requesting Sw<3,3,3> (128B) must automatically clamp to Sw<2,3,3> (64B)!
        raw_64 = build_fa3_fp8_prim_func(B, H, S, D, block_M=128, block_N=64, num_stages=2, threads=256)
        ext_64 = extract_tile_flow_from_prim_func(raw_64)
        asc_eid = ext_64.buffer_to_edge_ids["acc_s_cast"][0]
        plan_64 = JointPlan(
            "fp8_64b_clamp",
            dummy,
            {asc_eid: CarrierSpec(asc_eid, "RingSMEM", "none", 3, "shared.dyn", "none", common_swizzle=(3, 3, 3))},
            num_warps=12,
            topology="ws_1p_2c",
            pipeline_stages=3,
        )
        art_64 = backend.lower_from_joint_plan(
            raw_64, ext_64, plan_64, ws_producer_reg=24, ws_consumer_reg=240,
            extra_pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}, out_idx=None,
        )
        O_out = torch.empty((B, H, S, D), device="cuda", dtype=torch.float16)
        art_64.kernel(Qf, Kf, Vf_T, O_out)
        torch.cuda.synchronize()
        self.assertLess(float((O_out - ref).abs().max().item()), 0.05)

        # Full FP8 FA3 benchmark (S=2048 so BN=256 has >=8 pipeline tiles) verifies Native TileLang crashes
        # while LayPipe F2-RS unlocks Hopper FP8 wgmma_rs and beats BOTH SS fallback AND Triton 3.7.1 peak!
        res_fp8 = bench_fa3_fp8_h100(batch=4, heads=32, seq_len=2048, dim=128, trials_per_seed=4, graph_iters=3)
        self.assertIn("Native_TileLang_FP8_RS", res_fp8.crashed_variants)
        self.assertTrue(res_fp8.report.paired_vs_baseline["LayPipe_FP8_F2RS_128x128"].significant_faster)
        self.assertEqual(res_fp8.resources["LayPipe_FP8_F2RS_128x128"].spill_bytes, 0)
        self.assertEqual(res_fp8.resources["LayPipe_FP8_F2RS_128x256"].spill_bytes, 0)
        best_laypipe_us = min(
            res_fp8.report.variants["LayPipe_FP8_F2RS_128x128"].median_us,
            res_fp8.report.variants["LayPipe_FP8_F2RS_128x256"].median_us,
        )
        self.assertLess(
            best_laypipe_us,
            res_fp8.report.variants["LayPipe_FP8_SS_WS1P2C_d2"].median_us,
        )
        if "Triton_3.7_FP8_128x64" in res_fp8.report.variants:
            self.assertLess(
                best_laypipe_us,
                res_fp8.report.variants["Triton_3.7_FP8_128x64"].median_us,
            )

    def test_03_official_fp16_fa3_single_source_upgrade_beats_bshd_and_triton(self) -> None:
        """From slow Official bshd (1WG d=1) source, LayPipe auto-upgrades to RS+WS1P2C beating both bshd and Triton."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        res = bench_fa3_fp16_h100(batch=2, heads=16, seq_len=1024, dim=128, trials_per_seed=4, graph_iters=3)
        sp_vs_bshd = res.report.paired_vs_baseline["LayPipe_Auto_RS_WS1P2C"]
        self.assertGreater(sp_vs_bshd.ratio_median, 1.8)
        self.assertEqual(res.resources["LayPipe_Auto_RS_WS1P2C"].spill_bytes, 0)
        if "Triton_3.7_FA_FP16" in res.report.variants:
            self.assertLess(
                res.report.variants["LayPipe_Auto_RS_WS1P2C"].median_us,
                res.report.variants["Triton_3.7_FA_FP16"].median_us,
            )


if __name__ == "__main__":
    unittest.main()

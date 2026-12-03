"""M11 Tests: C++ Post-WS Async WGMMA, (BM, BN) Gray-Box BO Co-Search, Vectorized FastSubByteCast, and If/Else Branch SMEM Cloning."""

import io
import os
import subprocess
import sys
import unittest

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

from laypipe.backends import TileLangBackendA
from laypipe.bench.cross_framework_bench import build_subbyte_linear_prim_func
from laypipe.bench.fa3_bench import build_official_fa3_fp16_prim_func
from laypipe.ir import JointPlan, NodeState, extract_tile_flow_from_prim_func
from laypipe.schedule import ScheduleSpaceConfig
from laypipe.tuner import EvalOutcome, GrayBoxJointTuner


def build_heterogeneous_branch_gemm_prim_func():
    @T.prim_func
    def branch_hetero_gemm(
        A: T.Tensor((128, 128), "float16"),
        B: T.Tensor((128, 128), "float16"),
        Mode: T.Tensor((1,), "int32"),
        C: T.Tensor((128, 128), "float16"),
    ):
        with T.Kernel(2, 2, threads=128) as (bx, by):
            A_s = T.alloc_shared((64, 64), "float16")
            B_s = T.alloc_shared((64, 64), "float16")
            C_loc = T.alloc_fragment((64, 64), "float32")
            T.clear(C_loc)
            for k in T.Pipelined(2, num_stages=2):
                T.copy(A[by * 64, k * 64], A_s)
                T.copy(B[k * 64, bx * 64], B_s)
                if Mode[0] == 0:
                    T.gemm(A_s, B_s, C_loc, transpose_B=False)
                else:
                    T.gemm(A_s, B_s, C_loc, transpose_B=True)
            T.copy(C_loc, C[by * 64, bx * 64])

    return branch_hetero_gemm


class TestM11PostWSAsyncCoSearchAndFixes(unittest.TestCase):
    def test_01_cpp_post_ws_async_wgmma_beats_official_bhsd_and_supports_causal(self) -> None:
        """Generic C++ Post-WS Async WGMMA beats hand-tuned bhsd (non-causal) and safely guards causal N==1."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        backend = TileLangBackendA(target="cuda")
        pass_cfg = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
        B, H, S, D = 4, 32, 2048, 128
        torch.manual_seed(1101)
        Q = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
        K = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
        V = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16) * 0.5
        dummy = {0: NodeState(0, "wgmma", 0, 0)}

        # 1. Non-causal from slow Official bshd (1WG d=1) single-source
        ref_nc = F.scaled_dot_product_attention(Q, K, V, is_causal=False)
        raw_bshd = build_official_fa3_fp16_prim_func(B, H, S, D, block_M=128, block_N=128, num_stages=1, threads=128)
        ext_nc = extract_tile_flow_from_prim_func(raw_bshd)

        art_sync = backend.lower_from_joint_plan(
            raw_bshd, ext_nc,
            JointPlan("m11_nc_sync", dummy, {}, num_warps=12, topology="ws_2cons", pipeline_stages=2, post_ws_schedule="none"),
            ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=pass_cfg, out_idx=None,
        )
        art_async = backend.lower_from_joint_plan(
            raw_bshd, ext_nc,
            JointPlan("m11_nc_async", dummy, {}, num_warps=12, topology="ws_2cons", pipeline_stages=2, post_ws_schedule="async_wg"),
            ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=pass_cfg, out_idx=None,
        )
        self.assertTrue(art_async.tir_after.get("post_ws_zero_fill_folded", False))
        self.assertTrue(art_async.tir_after.get("post_ws_async_wgmma_applied", False))
        self.assertIn("warpgroup_wait<1>", art_async.cuda_source)

        def _time_us(ker):
            O = torch.empty_like(Q)
            ker(Q, K, V, O)
            torch.cuda.synchronize()
            self.assertLess(float((O - ref_nc).abs().max().item()), 0.01)
            for _ in range(8):
                ker(Q, K, V, O)
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            for _ in range(25):
                ker(Q, K, V, O)
            e.record()
            torch.cuda.synchronize()
            return (s.elapsed_time(e) / 25.0) * 1000.0

        us_sync = _time_us(art_sync.kernel)
        us_async = _time_us(art_async.kernel)
        self.assertLess(us_async, us_sync, f"Expected AsyncWG ({us_async:.1f}us) < Sync bhsd ({us_sync:.1f}us)")

        # 2. Causal FA3 (dynamic loop_range where bx==0 has N==1 -> tests dynamic if (N >= 2) guard!)
        ref_c = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        raw_c = build_official_fa3_fp16_prim_func(B, H, S, D, block_M=128, block_N=128, num_stages=2, threads=256, is_causal=True)
        ext_c = extract_tile_flow_from_prim_func(raw_c)
        art_ca = backend.lower_from_joint_plan(
            raw_c, ext_c,
            JointPlan("m11_c_async", dummy, {}, num_warps=12, topology="ws_2cons", pipeline_stages=2, post_ws_schedule="async_wg"),
            ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=pass_cfg, out_idx=None,
        )
        self.assertTrue(art_ca.tir_after.get("post_ws_async_wgmma_applied", False))
        Oc = torch.empty_like(Q)
        art_ca.kernel(Q, K, V, Oc)
        torch.cuda.synchronize()
        self.assertLess(float((Oc - ref_c).abs().max().item()), 0.01)

    def test_02_autonomous_tile_shape_and_async_wg_graybox_bo_cosearch(self) -> None:
        """GrayBoxJointTuner.co_search_tile_shapes co-searches (BM, BN) x Pipeline x AsyncWG on H100."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        backend = TileLangBackendA(target="cuda")
        pass_cfg = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
        B, H, S = 4, 32, 2048
        torch.manual_seed(1102)
        tuner = GrayBoxJointTuner()
        cfg = ScheduleSpaceConfig.for_backend(
            "tilelang",
            stage_depths=(2, 3),
            topologies=("ws_2cons",),
            ws_reg_profiles=((24, 240),),
            allow_relocatable_toggle=False,
            allow_early_rs_release=False,
            post_ws_schedules=("none", "async_wg"),
        )

        # D=256: UnifiedVerifier automatically rejects SMEM-overflowing (128, 128) at 0 compile cost,
        # and BO autonomously discovers (128, 64) | d2 | async_wg!
        D2 = 256
        Q2 = torch.randn((B, H, S, D2), device="cuda", dtype=torch.float16) * 0.5
        K2 = torch.randn((B, H, S, D2), device="cuda", dtype=torch.float16) * 0.5
        V2 = torch.randn((B, H, S, D2), device="cuda", dtype=torch.float16) * 0.5
        ref2 = F.scaled_dot_product_attention(Q2, K2, V2)

        def eval_d256(func, ext, plan, _rep):
            art = backend.lower_from_joint_plan(
                func, ext, plan, ws_producer_reg=24, ws_consumer_reg=240,
                extra_pass_configs=pass_cfg, out_idx=None,
            )
            O = torch.empty_like(Q2)
            art.kernel(Q2, K2, V2, O)
            torch.cuda.synchronize()
            if float((O - ref2).abs().max().item()) > 0.02:
                return EvalOutcome(ok=False, error_msg="accuracy")
            for _ in range(4):
                art.kernel(Q2, K2, V2, O)
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            for _ in range(12):
                art.kernel(Q2, K2, V2, O)
            e.record()
            torch.cuda.synchronize()
            return EvalOutcome(ok=True, latency_us=(s.elapsed_time(e) / 12.0) * 1000.0)

        res256 = tuner.co_search_tile_shapes(
            lambda ts: build_official_fa3_fp16_prim_func(B, H, S, D2, block_M=ts[0], block_N=ts[1], num_stages=1, threads=128),
            tile_shapes=[(128, 64), (128, 128)],
            base_config=cfg,
            eval_fn=eval_d256,
            budget=4,
            init_per_shape=1,
        )
        self.assertEqual(res256.per_shape_legal_counts[(128, 128)], 0)
        self.assertGreater(res256.per_shape_legal_counts[(128, 64)], 0)
        self.assertEqual(res256.best_tile_shape, (128, 64))
        self.assertEqual(res256.best_plan.post_ws_schedule, "async_wg")

    def test_03_fast_subbyte_cast_vectorized_zero_warnings_and_bit_exact(self) -> None:
        """Vectorized tirx.reinterpret emits packed half2 SIMD (tl::sub2/mul2) with zero vec=2 warnings and bit-exact 0.0 diff."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        # Run in a fresh subprocess with a unique shape so TileLang cache doesn't mask warnings
        probe_code = """
import torch
from laypipe.backends import TileLangBackendA
from laypipe.bench.cross_framework_bench import build_subbyte_linear_prim_func
from laypipe.ir import JointPlan, NodeState, extract_tile_flow_from_prim_func

raw = build_subbyte_linear_prim_func(M=256, N=128, K=128, elem_bits=4, block_M=64, block_N=64, block_K=64, num_stages=2)
ext = extract_tile_flow_from_prim_func(raw)
backend = TileLangBackendA(target='cuda')
plan = JointPlan('m11_vec_fcast', {0: NodeState(0, 'wgmma', 0, 0)}, {}, num_warps=4, topology='single_wg', pipeline_stages=2)
art_fast = backend.lower_from_joint_plan(raw, ext, plan, enable_fast_subbyte_cast=True, out_idx=None)
art_std = backend.lower_from_joint_plan(raw, ext, plan, enable_fast_subbyte_cast=False, out_idx=None)
assert 'tl::sub2' in art_fast.cuda_source, 'Expected packed half2 tl::sub2 SIMD!'
assert 'tl::mul2' in art_fast.cuda_source, 'Expected packed half2 tl::mul2 SIMD!'
torch.manual_seed(7)
A = torch.randn((256, 128), device='cuda', dtype=torch.float16) * 0.5
Wp = torch.randint(0, 256, (128, 64), device='cuda', dtype=torch.uint8)
Sc = torch.randn((128, 4), device='cuda', dtype=torch.float16) * 0.1
C_fast = torch.empty((256, 128), device='cuda', dtype=torch.float16)
C_std = torch.empty((256, 128), device='cuda', dtype=torch.float16)
art_fast.kernel(A, Wp, Sc, C_fast)
art_std.kernel(A, Wp, Sc, C_std)
torch.cuda.synchronize()
diff = float((C_fast - C_std).abs().max().item())
assert diff == 0.0, f'Expected bit-exact 0.0 diff, got {diff}'
print('VEC_FCAST_BIT_EXACT_OK')
"""
        env = dict(os.environ)
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        combined = proc.stdout + proc.stderr
        self.assertIn("VEC_FCAST_BIT_EXACT_OK", combined)
        self.assertNotIn("legalize_vectorized_loop.cc", combined)

    def test_04_cpp_heterogeneous_if_else_branch_smem_auto_clone_on_h100(self) -> None:
        """Generic C++ ApplyBranchSmemCloneToPrimFunc clones conflicting shared buffers across if/else on H100."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        raw = build_heterogeneous_branch_gemm_prim_func()
        ext = extract_tile_flow_from_prim_func(raw)
        backend = TileLangBackendA(target="cuda")
        plan = JointPlan(
            "m11_branch_clone",
            {0: NodeState(0, "wgmma", 0, 0)},
            {},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=2,
        )
        art = backend.lower_from_joint_plan(raw, ext, plan, out_idx=None)
        self.assertGreaterEqual(art.tir_after.get("branch_smem_clones", 0), 1)
        self.assertIn("B_s_branch_clone", art.cuda_source)

        torch.manual_seed(1104)
        A = torch.randn((128, 128), device="cuda", dtype=torch.float16) * 0.5
        B = torch.randn((128, 128), device="cuda", dtype=torch.float16) * 0.5

        # Mode 0: A @ B
        C0 = torch.empty((128, 128), device="cuda", dtype=torch.float16)
        art.kernel(A, B, torch.tensor([0], device="cuda", dtype=torch.int32), C0)
        torch.cuda.synchronize()
        self.assertLess(float((C0 - (A @ B)).abs().max().item()), 0.02)

        # Mode 1: blockwise A[:, k] @ B[k, :]^T
        C1 = torch.empty((128, 128), device="cuda", dtype=torch.float16)
        art.kernel(A, B, torch.tensor([1], device="cuda", dtype=torch.int32), C1)
        torch.cuda.synchronize()
        ref1 = torch.zeros_like(A)
        for by in range(2):
            for bx in range(2):
                acc = torch.zeros((64, 64), device="cuda", dtype=torch.float32)
                for k in range(2):
                    acc += A[by * 64 : (by + 1) * 64, k * 64 : (k + 1) * 64].float() @ B[
                        k * 64 : (k + 1) * 64, bx * 64 : (bx + 1) * 64
                    ].float().T
                ref1[by * 64 : (by + 1) * 64, bx * 64 : (bx + 1) * 64] = acc.half()
        self.assertLess(float((C1 - ref1).abs().max().item()), 0.02)


if __name__ == "__main__":
    unittest.main()

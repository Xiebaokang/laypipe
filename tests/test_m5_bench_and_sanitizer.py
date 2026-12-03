"""Milestone M5 tests: 3-seed CUDA Graph Bootstrap 95% CI benchmarks & real compute-sanitizer memcheck."""

import os
import tempfile
import unittest
from pathlib import Path

import torch

from laypipe.bench import (
    audit_python_script,
    bootstrap_median_ci,
    bootstrap_paired_ratio_ci,
    parse_sanitizer_output,
    run_dual_gemm_rs_ss_h100_suite,
    run_gated_gemm_h100_suite,
)


class TestM5BenchAndSanitizer(unittest.TestCase):
    def test_01_bootstrap_ci_and_sanitizer_parser(self) -> None:
        """Verify deterministic Bootstrap 95% CI math and compute-sanitizer output parsing."""
        base = [200.0, 202.0, 198.0, 201.0, 199.0, 203.0, 197.0, 200.5, 201.5, 199.5]
        fast = [100.0, 101.0, 99.0, 100.5, 99.5, 101.5, 98.5, 100.2, 100.8, 99.8]
        med, lo, hi = bootstrap_median_ci(base, n_bootstrap=1000, seed=42)
        self.assertAlmostEqual(med, 200.25, places=2)
        self.assertLessEqual(lo, med)
        self.assertGreaterEqual(hi, med)

        rmed, rlo, rhi = bootstrap_paired_ratio_ci(base, fast, n_bootstrap=1000, seed=42)
        self.assertAlmostEqual(rmed, 2.0, delta=0.05)
        self.assertGreater(rlo, 1.9)
        self.assertLess(rhi, 2.1)

        err0, line0 = parse_sanitizer_output("========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n")
        self.assertEqual(err0, 0)
        self.assertIn("0 errors", line0)
        err3, _ = parse_sanitizer_output("========= Invalid __global__ read\n========= ERROR SUMMARY: 3 errors\n")
        self.assertEqual(err3, 3)

    def test_02_h100_gated_gemm_3seed_cuda_graph_ci_and_report(self) -> None:
        """Run real 3-seed interleaved CUDA Graph + Cold-L2 + ptxas ledger on BF16 GatedGEMM (1024^3)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        res = run_gated_gemm_h100_suite(
            M=1024,
            N=1024,
            K=1024,
            seeds=(101, 202, 303),
            trials_per_seed=8,
            graph_iters=5,
            flush_l2=True,
        )
        br = res.bench_report
        self.assertEqual(len(br.variants), 5)
        for name, vt in br.variants.items():
            self.assertTrue(vt.used_cuda_graph, f"{name} did not use native CUDA Graph")
            self.assertEqual(vt.num_samples, 24)
            self.assertGreater(vt.median_us, 0.0)
            self.assertLessEqual(vt.ci95_low_us, vt.median_us)
            self.assertGreaterEqual(vt.ci95_high_us, vt.median_us)
            lg = res.ledgers[name]
            self.assertTrue(lg.compile_ok)
            self.assertGreater(lg.regs_per_thread, 0)

        md = res.to_markdown()
        self.assertIn("BF16 Gated GEMM (1024x1024x1024)", md)
        self.assertIn("Prop_G_SMEM_s3", md)
        print("\n" + md + "\n")

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "gated_gemm_report.json"
            res.save_json(jpath)
            self.assertTrue(jpath.is_file())
            self.assertGreater(jpath.stat().st_size, 200)

    def test_03_h100_dual_gemm_rs_ss_3seed_cuda_graph_ci(self) -> None:
        """Run real 3-seed interleaved CUDA Graph + Cold-L2 + ptxas ledger on DualGEMM RS vs SS."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        res = run_dual_gemm_rs_ss_h100_suite(
            M=512,
            K=512,
            D=64,
            seeds=(101, 202, 303),
            trials_per_seed=8,
            graph_iters=5,
            flush_l2=True,
        )
        for name, vt in res.bench_report.variants.items():
            self.assertTrue(vt.used_cuda_graph, f"{name} did not use native CUDA Graph")
            self.assertGreater(vt.median_us, 0.0)
            self.assertTrue(res.ledgers[name].compile_ok)
        print("\n" + res.to_markdown() + "\n")

    def test_04_real_compute_sanitizer_memcheck_zero_errors(self) -> None:
        """Run real NVIDIA compute-sanitizer --tool memcheck across all 4 LayPipe kernel families."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        worker = Path(__file__).resolve().parent.parent / "laypipe" / "bench" / "audit_worker.py"
        audit = audit_python_script(
            str(worker),
            tool="memcheck",
            timeout_sec=180.0,
            env_overrides={
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "1"),
            },
        )
        self.assertTrue(
            audit.passed,
            f"compute-sanitizer memcheck failed (rc={audit.return_code}, errs={audit.error_count}):\n"
            f"{audit.raw_output[-1500:]}",
        )
        self.assertEqual(audit.error_count, 0)
        self.assertIn("LAYPIPE_AUDIT_WORKER_OK", audit.raw_output)


if __name__ == "__main__":
    unittest.main()

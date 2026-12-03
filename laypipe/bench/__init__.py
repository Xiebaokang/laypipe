"""Rigorous benchmarking, 17-op registry, 7-axis ablation, Bootstrap 95% CI, and sanitizer audit."""

from laypipe.bench.ablation import (
    AblationAxisResult,
    AblationComparisonReport,
    run_ablation_suite,
)
from laypipe.bench.cross_framework_bench import (
    CrossFrameworkBenchResult,
    FrameworkResourceInfo,
    bench_cross_bf16_gated_gemm,
    bench_cross_chained_dequant_gemm,
    bench_cross_exp1b_matched_filter_ctb,
    bench_cross_fp16_dual_gemm,
    bench_cross_w4a16_linear,
    run_all_cross_framework_benchmarks,
)
from laypipe.bench.live_ablation_h100 import (
    LiveAblationRowMeta,
    LiveH100AblationReport,
    run_ablation_bf16_gated_gemm_h100,
    run_ablation_w4a16_linear_h100,
    run_all_live_h100_ablations,
)
from laypipe.bench.cuda_graph_bench import (
    InterleavedBenchReport,
    L2Flusher,
    PairedSpeedupSummary,
    VariantTimingSummary,
    bootstrap_median_ci,
    bootstrap_paired_ratio_ci,
    run_interleaved_cuda_graph_benchmark,
)
from laypipe.bench.fa3_bench import (
    FA3BenchResult,
    bench_fa3_fp16_h100,
    bench_fa3_fp8_h100,
    bench_official_mla_fp8kv_h100,
    build_fa3_fp8_prim_func,
    build_official_fa3_fp16_prim_func,
    build_official_mla_fp8kv_prim_func,
    permute_last_axis_f2_fp8,
    run_all_fa3_and_mla_benchmarks,
)
from laypipe.bench.operator_taxonomy_bench import (
    AblationStepRow,
    TaxonomyRow,
    run_operator_taxonomy_suite,
    run_unified_causal_ablation,
)
from laypipe.bench.registry_17ops import (
    OPERATOR_REGISTRY_17,
    OperatorBenchmarkSpec,
    get_operator_spec,
)
from laypipe.bench.sanitizer import (
    SanitizerAuditResult,
    audit_python_script,
    find_compute_sanitizer,
    parse_sanitizer_output,
    run_compute_sanitizer,
)
from laypipe.bench.suite_runner import (
    SuiteBenchmarkResult,
    run_dual_gemm_rs_ss_h100_suite,
    run_gated_gemm_h100_suite,
)

__all__ = [
    "AblationAxisResult",
    "AblationComparisonReport",
    "AblationStepRow",
    "CrossFrameworkBenchResult",
    "FA3BenchResult",
    "FrameworkResourceInfo",
    "InterleavedBenchReport",
    "L2Flusher",
    "LiveAblationRowMeta",
    "LiveH100AblationReport",
    "OPERATOR_REGISTRY_17",
    "OperatorBenchmarkSpec",
    "PairedSpeedupSummary",
    "SanitizerAuditResult",
    "SuiteBenchmarkResult",
    "TaxonomyRow",
    "VariantTimingSummary",
    "audit_python_script",
    "bench_cross_bf16_gated_gemm",
    "bench_cross_chained_dequant_gemm",
    "bench_cross_exp1b_matched_filter_ctb",
    "bench_cross_fp16_dual_gemm",
    "bench_cross_w4a16_linear",
    "bench_fa3_fp16_h100",
    "bench_fa3_fp8_h100",
    "bench_official_mla_fp8kv_h100",
    "bootstrap_median_ci",
    "bootstrap_paired_ratio_ci",
    "build_fa3_fp8_prim_func",
    "build_official_fa3_fp16_prim_func",
    "build_official_mla_fp8kv_prim_func",
    "find_compute_sanitizer",
    "get_operator_spec",
    "parse_sanitizer_output",
    "permute_last_axis_f2_fp8",
    "run_ablation_bf16_gated_gemm_h100",
    "run_ablation_suite",
    "run_ablation_w4a16_linear_h100",
    "run_all_cross_framework_benchmarks",
    "run_all_fa3_and_mla_benchmarks",
    "run_all_live_h100_ablations",
    "run_compute_sanitizer",
    "run_dual_gemm_rs_ss_h100_suite",
    "run_gated_gemm_h100_suite",
    "run_interleaved_cuda_graph_benchmark",
    "run_operator_taxonomy_suite",
    "run_unified_causal_ablation",
]

"""Dual Codegen & deterministic backend drivers (Backend A TileLang, Backend B PTX, Repack)."""

from laypipe.backends.backend_ptx import PtxBackendArtifact, PtxDirectBackendB
from laypipe.backends.backend_tilelang import (
    LoweredTileLangArtifact,
    TileLangBackendA,
    extract_tilelang_dyn_smem_bytes,
)
from laypipe.backends.backend_triton import (
    LoweredTritonArtifact,
    TritonBackendC,
    resolve_triton_stop_mode,
)
from laypipe.backends.kernels_m6 import (
    build_chained_dequant_gemm_prim_func,
    build_fp4_marlin_linear_prim_func,
    build_matched_filter_prim_func,
    build_shared_kv_mla_prim_func,
    build_subbyte_linear_prim_func,
    build_w4a16_marlin_main_prim_func,
    build_w4a16_naive_prim_func,
    build_w8a16_group32_prim_func,
)
from laypipe.backends.repack_gen import (
    build_tilelang_4bit_repack_kernel,
    build_tilelang_byte_repack_kernel,
    build_tilelang_subbyte_repack_kernel,
    pack_rowmajor_int4_u8,
    repack_4bit_cpu,
    repack_byte_tiled_cpu,
    repack_subbyte_cpu,
    simulate_marlin_lop3_unpack_tile,
    unpack_rowmajor_int4_u8,
)

__all__ = [
    "LoweredTileLangArtifact",
    "LoweredTritonArtifact",
    "PtxBackendArtifact",
    "PtxDirectBackendB",
    "TileLangBackendA",
    "TritonBackendC",
    "build_chained_dequant_gemm_prim_func",
    "build_fp4_marlin_linear_prim_func",
    "build_matched_filter_prim_func",
    "build_shared_kv_mla_prim_func",
    "build_subbyte_linear_prim_func",
    "build_w4a16_marlin_main_prim_func",
    "build_w4a16_naive_prim_func",
    "build_w8a16_group32_prim_func",
    "build_tilelang_4bit_repack_kernel",
    "build_tilelang_byte_repack_kernel",
    "build_tilelang_subbyte_repack_kernel",
    "extract_tilelang_dyn_smem_bytes",
    "pack_rowmajor_int4_u8",
    "repack_4bit_cpu",
    "repack_byte_tiled_cpu",
    "repack_subbyte_cpu",
    "resolve_triton_stop_mode",
    "simulate_marlin_lop3_unpack_tile",
    "unpack_rowmajor_int4_u8",
]

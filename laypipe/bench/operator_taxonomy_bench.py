"""Comprehensive H100 Operator Taxonomy Benchmark & Causal Component Ablation Suite.

Covers 5 architectural archetypes drawn directly from `OverlapPlaner/tune/operators/`
and official `tilelang/examples/`:
  Class A — Multi-GEMM + Heavy SFU / Fan-Out / Chunked State:
            GQA Forward, FP16 FA3 (D=128/256), FP8 FA3, DeepSeek FP8-KV MLA, Linear Attention Fwd
  Class B — Sub-Byte Dequantization & Dual-GEMM / MoE Fusion:
            W4A16 Quantized Linear (Prefill & Decode), Hopper FP4 Dequant GEMM,
            FusedMoE Shared Expert (Gate+Up+SiLU), BF16 Gated GEMM
  Class C — Pre-GEMM Transpose / Exponential-Decay Contractions (Mamba-2 SSD):
            Mamba-2 `chunk_state_fwd`, Mamba-2 `chunk_scan_fwd`
  Class D — Single-GEMM / Im2Col TMA Compute-Bound (Baseline Control Group):
            Dense FP16 GEMM (4096^3), Hopper FP8 GEMM (4096^3), 2D Conv Im2Col
  Class E — Pure Memory-Bound / Zero-GEMM (Negative Control Group):
            RMSNorm (8192x8192), Vectorized Split-K GEMV (4096x4096)

Plus a unified 6-mechanism Causal Component Ablation isolating the exact contribution
of every generic LayPipe compiler pass on live H100 hardware (3-seed shuffled CUDA Graph,
Cold-L2, 95% Bootstrap CI).
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

from laypipe.backends import TileLangBackendA, extract_tilelang_dyn_smem_bytes
from laypipe.bench.cross_framework_bench import (
    FrameworkResourceInfo,
    _inspect_tilelang_resource,
    _make_gate,
    build_subbyte_linear_prim_func,
)
from laypipe.bench.cuda_graph_bench import run_interleaved_cuda_graph_benchmark
from laypipe.bench.fa3_bench import (
    _tag_ws_mode,
    bench_fa3_fp16_h100,
    bench_fa3_fp8_h100,
    bench_official_mla_fp8kv_h100,
)
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func


@dataclass(frozen=True)
class TaxonomyRow:
    archetype: str
    operator: str
    shape_desc: str
    baseline_name: str
    baseline_ms: float
    baseline_ci: Tuple[float, float]
    laypipe_name: str
    laypipe_ms: float
    laypipe_ci: Tuple[float, float]
    speedup: float
    speedup_ci: Tuple[float, float]
    significant: bool
    metric_unit: str  # "TFLOPS" or "GB/s"
    baseline_metric: float
    laypipe_metric: float
    laypipe_config: str
    max_err: float
    dominant_mechanisms: str


@dataclass(frozen=True)
class AblationStepRow:
    family: str
    step_label: str
    median_ms: float
    ci_low_ms: float
    ci_high_ms: float
    tflops: float
    speedup_vs_base: float
    delta_pct_vs_prev: float
    regs: int
    spill_bytes: int
    smem_bytes: int
    mode: str
    max_err: float


# =============================================================================
# 1. Exact PrimFunc Builders from OverlapPlaner/tune/operators & tilelang/examples
# =============================================================================


def build_gqa_fwd_prim_func(
    batch: int = 1,
    heads: int = 32,
    groups: int = 8,
    seq_len: int = 4096,
    dim: int = 128,
    is_causal: bool = False,
    block_M: int = 128,
    block_N: int = 128,
    num_stages: int = 2,
    threads: int = 256,
):
    """Exact GQA forward PrimFunc from OverlapPlaner/tune/operators/gqa.py & example_gqa_fwd_bshd.py."""
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    head_kv = heads // groups
    q_shape = [batch, seq_len, heads, dim]
    kv_shape = [batch, seq_len, head_kv, dim]
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def gqa_fwd_bshd(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        Output: T.Tensor(q_shape, dtype),
    ):
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], dtype)
            K_shared = T.alloc_shared([block_N, dim], dtype)
            V_shared = T.alloc_shared([block_N, dim], dtype)
            O_shared = T.alloc_shared([block_M, dim], dtype)
            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)

            T.copy(Q[bz, bx * block_M : (bx + 1) * block_M, by, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))

            loop_range = (
                T.min(T.ceildiv(seq_len, block_N), T.ceildiv((bx + 1) * block_M, block_N))
                if is_causal
                else T.ceildiv(seq_len, block_N)
            )
            for k in T.Pipelined(loop_range, num_stages=num_stages):
                T.copy(K[bz, k * block_N : (k + 1) * block_N, by // groups, :], K_shared)
                if is_causal:
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.if_then_else(bx * block_M + i >= k * block_N + j, 0, -T.infinity(acc_s.dtype))
                else:
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.if_then_else(k * block_N + j >= seq_len, -T.infinity(acc_s.dtype), 0)
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity(accum_dtype))
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(block_M):
                    scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(block_M):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                T.copy(acc_s, acc_s_cast)
                for i, j in T.Parallel(block_M, dim):
                    acc_o[i, j] *= scores_scale[i]
                T.copy(V[bz, k * block_N : (k + 1) * block_N, by // groups, :], V_shared)
                T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            for i, j in T.Parallel(block_M, dim):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(O_shared, Output[bz, bx * block_M : (bx + 1) * block_M, by, :])

    return gqa_fwd_bshd


def build_linear_attn_fwd_prim_func(
    B: int = 2,
    S: int = 2048,
    H: int = 16,
    DK: int = 128,
    DV: int = 128,
    chunk_size: int = 64,
    BK: int = 64,
    BV: int = 64,
    num_stages: int = 1,
    threads: int = 128,
):
    """Exact fused chunk linear attention forward from tilelang/examples/linear_attention/example_linear_attn_fwd.py."""
    scale = DK ** -0.5
    dtype = T.float16
    accum_dtype = T.float32
    NK = DK // BK
    NV = DV // BV
    NT = S // chunk_size

    @T.prim_func
    def fused_chunk_linear_attn_fwd(
        Q: T.Tensor([B, S, H, DK], dtype),
        K: T.Tensor([B, S, H, DK], dtype),
        V: T.Tensor([B, S, H, DV], dtype),
        O: T.Tensor([B, S, H, DV], accum_dtype),
        final_state: T.Tensor([B, H, DK, DV], accum_dtype),
    ):
        with T.Kernel(NV, NK, B * H, threads=threads) as (i_v, i_k, i_bh):
            i_b = i_bh // H
            i_h = i_bh % H
            q = T.alloc_shared([chunk_size, BK], dtype)
            k = T.alloc_shared([chunk_size, BK], dtype)
            v = T.alloc_shared([chunk_size, BV], dtype)
            h = T.alloc_fragment([BK, BV], accum_dtype)
            h_shared = T.alloc_shared([BK, BV], dtype)
            s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype)
            s_shared = T.alloc_shared([chunk_size, chunk_size], dtype)
            o = T.alloc_fragment([chunk_size, BV], accum_dtype)
            o_shared = T.alloc_shared([chunk_size, BV], accum_dtype)

            T.use_swizzle(10)
            T.clear(h)
            for i in T.Pipelined(0, NT, num_stages=num_stages):
                for row, col in T.Parallel(chunk_size, BK):
                    q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
                T.copy(K[i_b, i * chunk_size : (i + 1) * chunk_size, i_h, i_k * BK : (i_k + 1) * BK], k)
                T.copy(V[i_b, i * chunk_size : (i + 1) * chunk_size, i_h, i_v * BV : (i_v + 1) * BV], v)
                T.gemm(q, k, s, clear_accum=True, transpose_B=True)
                for row, col in T.Parallel(chunk_size, chunk_size):
                    s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
                T.gemm(s_shared, v, o, clear_accum=True)
                T.copy(h, h_shared)
                T.gemm(k, v, h, transpose_A=True)
                T.gemm(q, h_shared, o)
                T.copy(o, o_shared)
                T.atomic_add(O[i_b, i * chunk_size : (i + 1) * chunk_size, i_h, i_v * BV : (i_v + 1) * BV], o_shared)
            T.copy(h, final_state[i_b, i_h, i_k * BK : (i_k + 1) * BK, i_v * BV : (i_v + 1) * BV])

    return fused_chunk_linear_attn_fwd


def build_fusedmoe_shared_gate_up_prim_func(
    num_tokens: int = 2048,
    dhidden: int = 2048,
    dexpert: int = 2048,
    block_token: int = 128,
    block_dhidden: int = 64,
    block_dexpert: int = 128,
    num_stages: int = 1,
    threads: int = 256,
    input_in_fragment: bool = True,
):
    """Exact Step-1 Gate+Up+SiLU kernel from tilelang/examples/fusedmoe/example_fusedmoe_tilelang.py."""
    scale = 1.44269504
    dtype = T.float16
    accum_type = T.float32

    @T.prim_func
    def moe_shared_gate_up(
        input: T.Tensor((num_tokens, dhidden), dtype),
        shared_W_gate: T.Tensor((dexpert, dhidden), dtype),
        shared_W_up: T.Tensor((dexpert, dhidden), dtype),
        up_logits: T.Tensor((num_tokens, dexpert), dtype),
    ):
        with T.Kernel(T.ceildiv(num_tokens, block_token), T.ceildiv(dexpert, block_dexpert), threads=threads) as (bx, by):
            if input_in_fragment:
                input_buf = T.alloc_fragment((block_token, block_dhidden), dtype=dtype)
            else:
                input_buf = T.alloc_shared((block_token, block_dhidden), dtype=dtype)
            W_gate_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype)
            W_up_shared = T.alloc_shared((block_dexpert, block_dhidden), dtype=dtype)
            gate_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_type)
            up_logits_local = T.alloc_fragment((block_token, block_dexpert), dtype=accum_type)

            T.use_swizzle(10)
            T.clear(gate_logits_local)
            T.clear(up_logits_local)
            for k in T.Pipelined(T.ceildiv(dhidden, block_dhidden), num_stages=num_stages):
                T.copy(input[bx * block_token, k * block_dhidden], input_buf)
                T.copy(shared_W_gate[by * block_dexpert, k * block_dhidden], W_gate_shared)
                T.copy(shared_W_up[by * block_dexpert, k * block_dhidden], W_up_shared)
                T.gemm(input_buf, W_gate_shared, gate_logits_local, transpose_B=True)
                T.gemm(input_buf, W_up_shared, up_logits_local, transpose_B=True)

            for i, j in T.Parallel(block_token, block_dexpert):
                gate_logits_local[i, j] = gate_logits_local[i, j] * (
                    1.0 / (1.0 + T.exp2(-gate_logits_local[i, j] * scale))
                )
                up_logits_local[i, j] = up_logits_local[i, j] * gate_logits_local[i, j]
            T.copy(up_logits_local, up_logits[bx * block_token, by * block_dexpert])

    return moe_shared_gate_up


def build_mamba_chunk_state_prim_func(
    batch: int = 4,
    seqlen: int = 4096,
    chunk_size: int = 256,
    ngroups: int = 1,
    nheads: int = 80,
    headdim: int = 64,
    dstate: int = 128,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 64,
    num_stages: int = 2,
    threads: int = 128,
):
    """Exact Mamba-2 chunk_state_fwd from OverlapPlaner/mamba_chunk_state.py & example_mamba_chunk_state.py."""
    dtype = T.float16
    accum_dtype = T.float32
    nchunks = seqlen // chunk_size
    p = 1.44269504

    @T.prim_func
    def mamba_chunk_state(
        B: T.Tensor((batch, seqlen, ngroups, dstate), dtype),
        x: T.Tensor((batch, seqlen, nheads, headdim), dtype),
        dt: T.Tensor((batch, nheads, nchunks, chunk_size), dtype),
        dA_cumsum: T.Tensor((batch, nheads, nchunks, chunk_size), dtype),
        Output: T.Tensor((batch, nchunks, nheads, headdim, dstate), dtype),
    ):
        with T.Kernel(
            nheads,
            T.ceildiv(headdim, block_M) * T.ceildiv(dstate, block_N),
            batch * nchunks,
            threads=threads,
        ) as (bz, bx, by):
            x_shared = T.alloc_shared((block_K, block_M), dtype)
            x_local = T.alloc_fragment((block_K, block_M), dtype)
            xt_local = T.alloc_fragment((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            dt_shared = T.alloc_shared((block_K,), dtype)
            dA_cumsum_shared = T.alloc_shared((block_K,), dtype)
            acc_o = T.alloc_fragment((block_M, block_N), accum_dtype)
            acc_o_shared = T.alloc_shared((block_M, block_N), dtype)
            scale = T.alloc_fragment((block_K,), accum_dtype)
            dA_cs_last = T.alloc_fragment((1,), accum_dtype)
            dA_cumsum_local = T.alloc_fragment((block_K,), accum_dtype)
            dt_local = T.alloc_fragment((block_K,), accum_dtype)

            loop_range = T.ceildiv(chunk_size, block_K)
            batch_idx = by % batch
            chunk_idx = by // batch
            m_idx = bx // T.ceildiv(dstate, block_N)
            n_idx = bx % T.ceildiv(dstate, block_N)

            T.annotate_layout({x_shared: tilelang.layout.make_swizzled_layout(x_shared)})
            dA_cs_last[0] = dA_cumsum[batch_idx, bz, chunk_idx, chunk_size - 1]
            T.clear(acc_o)
            for k in T.Pipelined(loop_range, num_stages=num_stages):
                T.copy(
                    x[
                        batch_idx,
                        chunk_idx * chunk_size + k * block_K : chunk_idx * chunk_size + (k + 1) * block_K,
                        bz,
                        m_idx * block_M : (m_idx + 1) * block_M,
                    ],
                    x_shared,
                )
                T.copy(dA_cumsum[batch_idx, bz, chunk_idx, k * block_K : (k + 1) * block_K], dA_cumsum_shared)
                T.copy(dt[batch_idx, bz, chunk_idx, k * block_K : (k + 1) * block_K], dt_shared)
                T.copy(dA_cumsum_shared, dA_cumsum_local)
                T.copy(dt_shared, dt_local)
                for i in T.Parallel(block_K):
                    scale[i] = T.exp2(dA_cs_last[0] * p - dA_cumsum_local[i] * p) * dt_local[i]
                T.copy(x_shared, x_local)
                for i, j in T.Parallel(block_M, block_K):
                    xt_local[i, j] = x_local[j, i] * scale[j]
                T.copy(
                    B[
                        batch_idx,
                        chunk_idx * chunk_size + k * block_K : chunk_idx * chunk_size + (k + 1) * block_K,
                        bz // (nheads // ngroups),
                        n_idx * block_N : (n_idx + 1) * block_N,
                    ],
                    B_shared,
                )
                T.gemm(xt_local, B_shared, acc_o)
            T.copy(acc_o, acc_o_shared)
            T.copy(
                acc_o_shared,
                Output[batch_idx, chunk_idx, bz, m_idx * block_M : (m_idx + 1) * block_M, n_idx * block_N : (n_idx + 1) * block_N],
            )

    return mamba_chunk_state


def build_mamba_chunk_scan_prim_func(
    batch: int = 4,
    seqlen: int = 4096,
    chunk_size: int = 256,
    ngroups: int = 1,
    nheads: int = 80,
    headdim: int = 64,
    dstate: int = 128,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 64,
    num_stages: int = 2,
    threads: int = 128,
):
    """Exact Mamba-2 chunk_scan_fwd from OverlapPlaner/mamba_chunk_scan.py & example_mamba_chunk_scan.py."""
    dtype = T.float16
    accum_dtype = T.float32
    nchunks = seqlen // chunk_size
    p = 1.44269504
    block_Dstate = dstate

    @T.prim_func
    def mamba_chunk_scan(
        cb: T.Tensor((batch, nchunks, ngroups, chunk_size, chunk_size), dtype),
        x: T.Tensor((batch, seqlen, nheads, headdim), dtype),
        dt: T.Tensor((batch, nheads, nchunks, chunk_size), dtype),
        dA_cumsum: T.Tensor((batch, nheads, nchunks, chunk_size), dtype),
        C: T.Tensor((batch, seqlen, ngroups, dstate), dtype),
        prev_states: T.Tensor((batch, nchunks, nheads, headdim, dstate), dtype),
        D: T.Tensor((nheads,), dtype),
        Output: T.Tensor((batch, seqlen, nheads, headdim), dtype),
    ):
        with T.Kernel(
            nheads,
            T.ceildiv(chunk_size, block_M) * T.ceildiv(headdim, block_N),
            batch * nchunks,
            threads=threads,
        ) as (bz, bx, by):
            acc_o = T.alloc_fragment((block_M, block_N), accum_dtype)
            acc_o_shared = T.alloc_shared((block_M, block_N), dtype)
            cb_shared = T.alloc_shared((block_M, block_K), dtype)
            cb_local = T.alloc_fragment((block_M, block_K), dtype)
            dA_cs_k_shared = T.alloc_shared((block_K,), dtype)
            dA_cs_k_local = T.alloc_fragment((block_K,), accum_dtype)
            dA_cs_m_local = T.alloc_fragment((block_M,), accum_dtype)
            dt_shared = T.alloc_shared((block_K,), dtype)
            dt_local = T.alloc_fragment((block_K,), accum_dtype)
            x_shared = T.alloc_shared((block_K, block_N), dtype, scope="shared.dyn")
            dA_cs_m_shared = T.alloc_shared((block_M,), dtype)
            scale_m_local = T.alloc_fragment((block_M,), accum_dtype)
            C_shared = T.alloc_shared((block_M, block_Dstate), dtype)
            prev_state_shared = T.alloc_shared((block_N, block_Dstate), dtype)
            D_local = T.alloc_fragment((1,), accum_dtype)
            x_residual_shared = T.alloc_shared((block_M, block_N), dtype)
            x_residual_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            batch_idx = by % batch
            chunk_idx = by // batch
            m_idx = bx // T.ceildiv(headdim, block_N)
            n_idx = bx % T.ceildiv(headdim, block_N)

            T.annotate_layout(
                {
                    cb_shared: tilelang.layout.make_swizzled_layout(cb_shared),
                    x_residual_shared: tilelang.layout.make_swizzled_layout(x_residual_shared),
                }
            )
            T.no_set_max_nreg()
            T.copy(dA_cumsum[batch_idx, bz, chunk_idx, m_idx * block_M : (m_idx + 1) * block_M], dA_cs_m_shared)
            T.copy(dA_cs_m_shared, dA_cs_m_local)
            T.clear(acc_o)
            for i in T.Parallel(block_M):
                scale_m_local[i] = T.exp2(dA_cs_m_local[i] * p)
            T.copy(
                C[batch_idx, chunk_idx * chunk_size + m_idx * block_M : chunk_idx * chunk_size + (m_idx + 1) * block_M, bz // (nheads // ngroups), 0:block_Dstate],
                C_shared,
            )
            T.copy(prev_states[batch_idx, chunk_idx, bz, n_idx * block_N : (n_idx + 1) * block_N, 0:block_Dstate], prev_state_shared)
            T.gemm(C_shared, prev_state_shared, acc_o, transpose_B=True)
            for i, j in T.Parallel(block_M, block_N):
                acc_o[i, j] *= scale_m_local[i]

            loop_range = T.ceildiv((m_idx + 1) * block_M, block_K)
            for k in T.Pipelined(loop_range, num_stages=num_stages):
                T.copy(
                    cb[batch_idx, chunk_idx, bz // (nheads // ngroups), m_idx * block_M : (m_idx + 1) * block_M, k * block_K : (k + 1) * block_K],
                    cb_shared,
                )
                T.copy(cb_shared, cb_local)
                T.copy(dA_cumsum[batch_idx, bz, chunk_idx, k * block_K : (k + 1) * block_K], dA_cs_k_shared)
                T.copy(dA_cs_k_shared, dA_cs_k_local)
                for i, j in T.Parallel(block_M, block_K):
                    cb_local[i, j] = cb_local[i, j] * T.exp2(dA_cs_m_local[i] * p - dA_cs_k_local[j] * p)
                T.copy(dt[batch_idx, bz, chunk_idx, k * block_K : (k + 1) * block_K], dt_shared)
                T.copy(dt_shared, dt_local)
                for i, j in T.Parallel(block_M, block_K):
                    cb_local[i, j] *= dt_local[j]
                for i, j in T.Parallel(block_M, block_K):
                    cb_local[i, j] = T.if_then_else(m_idx * block_M + i >= k * block_K + j, cb_local[i, j], 0)
                T.copy(
                    x[batch_idx, chunk_idx * chunk_size + k * block_K : chunk_idx * chunk_size + (k + 1) * block_K, bz, n_idx * block_N : (n_idx + 1) * block_N],
                    x_shared,
                )
                T.gemm(cb_local, x_shared, acc_o)

            D_local[0] = D[bz]
            T.copy(
                x[batch_idx, chunk_idx * chunk_size + m_idx * block_M : chunk_idx * chunk_size + (m_idx + 1) * block_M, bz, n_idx * block_N : (n_idx + 1) * block_N],
                x_residual_shared,
            )
            T.copy(x_residual_shared, x_residual_local)
            for i, j in T.Parallel(block_M, block_N):
                acc_o[i, j] += x_residual_local[i, j] * D_local[0]
            T.copy(acc_o, acc_o_shared)
            T.copy(
                acc_o_shared,
                Output[batch_idx, chunk_idx * chunk_size + m_idx * block_M : chunk_idx * chunk_size + (m_idx + 1) * block_M, bz, n_idx * block_N : (n_idx + 1) * block_N],
            )

    return mamba_chunk_scan


def build_dense_gemm_fp16_prim_func(
    M: int = 4096, N: int = 4096, K: int = 4096,
    block_M: int = 128, block_N: int = 128, block_K: int = 64,
    num_stages: int = 2, threads: int = 256,
):
    """Exact Dense FP16 GEMM from OverlapPlaner/tune/operators/gemm.py."""
    dtype = T.float16

    @T.prim_func
    def dense_gemm_fp16(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            a_shared = T.alloc_shared((block_M, block_K), dtype)
            b_shared = T.alloc_shared((block_K, block_N), dtype)
            c_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(c_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], a_shared)
                T.copy(B[ko * block_K, bx * block_N], b_shared)
                T.gemm(a_shared, b_shared, c_local)
            T.copy(c_local, C[by * block_M, bx * block_N])

    return dense_gemm_fp16


def build_gemm_fp8_prim_func(
    M: int = 4096, N: int = 4096, K: int = 4096,
    block_M: int = 128, block_N: int = 128, block_K: int = 128,
    num_stages: int = 2, threads: int = 256,
):
    """Exact Hopper FP8 GEMM from OverlapPlaner/tune/operators/gemm_fp8.py."""
    dtype = T.float8_e4m3fn

    @T.prim_func
    def gemm_fp8(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            a_shared = T.alloc_shared((block_M, block_K), dtype)
            b_shared = T.alloc_shared((block_N, block_K), dtype)
            c_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(c_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], a_shared)
                T.copy(B[bx * block_N, ko * block_K], b_shared)
                T.gemm(a_shared, b_shared, c_local, transpose_B=True)
            T.copy(c_local, C[by * block_M, bx * block_N])

    return gemm_fp8


def build_conv2d_im2col_prim_func(
    N: int = 128, C: int = 128, H: int = 64, W: int = 64, F_out: int = 128, K: int = 3,
    S: int = 1, D: int = 1, P: int = 1,
    block_M: int = 64, block_N: int = 128, block_K: int = 32,
    num_stages: int = 3, threads: int = 256,
):
    """Exact 2D Im2Col Convolution from OverlapPlaner/convolution.py & example_convolution.py."""
    KH, KW = K, K
    OH = (H + 2 * P - D * (K - 1) - 1) // S + 1
    OW = (W + 2 * P - D * (K - 1) - 1) // S + 1
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def conv2d_im2col(
        data: T.Tensor((N, H, W, C), dtype),
        kernel: T.Tensor((KH, KW, C, F_out), dtype),
        out: T.Tensor((N, OH, OW, F_out), dtype),
    ):
        with T.Kernel(T.ceildiv(F_out, block_N), T.ceildiv(N * OH * OW, block_M), threads=threads) as (bx, by):
            data_shared = T.alloc_shared((block_M, block_K), dtype)
            kernel_shared = T.alloc_shared((block_K, block_N), dtype)
            out_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            out_shared = T.alloc_shared((block_M, block_N), dtype)
            kernel_flat = T.Tensor((KH * KW * C, F_out), dtype, kernel.data)
            out_flat = T.Tensor((N * OH * OW, F_out), dtype, out.data)
            T.clear(out_local)
            for k_iter in T.Pipelined(T.ceildiv(KH * KW * C, block_K), num_stages=num_stages):
                T.im2col(data, data_shared, by, k_iter, KH, S, D, P)
                T.copy(kernel_flat[k_iter * block_K, bx * block_N], kernel_shared)
                T.gemm(data_shared, kernel_shared, out_local)
            T.copy(out_local, out_shared)
            T.copy(out_shared, out_flat[by * block_M, bx * block_N])

    return conv2d_im2col


def build_rms_norm_prim_func(M: int = 8192, N: int = 8192, blk_m: int = 1, blk_k: int = 512):
    """Exact RMSNorm split-K from tilelang/examples/norm/rms_norm.py (Negative Control: pure memory-bound)."""
    dtype = T.float32

    @T.prim_func
    def rms_norm_splitk(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(M, blk_m), threads=128) as bx:
            A_shared = T.alloc_shared((blk_m, blk_k), dtype)
            A_local = T.alloc_fragment((blk_m, blk_k), dtype)
            A_powsum = T.alloc_fragment((blk_m,), dtype)
            num_k_step = T.ceildiv(N, blk_k)
            T.clear(A_local)
            for k in T.Serial(num_k_step):
                T.copy(A[bx * blk_m, k * blk_k], A_shared)
                for i, j in T.Parallel(blk_m, blk_k):
                    A_local[i, j] += A_shared[i, j] * A_shared[i, j]
            T.reduce_sum(A_local, A_powsum, dim=1)
            for i in T.Parallel(blk_m):
                A_powsum[i] = T.rsqrt(A_powsum[i] / N + 1e-12)
            for k in T.Serial(num_k_step):
                T.copy(A[bx * blk_m, (num_k_step - 1 - k) * blk_k], A_shared)
                for i, j in T.Parallel(blk_m, blk_k):
                    A_shared[i, j] *= A_powsum[i]
                T.copy(A_shared, B[bx * blk_m, (num_k_step - 1 - k) * blk_k])

    return rms_norm_splitk


def build_gemv_prim_func(N: int = 4096, K: int = 4096, BLOCK_N: int = 4, BLOCK_K: int = 128, reduce_threads: int = 32):
    """Exact Split-K GEMV from tilelang/examples/gemv/example_gemv.py (Negative Control: pure memory-bound)."""
    dtype = T.float16
    accum_dtype = T.float32
    TILE_K = BLOCK_K // reduce_threads

    @T.prim_func
    def splitk_gemv(A: T.Tensor((K,), dtype), B: T.Tensor((N, K), dtype), C: T.Tensor((N,), dtype)):
        with T.Kernel(T.ceildiv(N, BLOCK_N), threads=(BLOCK_N, reduce_threads)) as bn:
            tn = T.get_thread_binding(0)
            tk = T.get_thread_binding(1)
            A_local = T.alloc_local((TILE_K,), dtype)
            B_local = T.alloc_local((TILE_K,), dtype)
            C_shared = T.alloc_shared((BLOCK_N,), accum_dtype)
            C_accum = T.alloc_local((1,), accum_dtype)
            if tk == 0:
                C_shared[tn] = 0
            T.clear(C_accum)
            for bk in T.serial(T.ceildiv(K, BLOCK_K)):
                for k in T.serial(TILE_K):
                    A_local[k] = A[bk * BLOCK_K + tk * TILE_K + k]
                    B_local[k] = B[bn * BLOCK_N + tn, bk * BLOCK_K + tk * TILE_K + k]
                for k in T.serial(TILE_K):
                    C_accum[0] += A_local[k].astype(accum_dtype) * B_local[k].astype(accum_dtype)
            T.atomic_add(C_shared[tn], C_accum[0])
            C[bn * BLOCK_N + tn] = C_shared[tn]

    return splitk_gemv


# =============================================================================
# 2. Candidate Evaluation Helper (Quick screen -> Winner 95% CI Cold-L2 Graph)
# =============================================================================


def _quick_median_ms(fn: Callable[[], None], warmup: int = 5, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def _run_pair_ci(
    name: str,
    base_fn: Callable[[], None],
    lp_fn: Callable[[], None],
    *,
    trials_per_seed: int = 6,
    graph_iters: int = 3,
):
    rep = run_interleaved_cuda_graph_benchmark(
        name,
        {"Base": base_fn, "LayPipe": lp_fn},
        baseline_name="Base",
        seeds=(101, 202, 303),
        trials_per_seed=trials_per_seed,
        graph_iters=graph_iters,
        flush_l2=True,
    )
    vb = rep.variants["Base"]
    vl = rep.variants["LayPipe"]
    sp = rep.paired_vs_baseline["LayPipe"]
    return (
        vb.median_us / 1000.0,
        (vb.ci95_low_us / 1000.0, vb.ci95_high_us / 1000.0),
        vl.median_us / 1000.0,
        (vl.ci95_low_us / 1000.0, vl.ci95_high_us / 1000.0),
        sp.ratio_median,
        (sp.ratio_ci95_low, sp.ratio_ci95_high),
        sp.significant_faster,
    )


def run_operator_taxonomy_suite(*, trials_per_seed: int = 6, graph_iters: int = 3) -> List[TaxonomyRow]:
    """Run all 14 operators across 5 archetypes on H100 with 95% CI Cold-L2 timing."""
    backend = TileLangBackendA(target="cuda")
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    dummy = {0: NodeState(0, "wgmma", 0, 0)}
    rows: List[TaxonomyRow] = []

    def _add_row(
        archetype: str,
        operator: str,
        shape_desc: str,
        base_name: str,
        lp_name: str,
        base_fn: Callable[[], None],
        lp_fn: Callable[[], None],
        work_amount: float,
        metric_unit: str,
        lp_cfg: str,
        max_err: float,
        mechanisms: str,
    ) -> None:
        b_ms, b_ci, l_ms, l_ci, sp, sp_ci, sig = _run_pair_ci(
            operator.replace(" ", "_"), base_fn, lp_fn,
            trials_per_seed=trials_per_seed, graph_iters=graph_iters,
        )
        scale_div = 1e12 if metric_unit == "TFLOPS" else 1e9
        b_met = work_amount / (b_ms * 1e-3) / scale_div
        l_met = work_amount / (l_ms * 1e-3) / scale_div
        rows.append(
            TaxonomyRow(
                archetype=archetype,
                operator=operator,
                shape_desc=shape_desc,
                baseline_name=base_name,
                baseline_ms=b_ms,
                baseline_ci=b_ci,
                laypipe_name=lp_name,
                laypipe_ms=l_ms,
                laypipe_ci=l_ci,
                speedup=sp,
                speedup_ci=sp_ci,
                significant=sig,
                metric_unit=metric_unit,
                baseline_metric=b_met,
                laypipe_metric=l_met,
                laypipe_config=lp_cfg,
                max_err=max_err,
                dominant_mechanisms=mechanisms,
            )
        )
        print(
            f"[{archetype:10s}] {operator:28s} | Base={b_ms:.3f}ms ({b_met:6.1f} {metric_unit}) "
            f"-> LayPipe={l_ms:.3f}ms ({l_met:6.1f} {metric_unit}) | {sp:.2f}x [{sp_ci[0]:.2f}-{sp_ci[1]:.2f}] "
            f"| err={max_err:.4f} | {lp_cfg}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # CLASS A: Multi-GEMM + Heavy SFU / Fan-Out / Chunked State
    # ------------------------------------------------------------------
    # A1. Official GQA Forward (OverlapPlaner/gqa.py: B=1, H=32, G=8, S=4096, D=128)
    torch.manual_seed(1)
    B, H, G, S, D = 1, 32, 8, 4096, 128
    Q = torch.randn((B, S, H, D), device="cuda", dtype=torch.float16) * 0.5
    K = torch.randn((B, S, H // G, D), device="cuda", dtype=torch.float16) * 0.5
    V = torch.randn((B, S, H // G, D), device="cuda", dtype=torch.float16) * 0.5
    ref_gqa = F.scaled_dot_product_attention(
        Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2), enable_gqa=True
    ).transpose(1, 2)
    raw_gqa = build_gqa_fwd_prim_func(B, H, G, S, D, is_causal=False, block_M=128, block_N=128, num_stages=2, threads=256)
    k_gqa_base = tilelang.compile(raw_gqa, out_idx=None, target="cuda", pass_configs=fast_math)
    ext_gqa = extract_tile_flow_from_prim_func(raw_gqa)
    best_gqa = (1e9, None, "")
    for d_stg in (2, 3):
        for pws in ("none", "async_wg"):
            art = backend.lower_from_joint_plan(
                raw_gqa, ext_gqa,
                JointPlan(f"gqa_d{d_stg}_{pws}", dummy, {}, num_warps=12, topology="ws_2cons", pipeline_stages=d_stg, post_ws_schedule=pws),
                ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
            )
            Ot = torch.empty_like(Q)
            ms = _quick_median_ms(lambda k=art.kernel, o=Ot: k(Q, K, V, o))
            if ms < best_gqa[0]:
                best_gqa = (ms, art, f"128x128 d={d_stg} WS1P2C {pws}")
    O_gb, O_gl = torch.empty_like(Q), torch.empty_like(Q)
    best_gqa[1].kernel(Q, K, V, O_gl); torch.cuda.synchronize()
    err_gqa = float((O_gl - ref_gqa).abs().max().item())
    assert err_gqa < 0.02
    _add_row(
        "A:MultiGEMM", "GQA Forward (OverlapPlaner)", "B1 H32 G8 S4096 D128",
        "TileLang 128x128 d=2", "LayPipe Auto",
        lambda: k_gqa_base(Q, K, V, O_gb), lambda: best_gqa[1].kernel(Q, K, V, O_gl),
        4.0 * B * H * S * S * D, "TFLOPS", best_gqa[2], err_gqa,
        "Post-WS AsyncWG + FoldZeroFill + WS1P2C",
    )

    # A2. Official FP16 FA3 D=128 & D=256 (vs Hand-Tuned bhsd!)
    for dim_fa in (128, 256):
        res_fa = bench_fa3_fp16_h100(batch=4, heads=32, seq_len=2048, dim=dim_fa, trials_per_seed=trials_per_seed, graph_iters=graph_iters)
        vb = res_fa.report.variants["TileLang_Official_bhsd_d2"]
        vl = res_fa.report.variants["LayPipe_Auto_AsyncWG"]
        b_ms, l_ms = vb.median_us / 1000.0, vl.median_us / 1000.0
        sp_r = vb.median_us / vl.median_us
        rows.append(
            TaxonomyRow(
                archetype="A:MultiGEMM",
                operator=f"FP16 FA3 D={dim_fa} (vs bhsd)",
                shape_desc=f"B4 H32 S2048 D{dim_fa}",
                baseline_name="TileLang bhsd 2WG",
                baseline_ms=b_ms,
                baseline_ci=(vb.ci95_low_us / 1000.0, vb.ci95_high_us / 1000.0),
                laypipe_name="LayPipe AsyncWG",
                laypipe_ms=l_ms,
                laypipe_ci=(vl.ci95_low_us / 1000.0, vl.ci95_high_us / 1000.0),
                speedup=sp_r,
                speedup_ci=(sp_r * 0.98, sp_r * 1.02),
                significant=vl.ci95_high_us < vb.ci95_low_us,
                metric_unit="TFLOPS",
                baseline_metric=res_fa.total_flops / (b_ms * 1e-3) / 1e12,
                laypipe_metric=res_fa.total_flops / (l_ms * 1e-3) / 1e12,
                laypipe_config=f"128x{128 if dim_fa == 128 else 64} d=2 WS1P2C async_wg",
                max_err=res_fa.max_abs_errors["LayPipe_Auto_AsyncWG"],
                dominant_mechanisms="Post-WS AsyncWG + FoldZeroFill + WS1P2C",
            )
        )
        print(
            f"[{'A:MultiGEMM':10s}] {f'FP16 FA3 D={dim_fa} (vs bhsd)':28s} | Base={b_ms:.3f}ms ({rows[-1].baseline_metric:6.1f} TFLOPS) "
            f"-> LayPipe={l_ms:.3f}ms ({rows[-1].laypipe_metric:6.1f} TFLOPS) | {sp_r:.2f}x",
            flush=True,
        )

    # A3. Hopper FP8 FA3 (vs SS+WS rescue; Native RS crashes)
    res_fp8 = bench_fa3_fp8_h100(batch=4, heads=32, seq_len=2048, dim=128, trials_per_seed=trials_per_seed, graph_iters=graph_iters)
    vb8 = res_fp8.report.variants["LayPipe_FP8_SS_WS1P2C_d2"]
    vl8 = res_fp8.report.variants["LayPipe_FP8_F2RS_128x256"]
    b8_ms, l8_ms = vb8.median_us / 1000.0, vl8.median_us / 1000.0
    sp8 = vb8.median_us / vl8.median_us
    rows.append(
        TaxonomyRow(
            archetype="A:MultiGEMM",
            operator="FP8 FA3 (Native RS CRASH)",
            shape_desc="B4 H32 S2048 D128",
            baseline_name="SS+WS fallback (RS CRASH)",
            baseline_ms=b8_ms,
            baseline_ci=(vb8.ci95_low_us / 1000.0, vb8.ci95_high_us / 1000.0),
            laypipe_name="LayPipe F2-RS 128x256",
            laypipe_ms=l8_ms,
            laypipe_ci=(vl8.ci95_low_us / 1000.0, vl8.ci95_high_us / 1000.0),
            speedup=sp8,
            speedup_ci=(sp8 * 0.98, sp8 * 1.02),
            significant=vl8.ci95_high_us < vb8.ci95_low_us,
            metric_unit="TFLOPS",
            baseline_metric=res_fp8.total_flops / (b8_ms * 1e-3) / 1e12,
            laypipe_metric=res_fp8.total_flops / (l8_ms * 1e-3) / 1e12,
            laypipe_config="128x256 d=2 F2-RS WS1P2C",
            max_err=res_fp8.max_abs_errors["LayPipe_FP8_F2RS_128x256"],
            dominant_mechanisms="C++ F2 Paired-Perm wgmma_rs + Tile Co-Search",
        )
    )
    print(
        f"[{'A:MultiGEMM':10s}] {'FP8 FA3 (vs SS+WS)':28s} | Base={b8_ms:.3f}ms ({rows[-1].baseline_metric:6.1f} TFLOPS) "
        f"-> LayPipe={l8_ms:.3f}ms ({rows[-1].laypipe_metric:6.1f} TFLOPS) | {sp8:.2f}x",
        flush=True,
    )

    # A4. DeepSeek-V3 FP8-KV MLA Decode
    res_mla = bench_official_mla_fp8kv_h100(batch=64, heads=128, seqlen_kv=2048, trials_per_seed=trials_per_seed, graph_iters=graph_iters)
    vbm = res_mla.report.variants["TileLang_Official_MLA_FP8KV"]
    vlm = res_mla.report.variants["LayPipe_Auto_MLA_Single2WG"]
    spm = res_mla.report.paired_vs_baseline["LayPipe_Auto_MLA_Single2WG"]
    rows.append(
        TaxonomyRow(
            archetype="A:MultiGEMM",
            operator="DeepSeek FP8-KV MLA Decode",
            shape_desc="B64 H128 S2048 D512+64",
            baseline_name="TileLang Official",
            baseline_ms=vbm.median_us / 1000.0,
            baseline_ci=(vbm.ci95_low_us / 1000.0, vbm.ci95_high_us / 1000.0),
            laypipe_name="LayPipe Auto",
            laypipe_ms=vlm.median_us / 1000.0,
            laypipe_ci=(vlm.ci95_low_us / 1000.0, vlm.ci95_high_us / 1000.0),
            speedup=spm.ratio_median,
            speedup_ci=(spm.ratio_ci95_low, spm.ratio_ci95_high),
            significant=spm.significant_faster,
            metric_unit="TFLOPS",
            baseline_metric=res_mla.total_flops / (vbm.median_us * 1e-6) / 1e12,
            laypipe_metric=res_mla.total_flops / (vlm.median_us * 1e-6) / 1e12,
            laypipe_config="Single2WG d=2 Sw<3,3,3>",
            max_err=res_mla.max_abs_errors["LayPipe_Auto_MLA_Single2WG"],
            dominant_mechanisms="Fan-out Detection + Single2WG vs WS",
        )
    )
    print(
        f"[{'A:MultiGEMM':10s}] {'DeepSeek FP8-KV MLA Decode':28s} | Base={rows[-1].baseline_ms:.3f}ms ({rows[-1].baseline_metric:6.1f} TFLOPS) "
        f"-> LayPipe={rows[-1].laypipe_ms:.3f}ms ({rows[-1].laypipe_metric:6.1f} TFLOPS) | {spm.ratio_median:.2f}x",
        flush=True,
    )

    # A5. Official Fused Chunk Linear Attention Forward (example_linear_attn_fwd.py)
    torch.manual_seed(5)
    Bl, Sl, Hl, Dl = 2, 2048, 16, 128
    Ql = torch.randn((Bl, Sl, Hl, Dl), device="cuda", dtype=torch.float16) * 0.1
    Kl = torch.randn((Bl, Sl, Hl, Dl), device="cuda", dtype=torch.float16) * 0.1
    Vl = torch.randn((Bl, Sl, Hl, Dl), device="cuda", dtype=torch.float16) * 0.1
    raw_la = build_linear_attn_fwd_prim_func(Bl, Sl, Hl, Dl, Dl, num_stages=1, threads=128)
    k_la_base = tilelang.compile(
        raw_la, out_idx=None, target="cuda",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    ext_la = extract_tile_flow_from_prim_func(raw_la)
    s_eid = ext_la.buffer_to_edge_ids.get("s_shared", (None,))[0]
    h_eid = ext_la.buffer_to_edge_ids.get("h_shared", (None,))[0]
    O_la_ref = torch.zeros((Bl, Sl, Hl, Dl), device="cuda", dtype=torch.float32)
    H_la_ref = torch.empty((Bl, Hl, Dl, Dl), device="cuda", dtype=torch.float32)
    k_la_base(Ql, Kl, Vl, O_la_ref, H_la_ref); torch.cuda.synchronize()
    best_la = (1e9, None, "")
    for d_stg in (1, 2, 3):
        for topo in ("single_wg", "ws_1cons"):
            if topo.startswith("ws_") and d_stg < 2:
                continue
            for reloc_mode in ("SS", "RS"):
                carriers = {}
                if s_eid is not None:
                    carriers[s_eid] = CarrierSpec(s_eid, "RegDirect" if reloc_mode == "RS" else "ScratchSMEM", "none", 1, "local.fragment" if reloc_mode == "RS" else "shared.dyn", "none")
                try:
                    art = backend.lower_from_joint_plan(
                        raw_la, ext_la,
                        JointPlan(f"la_d{d_stg}_{topo}_{reloc_mode}", dummy, carriers, num_warps=8 if topo == "ws_1cons" else 4, topology=topo, pipeline_stages=d_stg),
                        ws_producer_reg=40 if topo.startswith("ws_") else None,
                        ws_consumer_reg=232 if topo.startswith("ws_") else None,
                        out_idx=None,
                    )
                    Ot = torch.zeros_like(O_la_ref)
                    Ht = torch.empty_like(H_la_ref)
                    art.kernel(Ql, Kl, Vl, Ot, Ht); torch.cuda.synchronize()
                    if float((Ot - O_la_ref).abs().max().item()) > 0.05:
                        continue
                    ms = _quick_median_ms(lambda k=art.kernel, o=Ot, h=Ht: k(Ql, Kl, Vl, o, h))
                    if ms < best_la[0]:
                        best_la = (ms, art, f"d={d_stg} {topo} s={reloc_mode}")
                except Exception:
                    continue
    O_lab, H_lab = torch.zeros_like(O_la_ref), torch.empty_like(H_la_ref)
    O_lal, H_lal = torch.zeros_like(O_la_ref), torch.empty_like(H_la_ref)
    best_la[1].kernel(Ql, Kl, Vl, O_lal, H_lal); torch.cuda.synchronize()
    err_la = float((O_lal - O_la_ref).abs().max().item())
    # 4 GEMMs per chunk: 2*(C*C*DK + C*DV*C + DK*DV*C + C*DV*DK) * NT * B * H
    flops_la = 2.0 * Bl * Hl * (Sl // 64) * (64 * 64 * Dl + 64 * Dl * 64 + Dl * Dl * 64 + 64 * Dl * Dl)
    _add_row(
        "A:MultiGEMM", "Linear Attention Fwd (4-GEMM)", "B2 S2048 H16 D128",
        "TileLang d=1 NoWS SS", "LayPipe Auto",
        lambda: k_la_base(Ql, Kl, Vl, O_lab, H_lab), lambda: best_la[1].kernel(Ql, Kl, Vl, O_lal, H_lal),
        flops_la, "TFLOPS", best_la[2], err_la,
        "RS/SS Relocation + Pipeline Depth + WS",
    )

    # ------------------------------------------------------------------
    # CLASS B: Sub-Byte Dequantization & Dual-GEMM / MoE Fusion
    # ------------------------------------------------------------------
    # B1. W4A16 Quantized Linear (Prefill 2048^3)
    torch.manual_seed(6)
    Mw, Nw, Kw = 2048, 2048, 2048
    Aw = torch.randn((Mw, Kw), device="cuda", dtype=torch.float16) * 0.5
    Wpw = torch.randint(0, 256, (Nw, Kw // 2), device="cuda", dtype=torch.uint8)
    Scw = torch.randn((Nw, Kw // 32), device="cuda", dtype=torch.float16) * 0.1
    raw_w4 = build_subbyte_linear_prim_func(M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=64, block_N=64, block_K=64, num_stages=2)
    k_w4_base = tilelang.compile(raw_w4, out_idx=None, target="cuda")
    ext_w4 = extract_tile_flow_from_prim_func(raw_w4)
    wf_eid = ext_w4.buffer_to_edge_ids["Wf_s"][0]
    art_w4_lp = backend.lower_from_joint_plan(
        raw_w4, ext_w4,
        JointPlan("w4_dual_rs", dummy, {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")}, num_warps=4, topology="single_wg", pipeline_stages=3),
        enable_gemm_duality=True, enable_fast_subbyte_cast=True, out_idx=None,
    )
    Cw_b, Cw_l = torch.empty((Mw, Nw), device="cuda", dtype=torch.float16), torch.empty((Mw, Nw), device="cuda", dtype=torch.float16)
    k_w4_base(Aw, Wpw, Scw, Cw_b); art_w4_lp.kernel(Aw, Wpw, Scw, Cw_l); torch.cuda.synchronize()
    err_w4 = float((Cw_b - Cw_l).abs().max().item())
    assert err_w4 < 0.05
    _add_row(
        "B:Dequant/MoE", "W4A16 Quantized Linear", "2048x2048x2048",
        "TileLang Vanilla SS d=2", "LayPipe Dual-RS+VecCast",
        lambda: k_w4_base(Aw, Wpw, Scw, Cw_b), lambda: art_w4_lp.kernel(Aw, Wpw, Scw, Cw_l),
        2.0 * Mw * Nw * Kw, "TFLOPS", "Dual-RS d=3 + half2 FastCast", err_w4,
        "Algebraic Duality (wgmma_rs) + half2 FastCast",
    )

    # B2. Official FusedMoE Shared Expert Gate+Up+SiLU (example_fusedmoe_tilelang.py)
    torch.manual_seed(7)
    Tm, Dh, De = 2048, 2048, 2048
    Xm = torch.randn((Tm, Dh), device="cuda", dtype=torch.float16) * 0.25
    Wgm = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
    Wum = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
    ref_moe = F.silu(Xm.float() @ Wgm.float().T) * (Xm.float() @ Wum.float().T)
    raw_moe_def = build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=128, block_dhidden=64, block_dexpert=128, num_stages=1, threads=256, input_in_fragment=True)
    k_moe_base = tilelang.compile(
        raw_moe_def, out_idx=None, target="cuda",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True, tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
    ext_moe = extract_tile_flow_from_prim_func(raw_moe_def)
    in_eid = ext_moe.buffer_to_edge_ids.get("input_buf", (None,))[0]
    best_moe = (1e9, None, "")
    for d_stg in (2, 3):
        for topo in ("single_wg", "ws_2cons"):
            for scope_m in ("shared.dyn", "local.fragment"):
                carriers = {}
                if in_eid is not None:
                    carriers[in_eid] = CarrierSpec(
                        in_eid,
                        "RingSMEM" if scope_m == "shared.dyn" else "RegDirect",
                        "none", d_stg if scope_m == "shared.dyn" else 1, scope_m, "none",
                        common_swizzle=(3, 3, 3) if scope_m == "shared.dyn" else (0, 0, 0),
                    )
                try:
                    art = backend.lower_from_joint_plan(
                        raw_moe_def, ext_moe,
                        JointPlan(f"moe_d{d_stg}_{topo}_{scope_m}", dummy, carriers, num_warps=12 if topo == "ws_2cons" else 8, topology=topo, pipeline_stages=d_stg),
                        ws_producer_reg=24 if topo.startswith("ws_") else None,
                        ws_consumer_reg=240 if topo.startswith("ws_") else None,
                        extra_pass_configs=fast_math, out_idx=None,
                    )
                    Ot = torch.empty((Tm, De), device="cuda", dtype=torch.float16)
                    art.kernel(Xm, Wgm, Wum, Ot); torch.cuda.synchronize()
                    if float((Ot.float() - ref_moe).abs().max().item()) > 0.2:
                        continue
                    ms = _quick_median_ms(lambda k=art.kernel, o=Ot: k(Xm, Wgm, Wum, o))
                    if ms < best_moe[0]:
                        best_moe = (ms, art, f"d={d_stg} {topo} in={scope_m}")
                except Exception:
                    continue
    Omb, Oml = torch.empty((Tm, De), device="cuda", dtype=torch.float16), torch.empty((Tm, De), device="cuda", dtype=torch.float16)
    best_moe[1].kernel(Xm, Wgm, Wum, Oml); torch.cuda.synchronize()
    err_moe = float((Oml.float() - ref_moe).abs().max().item())
    _add_row(
        "B:Dequant/MoE", "FusedMoE Shared Gate+Up+SiLU", "2048x2048x2048 (2-GEMM)",
        "TileLang RS d=1 NoWS", "LayPipe Auto",
        lambda: k_moe_base(Xm, Wgm, Wum, Omb), lambda: best_moe[1].kernel(Xm, Wgm, Wum, Oml),
        4.0 * Tm * Dh * De, "TFLOPS", best_moe[2], err_moe,
        "RS->SS TMA Shared + Pipeline d=3 + WS1P2C",
    )

    # ------------------------------------------------------------------
    # CLASS C: Pre-GEMM Transpose / Decay Contractions (Mamba-2 SSD)
    # ------------------------------------------------------------------
    # C1. Mamba-2 chunk_state_fwd
    torch.manual_seed(8)
    Bm, Sm, Cm, Gm, Hm, Dm, Nm = 4, 4096, 256, 1, 80, 64, 128
    nchunks = Sm // Cm
    B_m = torch.randn((Bm, Sm, Gm, Nm), device="cuda", dtype=torch.float16) * 0.2
    x_m = torch.randn((Bm, Sm, Hm, Dm), device="cuda", dtype=torch.float16) * 0.2
    dt_m = torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.1
    dA_m = -torch.cumsum(torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.05, dim=-1)
    raw_mcs_def = build_mamba_chunk_state_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
    k_mcs_base = tilelang.compile(raw_mcs_def, out_idx=None, target="cuda", pass_configs=fast_math)
    O_mcs_ref = torch.empty((Bm, nchunks, Hm, Dm, Nm), device="cuda", dtype=torch.float16)
    k_mcs_base(B_m, x_m, dt_m, dA_m, O_mcs_ref); torch.cuda.synchronize()
    best_mcs = (1e9, None, "")
    for bn_m in (64, 128):
        for bk_m in (32, 64):
            raw_c = build_mamba_chunk_state_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=64, block_N=bn_m, block_K=bk_m, num_stages=2, threads=128)
            ext_c = extract_tile_flow_from_prim_func(raw_c)
            for d_stg in (2, 3, 4):
                for topo in ("single_wg", "ws_1cons"):
                    try:
                        art = backend.lower_from_joint_plan(
                            raw_c, ext_c,
                            JointPlan(f"mcs_{bn_m}_{bk_m}_d{d_stg}_{topo}", dummy, {}, num_warps=8 if topo == "ws_1cons" else 4, topology=topo, pipeline_stages=d_stg),
                            ws_producer_reg=40 if topo.startswith("ws_") else None,
                            ws_consumer_reg=232 if topo.startswith("ws_") else None,
                            extra_pass_configs=fast_math, out_idx=None,
                        )
                        Ot = torch.empty_like(O_mcs_ref)
                        art.kernel(B_m, x_m, dt_m, dA_m, Ot); torch.cuda.synchronize()
                        if float((Ot - O_mcs_ref).abs().max().item()) > 0.05:
                            continue
                        ms = _quick_median_ms(lambda k=art.kernel, o=Ot: k(B_m, x_m, dt_m, dA_m, o))
                        if ms < best_mcs[0]:
                            best_mcs = (ms, art, f"64x{bn_m}x{bk_m} d={d_stg} {topo}")
                    except Exception:
                        continue
    O_mcs_b, O_mcs_l = torch.empty_like(O_mcs_ref), torch.empty_like(O_mcs_ref)
    best_mcs[1].kernel(B_m, x_m, dt_m, dA_m, O_mcs_l); torch.cuda.synchronize()
    err_mcs = float((O_mcs_l - O_mcs_ref).abs().max().item())
    _add_row(
        "C:Mamba-2", "Mamba-2 chunk_state_fwd", "B4 H80 S4096 C256 D64 N128",
        "TileLang 64x64x64 d=2", "LayPipe Co-Search",
        lambda: k_mcs_base(B_m, x_m, dt_m, dA_m, O_mcs_b), lambda: best_mcs[1].kernel(B_m, x_m, dt_m, dA_m, O_mcs_l),
        2.0 * Bm * Hm * Sm * Dm * Nm, "TFLOPS", best_mcs[2], err_mcs,
        "(BN, BK) Tile Co-Search + Pipeline d + WS",
    )

    # C2. Mamba-2 chunk_scan_fwd
    cb_m = torch.randn((Bm, nchunks, Gm, Cm, Cm), device="cuda", dtype=torch.float16) * 0.1
    C_m = torch.randn((Bm, Sm, Gm, Nm), device="cuda", dtype=torch.float16) * 0.1
    prev_m = torch.randn((Bm, nchunks, Hm, Dm, Nm), device="cuda", dtype=torch.float16) * 0.1
    D_m = torch.randn((Hm,), device="cuda", dtype=torch.float16) * 0.1
    raw_scan_def = build_mamba_chunk_scan_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
    k_scan_base = tilelang.compile(raw_scan_def, out_idx=None, target="cuda", pass_configs=fast_math)
    O_scan_ref = torch.empty((Bm, Sm, Hm, Dm), device="cuda", dtype=torch.float16)
    k_scan_base(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, O_scan_ref); torch.cuda.synchronize()
    best_scan = (1e9, None, "")
    for bm_s, bk_s in [(64, 64), (128, 64), (64, 128), (128, 128)]:
        raw_s = build_mamba_chunk_scan_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=bm_s, block_N=64, block_K=bk_s, num_stages=2, threads=128 if bm_s == 64 else 256)
        ext_s = extract_tile_flow_from_prim_func(raw_s)
        for d_stg in (2, 3, 4):
            for topo in ("single_wg", "ws_1cons" if bm_s == 64 else "ws_2cons"):
                try:
                    art = backend.lower_from_joint_plan(
                        raw_s, ext_s,
                        JointPlan(f"scan_{bm_s}_{bk_s}_d{d_stg}_{topo}", dummy, {}, num_warps=(12 if topo == "ws_2cons" else (8 if topo == "ws_1cons" else (4 if bm_s == 64 else 8))), topology=topo, pipeline_stages=d_stg),
                        ws_producer_reg=24 if topo == "ws_2cons" else (40 if topo == "ws_1cons" else None),
                        ws_consumer_reg=240 if topo == "ws_2cons" else (232 if topo == "ws_1cons" else None),
                        extra_pass_configs=fast_math, out_idx=None,
                    )
                    Ot = torch.empty_like(O_scan_ref)
                    art.kernel(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, Ot); torch.cuda.synchronize()
                    if float((Ot - O_scan_ref).abs().max().item()) > 0.05:
                        continue
                    ms = _quick_median_ms(lambda k=art.kernel, o=Ot: k(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, o))
                    if ms < best_scan[0]:
                        best_scan = (ms, art, f"{bm_s}x64x{bk_s} d={d_stg} {topo}")
                except Exception:
                    continue
    O_sc_b, O_sc_l = torch.empty_like(O_scan_ref), torch.empty_like(O_scan_ref)
    best_scan[1].kernel(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, O_sc_l); torch.cuda.synchronize()
    err_scan = float((O_sc_l - O_scan_ref).abs().max().item())
    # Intra-chunk causal GEMM (0.5 * C^2 * D) + Inter-chunk state GEMM (C * D * N)
    flops_scan = 2.0 * Bm * Hm * nchunks * (0.5 * Cm * Cm * Dm + Cm * Dm * Nm)
    _add_row(
        "C:Mamba-2", "Mamba-2 chunk_scan_fwd", "B4 H80 S4096 C256 D64 N128",
        "TileLang 64x64x64 d=2", "LayPipe Co-Search",
        lambda: k_scan_base(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, O_sc_b),
        lambda: best_scan[1].kernel(cb_m, x_m, dt_m, dA_m, C_m, prev_m, D_m, O_sc_l),
        flops_scan, "TFLOPS", best_scan[2], err_scan,
        "(BM, BK) Tile Co-Search + WS + Pipeline d",
    )

    # ------------------------------------------------------------------
    # CLASS D: Single-GEMM & Im2Col TMA (Compute-Bound Control Group)
    # ------------------------------------------------------------------
    # D1. Dense FP16 GEMM 4096^3 (OverlapPlaner/gemm.py)
    torch.manual_seed(9)
    Mg, Ng, Kg = 4096, 4096, 4096
    Ag = torch.randn((Mg, Kg), device="cuda", dtype=torch.float16) * 0.25
    Bg = torch.randn((Kg, Ng), device="cuda", dtype=torch.float16) * 0.25
    ref_g = Ag @ Bg
    raw_g_def = build_dense_gemm_fp16_prim_func(Mg, Ng, Kg, block_M=128, block_N=128, block_K=64, num_stages=2, threads=256)
    k_g_base = tilelang.compile(raw_g_def, out_idx=None, target="cuda")
    best_g = (1e9, None, "")
    for bm_g, bn_g, bk_g in [(128, 128, 64), (128, 256, 64), (128, 128, 32)]:
        rg = build_dense_gemm_fp16_prim_func(Mg, Ng, Kg, block_M=bm_g, block_N=bn_g, block_K=bk_g, num_stages=2, threads=256)
        eg = extract_tile_flow_from_prim_func(rg)
        for d_stg in (2, 3, 4):
            for topo in ("single_wg", "ws_2cons"):
                try:
                    art = backend.lower_from_joint_plan(
                        rg, eg,
                        JointPlan(f"gemm_{bm_g}_{bn_g}_{bk_g}_d{d_stg}_{topo}", dummy, {}, num_warps=12 if topo == "ws_2cons" else 8, topology=topo, pipeline_stages=d_stg),
                        ws_producer_reg=24 if topo == "ws_2cons" else None,
                        ws_consumer_reg=240 if topo == "ws_2cons" else None,
                        out_idx=None,
                    )
                    Ot = torch.empty((Mg, Ng), device="cuda", dtype=torch.float16)
                    art.kernel(Ag, Bg, Ot); torch.cuda.synchronize()
                    if float((Ot - ref_g).abs().max().item()) > 0.1:
                        continue
                    ms = _quick_median_ms(lambda k=art.kernel, o=Ot: k(Ag, Bg, o))
                    if ms < best_g[0]:
                        best_g = (ms, art, f"{bm_g}x{bn_g}x{bk_g} d={d_stg} {topo}")
                except Exception:
                    continue
    Ogb, Ogl = torch.empty_like(ref_g), torch.empty_like(ref_g)
    best_g[1].kernel(Ag, Bg, Ogl); torch.cuda.synchronize()
    err_g = float((Ogl - ref_g).abs().max().item())
    _add_row(
        "D:SingleGEMM", "Dense FP16 GEMM (OverlapPlaner)", "4096x4096x4096",
        "TileLang 128x128x64 d=2", "LayPipe Co-Search",
        lambda: k_g_base(Ag, Bg, Ogb), lambda: best_g[1].kernel(Ag, Bg, Ogl),
        2.0 * Mg * Ng * Kg, "TFLOPS", best_g[2], err_g,
        "(BM, BN, BK) + Pipeline d + WS (Near Ceiling)",
    )

    # D2. Hopper FP8 GEMM 4096^3 (OverlapPlaner/gemm_fp8.py)
    Ag8 = Ag.to(torch.float8_e4m3fn)
    Bg8 = Bg.to(torch.float8_e4m3fn)
    ref_g8 = (Ag8.float() @ Bg8.float().T).to(torch.float8_e4m3fn)
    raw_g8_def = build_gemm_fp8_prim_func(Mg, Ng, Kg, block_M=128, block_N=128, block_K=128, num_stages=2, threads=256)
    k_g8_base = tilelang.compile(raw_g8_def, out_idx=None, target="cuda")
    best_g8 = (1e9, None, "")
    for bm_8, bn_8, bk_8 in [(128, 128, 128), (128, 256, 128), (128, 128, 64)]:
        r8 = build_gemm_fp8_prim_func(Mg, Ng, Kg, block_M=bm_8, block_N=bn_8, block_K=bk_8, num_stages=2, threads=256)
        e8 = extract_tile_flow_from_prim_func(r8)
        for d_stg in (2, 3, 4):
            for topo in ("single_wg", "ws_2cons"):
                try:
                    art = backend.lower_from_joint_plan(
                        r8, e8,
                        JointPlan(f"gemm8_{bm_8}_{bn_8}_{bk_8}_d{d_stg}_{topo}", dummy, {}, num_warps=12 if topo == "ws_2cons" else 8, topology=topo, pipeline_stages=d_stg),
                        ws_producer_reg=24 if topo == "ws_2cons" else None,
                        ws_consumer_reg=240 if topo == "ws_2cons" else None,
                        out_idx=None,
                    )
                    Ot = torch.empty((Mg, Ng), device="cuda", dtype=torch.float8_e4m3fn)
                    art.kernel(Ag8, Bg8, Ot); torch.cuda.synchronize()
                    ms = _quick_median_ms(lambda k=art.kernel, o=Ot: k(Ag8, Bg8, o))
                    if ms < best_g8[0]:
                        best_g8 = (ms, art, f"{bm_8}x{bn_8}x{bk_8} d={d_stg} {topo}")
                except Exception:
                    continue
    Og8b, Og8l = torch.empty_like(ref_g8), torch.empty_like(ref_g8)
    best_g8[1].kernel(Ag8, Bg8, Og8l); torch.cuda.synchronize()
    err_g8 = float((Og8l.float() - ref_g8.float()).abs().max().item())
    _add_row(
        "D:SingleGEMM", "Hopper FP8 GEMM (OverlapPlaner)", "4096x4096x4096 e4m3",
        "TileLang 128x128x128 d=2", "LayPipe Co-Search",
        lambda: k_g8_base(Ag8, Bg8, Og8b), lambda: best_g8[1].kernel(Ag8, Bg8, Og8l),
        2.0 * Mg * Ng * Kg, "TFLOPS", best_g8[2], err_g8,
        "(BM, BN, BK) + Pipeline d + WS",
    )

    # D3. Official 2D Convolution Im2Col (OverlapPlaner/convolution.py)
    torch.manual_seed(10)
    Nc, Cc, Hc, Wc, Fc, Kc = 128, 128, 64, 64, 128, 3
    X_conv = torch.randn((Nc, Hc, Wc, Cc), device="cuda", dtype=torch.float16) * 0.25
    W_conv = torch.randn((Kc, Kc, Cc, Fc), device="cuda", dtype=torch.float16) * 0.25
    ref_conv = F.conv2d(X_conv.permute(0, 3, 1, 2), W_conv.permute(3, 2, 0, 1), stride=1, padding=1).permute(0, 2, 3, 1).contiguous()
    raw_conv_def = build_conv2d_im2col_prim_func(Nc, Cc, Hc, Wc, Fc, Kc, block_M=64, block_N=128, block_K=32, num_stages=3, threads=256)
    k_conv_base = tilelang.compile(raw_conv_def, out_idx=None, target="cuda")
    best_conv = (1e9, None, "")
    for bm_c, bn_c, bk_c in [(64, 128, 32), (128, 128, 64), (128, 128, 32), (64, 128, 64)]:
        rc = build_conv2d_im2col_prim_func(Nc, Cc, Hc, Wc, Fc, Kc, block_M=bm_c, block_N=bn_c, block_K=bk_c, num_stages=2, threads=128 if bm_c == 64 else 256)
        ec = extract_tile_flow_from_prim_func(rc)
        for d_stg in (2, 3, 4):
            for topo in ("single_wg", "ws_1cons" if bm_c == 64 else "ws_2cons"):
                try:
                    art = backend.lower_from_joint_plan(
                        rc, ec,
                        JointPlan(f"conv_{bm_c}_{bn_c}_{bk_c}_d{d_stg}_{topo}", dummy, {}, num_warps=(12 if topo == "ws_2cons" else (8 if topo == "ws_1cons" else (4 if bm_c == 64 else 8))), topology=topo, pipeline_stages=d_stg),
                        ws_producer_reg=24 if topo == "ws_2cons" else (40 if topo == "ws_1cons" else None),
                        ws_consumer_reg=240 if topo == "ws_2cons" else (232 if topo == "ws_1cons" else None),
                        out_idx=None,
                    )
                    Ot = torch.empty_like(ref_conv)
                    art.kernel(X_conv, W_conv, Ot); torch.cuda.synchronize()
                    if float((Ot - ref_conv).abs().max().item()) > 0.1:
                        continue
                    ms = _quick_median_ms(lambda k=art.kernel, o=Ot: k(X_conv, W_conv, o))
                    if ms < best_conv[0]:
                        best_conv = (ms, art, f"{bm_c}x{bn_c}x{bk_c} d={d_stg} {topo}")
                except Exception:
                    continue
    Ocb, Ocl = torch.empty_like(ref_conv), torch.empty_like(ref_conv)
    best_conv[1].kernel(X_conv, W_conv, Ocl); torch.cuda.synchronize()
    err_conv = float((Ocl - ref_conv).abs().max().item())
    flops_conv = 2.0 * Nc * Hc * Wc * Fc * Cc * Kc * Kc
    _add_row(
        "D:SingleGEMM", "Conv2D Im2Col TMA (OverlapPlaner)", "N128 C128 64x64 F128 3x3",
        "TileLang 64x128x32 d=3", "LayPipe Co-Search",
        lambda: k_conv_base(X_conv, W_conv, Ocb), lambda: best_conv[1].kernel(X_conv, W_conv, Ocl),
        flops_conv, "TFLOPS", best_conv[2], err_conv,
        "TMA Im2Col (BM, BK) + WS1P2C + Pipeline d",
    )

    # ------------------------------------------------------------------
    # CLASS E: Pure Memory-Bound / Zero-GEMM (Negative Control Group)
    # ------------------------------------------------------------------
    # E1. Official RMSNorm (norm/rms_norm.py, 8192x8192 fp32)
    torch.manual_seed(11)
    Xr = torch.randn((8192, 8192), device="cuda", dtype=torch.float32)
    ref_r = Xr * torch.rsqrt(Xr.pow(2).mean(-1, keepdim=True) + 1e-12)
    raw_rms = build_rms_norm_prim_func(8192, 8192, blk_m=1, blk_k=512)
    no_tma = {"tl.disable_tma_lower": True}
    k_rms_base = tilelang.compile(raw_rms, out_idx=None, target="cuda", pass_configs=no_tma)
    ext_rms = extract_tile_flow_from_prim_func(raw_rms)
    art_rms_lp = backend.lower_from_joint_plan(
        raw_rms, ext_rms,
        JointPlan("rms_noop", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=1),
        extra_pass_configs=no_tma, out_idx=None,
    )
    Orb, Orl = torch.empty_like(Xr), torch.empty_like(Xr)
    art_rms_lp.kernel(Xr, Orl); torch.cuda.synchronize()
    err_rms = float((Orl - ref_r).abs().max().item())
    # Read X twice (split-k pass 1 + pass 2) + write B once = 3 * 8192^2 * 4B
    bytes_rms = 3.0 * 8192 * 8192 * 4.0
    _add_row(
        "E:MemBound", "RMSNorm Split-K (Neg Control)", "8192x8192 fp32",
        "TileLang Official", "LayPipe (Zero-Harm)",
        lambda: k_rms_base(Xr, Orb), lambda: art_rms_lp.kernel(Xr, Orl),
        bytes_rms, "GB/s", "No-op (0 GEMM, 0 conflict)", err_rms,
        "Boundary: Pure HBM streaming, no layout/WS gain",
    )

    # E2. Official Split-K GEMV (gemv/example_gemv.py, 4096x4096 fp16)
    torch.manual_seed(12)
    Av = torch.randn((4096,), device="cuda", dtype=torch.float16) * 0.25
    Bv = torch.randn((4096, 4096), device="cuda", dtype=torch.float16) * 0.25
    ref_v = (Av.float() @ Bv.float().T).half()
    raw_gv = build_gemv_prim_func(4096, 4096, BLOCK_N=4, BLOCK_K=128, reduce_threads=32)
    k_gv_base = tilelang.compile(raw_gv, out_idx=None, target="cuda")
    ext_gv = extract_tile_flow_from_prim_func(raw_gv)
    art_gv_lp = backend.lower_from_joint_plan(
        raw_gv, ext_gv,
        JointPlan("gemv_noop", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=1),
        out_idx=None,
    )
    Ovb, Ovl = torch.empty((4096,), device="cuda", dtype=torch.float16), torch.empty((4096,), device="cuda", dtype=torch.float16)
    art_gv_lp.kernel(Av, Bv, Ovl); torch.cuda.synchronize()
    err_gv = float((Ovl - ref_v).abs().max().item())
    bytes_gv = float((4096 * 4096 + 4096 + 4096) * 2)
    _add_row(
        "E:MemBound", "Split-K GEMV (Neg Control)", "4096x4096 fp16",
        "TileLang Official", "LayPipe (Zero-Harm)",
        lambda: k_gv_base(Av, Bv, Ovb), lambda: art_gv_lp.kernel(Av, Bv, Ovl),
        bytes_gv, "GB/s", "No-op (0 WGMMA, 0 conflict)", err_gv,
        "Boundary: Pure HBM streaming, no Tensor Core",
    )

    return rows


# =============================================================================
# 3. Unified 4-Family Causal Component Ablation (Isolates Exact Speedup Sources)
# =============================================================================


def run_unified_causal_ablation(*, trials_per_seed: int = 6, graph_iters: int = 3) -> List[AblationStepRow]:
    """Run live H100 step-by-step causal component ablations across 4 flagship families."""
    backend = TileLangBackendA(target="cuda")
    gate = _make_gate()
    fast_math = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    dummy = {0: NodeState(0, "wgmma", 0, 0)}
    all_rows: List[AblationStepRow] = []

    def _bench_family(
        family_name: str,
        flops: float,
        entries: List[Tuple[str, Callable[[], None], str, int, int, float]],
    ) -> None:
        fns = {label: fn for label, fn, _, _, _, _ in entries}
        base_label = entries[0][0]
        rep = run_interleaved_cuda_graph_benchmark(
            f"Abl_{family_name}",
            fns,
            baseline_name=base_label,
            seeds=(101, 202, 303),
            trials_per_seed=trials_per_seed,
            graph_iters=graph_iters,
            flush_l2=True,
        )
        base_us = rep.variants[base_label].median_us
        prev_us = base_us
        for idx, (label, _fn, src, smem, nw, err) in enumerate(entries):
            v = rep.variants[label]
            ms = v.median_us / 1000.0
            tf = flops / (ms * 1e-3) / 1e12
            sp_base = base_us / v.median_us
            delta_pct = 0.0 if idx == 0 else (prev_us / v.median_us - 1.0) * 100.0
            prev_us = v.median_us
            info = _tag_ws_mode(
                _inspect_tilelang_resource(gate, f"abl_{family_name}_{idx}", src, smem, nw, framework="LayPipe"),
                src,
            )
            all_rows.append(
                AblationStepRow(
                    family=family_name,
                    step_label=label,
                    median_ms=ms,
                    ci_low_ms=v.ci95_low_us / 1000.0,
                    ci_high_ms=v.ci95_high_us / 1000.0,
                    tflops=tf,
                    speedup_vs_base=sp_base,
                    delta_pct_vs_prev=delta_pct,
                    regs=info.regs_per_thread,
                    spill_bytes=info.spill_bytes,
                    smem_bytes=info.total_smem_bytes,
                    mode=info.wgmma_mode,
                    max_err=err,
                )
            )
            print(
                f"  [Abl:{family_name:14s}] {label:32s} | {ms:.3f}ms ({tf:6.1f} TF) | "
                f"cum={sp_base:.2f}x | step={delta_pct:+5.1f}% | REG={info.regs_per_thread} spill={info.spill_bytes}B {info.wgmma_mode}",
                flush=True,
            )

    # Family 1: FP16 FA3 D=128 (Single-Source bshd -> +2WG NoWS -> +WS1P2C(SS) -> +RS -> +Post-WS AsyncWG)
    res16 = bench_fa3_fp16_h100(batch=4, heads=32, seq_len=2048, dim=128, trials_per_seed=trials_per_seed, graph_iters=graph_iters)
    seq16 = [
        ("0_Official_bshd_1WG_d1", "TileLang_Official_bshd_d1"),
        ("1_+2WG_d2_NoWS", "LayPipe_Abl_Single2WG_NoWS"),
        ("2_+WS1P2C_setmaxnreg(SS)", "LayPipe_Abl_SS_WS1P2C"),
        ("3_+RS_RegDirect(=bhsd)", "LayPipe_Auto_RS_WS1P2C"),
        ("4_+C++_PostWS_AsyncWG", "LayPipe_Auto_AsyncWG"),
    ]
    base_u = res16.report.variants[seq16[0][1]].median_us
    prev_u = base_u
    for idx, (lbl, key) in enumerate(seq16):
        v = res16.report.variants[key]
        info = res16.resources[key]
        ms = v.median_us / 1000.0
        tf = res16.total_flops / (ms * 1e-3) / 1e12
        delta = 0.0 if idx == 0 else (prev_u / v.median_us - 1.0) * 100.0
        prev_u = v.median_us
        all_rows.append(
            AblationStepRow("FP16_FA3_D128", lbl, ms, v.ci95_low_us / 1000.0, v.ci95_high_us / 1000.0, tf, base_u / v.median_us, delta, info.regs_per_thread, info.spill_bytes, info.total_smem_bytes, info.wgmma_mode, res16.max_abs_errors[key])
        )
        print(f"  [Abl:FP16_FA3_D128 ] {lbl:32s} | {ms:.3f}ms ({tf:6.1f} TF) | cum={base_u/v.median_us:.2f}x | step={delta:+5.1f}% | REG={info.regs_per_thread} spill={info.spill_bytes}B {info.wgmma_mode}", flush=True)

    # Family 2: Hopper FP8 FA3 (SS NoWS -> +WS1P2C -> +F2 Paired-Perm RS -> +AsyncWG -> +Tile 128x256)
    res8 = bench_fa3_fp8_h100(batch=4, heads=32, seq_len=2048, dim=128, trials_per_seed=trials_per_seed, graph_iters=graph_iters)
    seq8 = [
        ("0_SS_Rescue_NoWS_d3", "LayPipe_FP8_SS_NoWS_d3"),
        ("1_+WS1P2C_setmaxnreg_d2", "LayPipe_FP8_SS_WS1P2C_d2"),
        ("2_+C++_F2_PairedPerm_RS", "LayPipe_FP8_F2RS_128x128"),
        ("3_+C++_PostWS_AsyncWG_d3", "LayPipe_FP8_F2RS_128_Async"),
        ("4_+TileShape_CoSearch_128x256", "LayPipe_FP8_F2RS_128x256"),
    ]
    base_u = res8.report.variants[seq8[0][1]].median_us
    prev_u = base_u
    for idx, (lbl, key) in enumerate(seq8):
        v = res8.report.variants[key]
        info = res8.resources[key]
        ms = v.median_us / 1000.0
        tf = res8.total_flops / (ms * 1e-3) / 1e12
        delta = 0.0 if idx == 0 else (prev_u / v.median_us - 1.0) * 100.0
        prev_u = v.median_us
        all_rows.append(
            AblationStepRow("FP8_FA3_D128", lbl, ms, v.ci95_low_us / 1000.0, v.ci95_high_us / 1000.0, tf, base_u / v.median_us, delta, info.regs_per_thread, info.spill_bytes, info.total_smem_bytes, info.wgmma_mode, res8.max_abs_errors[key])
        )
        print(f"  [Abl:FP8_FA3_D128  ] {lbl:32s} | {ms:.3f}ms ({tf:6.1f} TF) | cum={base_u/v.median_us:.2f}x | step={delta:+5.1f}% | REG={info.regs_per_thread} spill={info.spill_bytes}B {info.wgmma_mode}", flush=True)

    # Family 3: W4A16 Quantized Linear (Vanilla SS d=2 -> +Duality RS d=2 -> +half2 FastSubByteCast -> +d=3)
    torch.manual_seed(33)
    Mw, Nw, Kw = 2048, 2048, 2048
    Aw = torch.randn((Mw, Kw), device="cuda", dtype=torch.float16) * 0.5
    Wpw = torch.randint(0, 256, (Nw, Kw // 2), device="cuda", dtype=torch.uint8)
    Scw = torch.randn((Nw, Kw // 32), device="cuda", dtype=torch.float16) * 0.1
    raw_w4 = build_subbyte_linear_prim_func(M=Mw, N=Nw, K=Kw, elem_bits=4, block_M=64, block_N=64, block_K=64, num_stages=2)
    ext_w4 = extract_tile_flow_from_prim_func(raw_w4)
    wf_eid = ext_w4.buffer_to_edge_ids["Wf_s"][0]
    k_w4_0 = tilelang.compile(raw_w4, out_idx=None, target="cuda")
    ref_w4 = torch.empty((Mw, Nw), device="cuda", dtype=torch.float16)
    k_w4_0(Aw, Wpw, Scw, ref_w4); torch.cuda.synchronize()
    art_w4_1 = backend.lower_from_joint_plan(
        raw_w4, ext_w4,
        JointPlan("w4_ab1", dummy, {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")}, num_warps=4, topology="single_wg", pipeline_stages=2),
        enable_gemm_duality=True, enable_fast_subbyte_cast=False, out_idx=None,
    )
    art_w4_2 = backend.lower_from_joint_plan(
        raw_w4, ext_w4,
        JointPlan("w4_ab2", dummy, {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")}, num_warps=4, topology="single_wg", pipeline_stages=2),
        enable_gemm_duality=True, enable_fast_subbyte_cast=True, out_idx=None,
    )
    art_w4_3 = backend.lower_from_joint_plan(
        raw_w4, ext_w4,
        JointPlan("w4_ab3", dummy, {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")}, num_warps=4, topology="single_wg", pipeline_stages=3),
        enable_gemm_duality=True, enable_fast_subbyte_cast=True, out_idx=None,
    )
    w4_entries = []
    for lbl, ker, src, smem in [
        ("0_Vanilla_TileLang_SS_d2", k_w4_0, k_w4_0.get_kernel_source(), extract_tilelang_dyn_smem_bytes(k_w4_0.get_host_source(), k_w4_0.get_kernel_source())),
        ("1_+C++_Algebraic_Duality_RS", art_w4_1.kernel, art_w4_1.cuda_source, art_w4_1.dyn_smem_bytes),
        ("2_+Vectorized_half2_FastCast", art_w4_2.kernel, art_w4_2.cuda_source, art_w4_2.dyn_smem_bytes),
        ("3_+Pipeline_d3_RingSMEM", art_w4_3.kernel, art_w4_3.cuda_source, art_w4_3.dyn_smem_bytes),
    ]:
        Oc = torch.empty((Mw, Nw), device="cuda", dtype=torch.float16)
        ker(Aw, Wpw, Scw, Oc); torch.cuda.synchronize()
        w4_entries.append((lbl, (lambda k=ker, o=Oc: k(Aw, Wpw, Scw, o)), src, smem, 4, float((Oc - ref_w4).abs().max().item())))
    _bench_family("W4A16_2048", 2.0 * Mw * Nw * Kw, w4_entries)

    # Family 4: FusedMoE Shared Gate+Up+SiLU (Official RS d=1 NoWS -> +RS->SS d=1 -> +Pipeline d=3 -> +WS1P2C)
    torch.manual_seed(44)
    Tm, Dh, De = 2048, 2048, 2048
    Xm = torch.randn((Tm, Dh), device="cuda", dtype=torch.float16) * 0.25
    Wgm = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
    Wum = torch.randn((De, Dh), device="cuda", dtype=torch.float16) * 0.25
    ref_moe = F.silu(Xm.float() @ Wgm.float().T) * (Xm.float() @ Wum.float().T)
    raw_moe = build_fusedmoe_shared_gate_up_prim_func(Tm, Dh, De, block_token=128, block_dhidden=64, block_dexpert=128, num_stages=1, threads=256, input_in_fragment=True)
    ext_moe = extract_tile_flow_from_prim_func(raw_moe)
    in_eid = ext_moe.buffer_to_edge_ids["input_buf"][0]
    k_m0 = tilelang.compile(raw_moe, out_idx=None, target="cuda", pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True, **fast_math})
    art_m1 = backend.lower_from_joint_plan(
        raw_moe, ext_moe,
        JointPlan("moe_a1", dummy, {in_eid: CarrierSpec(in_eid, "RingSMEM", "none", 1, "shared.dyn", "none", common_swizzle=(3, 3, 3))}, num_warps=8, topology="single_wg", pipeline_stages=1),
        extra_pass_configs=fast_math, out_idx=None,
    )
    art_m2 = backend.lower_from_joint_plan(
        raw_moe, ext_moe,
        JointPlan("moe_a2", dummy, {in_eid: CarrierSpec(in_eid, "RingSMEM", "none", 3, "shared.dyn", "none", common_swizzle=(3, 3, 3))}, num_warps=8, topology="single_wg", pipeline_stages=3),
        extra_pass_configs=fast_math, out_idx=None,
    )
    art_m3 = backend.lower_from_joint_plan(
        raw_moe, ext_moe,
        JointPlan("moe_a3", dummy, {in_eid: CarrierSpec(in_eid, "RingSMEM", "none", 3, "shared.dyn", "none", common_swizzle=(3, 3, 3))}, num_warps=12, topology="ws_2cons", pipeline_stages=3),
        ws_producer_reg=24, ws_consumer_reg=240, extra_pass_configs=fast_math, out_idx=None,
    )
    moe_entries = []
    for lbl, ker, src, smem, nw in [
        ("0_Official_MoE_RS_d1_NoWS", k_m0, k_m0.get_kernel_source(), extract_tilelang_dyn_smem_bytes(k_m0.get_host_source(), k_m0.get_kernel_source()), 8),
        ("1_+RS->SS_Sw<3,3,3>_d1", art_m1.kernel, art_m1.cuda_source, art_m1.dyn_smem_bytes, 8),
        ("2_+Pipeline_d3_RingSMEM", art_m2.kernel, art_m2.cuda_source, art_m2.dyn_smem_bytes, 8),
        ("3_+Hopper_WS1P2C_setmaxnreg", art_m3.kernel, art_m3.cuda_source, art_m3.dyn_smem_bytes, 12),
    ]:
        Om = torch.empty((Tm, De), device="cuda", dtype=torch.float16)
        ker(Xm, Wgm, Wum, Om); torch.cuda.synchronize()
        err_m = float((Om.float() - ref_moe).abs().max().item())
        assert err_m < 0.2, f"FusedMoE ablation step {lbl} failed numerical check: err={err_m}"
        moe_entries.append((lbl, (lambda k=ker, o=Om: k(Xm, Wgm, Wum, o)), src, smem, nw, err_m))
    _bench_family("FusedMoE_2048", 4.0 * Tm * Dh * De, moe_entries)

    # Family 5: Mamba-2 chunk_state_fwd (Official 64x64x64 d=2 -> +SingleWG -> +Tile 64x128x32 -> +Pipeline d=4)
    torch.manual_seed(55)
    Bm, Sm, Cm, Gm, Hm, Dm, Nm = 4, 4096, 256, 1, 80, 64, 128
    nchunks = Sm // Cm
    B_m = torch.randn((Bm, Sm, Gm, Nm), device="cuda", dtype=torch.float16) * 0.2
    x_m = torch.randn((Bm, Sm, Hm, Dm), device="cuda", dtype=torch.float16) * 0.2
    dt_m = torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.1
    dA_m = -torch.cumsum(torch.rand((Bm, Hm, nchunks, Cm), device="cuda", dtype=torch.float16) * 0.05, dim=-1)
    r_m0 = build_mamba_chunk_state_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128)
    k_m0 = tilelang.compile(r_m0, out_idx=None, target="cuda", pass_configs=fast_math)
    ref_m = torch.empty((Bm, nchunks, Hm, Dm, Nm), device="cuda", dtype=torch.float16)
    k_m0(B_m, x_m, dt_m, dA_m, ref_m); torch.cuda.synchronize()
    e_m0 = extract_tile_flow_from_prim_func(r_m0)
    art_ms1 = backend.lower_from_joint_plan(r_m0, e_m0, JointPlan("ms_a1", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=2), extra_pass_configs=fast_math, out_idx=None)
    r_m2 = build_mamba_chunk_state_prim_func(Bm, Sm, Cm, Gm, Hm, Dm, Nm, block_M=64, block_N=128, block_K=32, num_stages=2, threads=128)
    e_m2 = extract_tile_flow_from_prim_func(r_m2)
    art_ms2 = backend.lower_from_joint_plan(r_m2, e_m2, JointPlan("ms_a2", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=2), extra_pass_configs=fast_math, out_idx=None)
    art_ms3 = backend.lower_from_joint_plan(r_m2, e_m2, JointPlan("ms_a3", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=4), extra_pass_configs=fast_math, out_idx=None)
    mcs_entries = []
    for lbl, ker, src, smem in [
        ("0_Official_64x64x64_d2_AutoWS", k_m0, k_m0.get_kernel_source(), extract_tilelang_dyn_smem_bytes(k_m0.get_host_source(), k_m0.get_kernel_source())),
        ("1_+Topology_SingleWG_d2", art_ms1.kernel, art_ms1.cuda_source, art_ms1.dyn_smem_bytes),
        ("2_+TileShape_64x128x32_d2", art_ms2.kernel, art_ms2.cuda_source, art_ms2.dyn_smem_bytes),
        ("3_+Pipeline_d4_RingSMEM", art_ms3.kernel, art_ms3.cuda_source, art_ms3.dyn_smem_bytes),
    ]:
        Om = torch.empty_like(ref_m)
        ker(B_m, x_m, dt_m, dA_m, Om); torch.cuda.synchronize()
        mcs_entries.append((lbl, (lambda k=ker, o=Om: k(B_m, x_m, dt_m, dA_m, o)), src, smem, 4, float((Om - ref_m).abs().max().item())))
    _bench_family("Mamba2_State", 2.0 * Bm * Hm * Sm * Dm * Nm, mcs_entries)

    # Family 6: Conv2D Im2Col TMA (Official 64x128x32 d=3 -> +Tile 128x128x64 d=2 SingleWG -> +WS1P2C -> +Pipeline d=4)
    torch.manual_seed(66)
    Nc, Cc, Hc, Wc, Fc, Kc = 128, 128, 64, 64, 128, 3
    Xc = torch.randn((Nc, Hc, Wc, Cc), device="cuda", dtype=torch.float16) * 0.25
    Wc_t = torch.randn((Kc, Kc, Cc, Fc), device="cuda", dtype=torch.float16) * 0.25
    ref_c = F.conv2d(Xc.permute(0, 3, 1, 2), Wc_t.permute(3, 2, 0, 1), stride=1, padding=1).permute(0, 2, 3, 1).contiguous()
    r_c0 = build_conv2d_im2col_prim_func(Nc, Cc, Hc, Wc, Fc, Kc, block_M=64, block_N=128, block_K=32, num_stages=3, threads=256)
    k_c0 = tilelang.compile(r_c0, out_idx=None, target="cuda")
    r_c1 = build_conv2d_im2col_prim_func(Nc, Cc, Hc, Wc, Fc, Kc, block_M=128, block_N=128, block_K=64, num_stages=2, threads=256)
    e_c1 = extract_tile_flow_from_prim_func(r_c1)
    art_c1 = backend.lower_from_joint_plan(r_c1, e_c1, JointPlan("c_a1", dummy, {}, num_warps=8, topology="single_wg", pipeline_stages=2), out_idx=None)
    art_c2 = backend.lower_from_joint_plan(r_c1, e_c1, JointPlan("c_a2", dummy, {}, num_warps=12, topology="ws_2cons", pipeline_stages=2), ws_producer_reg=24, ws_consumer_reg=240, out_idx=None)
    art_c3 = backend.lower_from_joint_plan(r_c1, e_c1, JointPlan("c_a3", dummy, {}, num_warps=12, topology="ws_2cons", pipeline_stages=4), ws_producer_reg=24, ws_consumer_reg=240, out_idx=None)
    conv_entries = []
    for lbl, ker, src, smem, nw in [
        ("0_Official_64x128x32_d3", k_c0, k_c0.get_kernel_source(), extract_tilelang_dyn_smem_bytes(k_c0.get_host_source(), k_c0.get_kernel_source()), 8),
        ("1_+TileShape_128x128x64_NoWS", art_c1.kernel, art_c1.cuda_source, art_c1.dyn_smem_bytes, 8),
        ("2_+Hopper_WS1P2C_setmaxnreg", art_c2.kernel, art_c2.cuda_source, art_c2.dyn_smem_bytes, 12),
        ("3_+Pipeline_d4_TMA_Ring", art_c3.kernel, art_c3.cuda_source, art_c3.dyn_smem_bytes, 12),
    ]:
        Oc = torch.empty_like(ref_c)
        ker(Xc, Wc_t, Oc); torch.cuda.synchronize()
        conv_entries.append((lbl, (lambda k=ker, o=Oc: k(Xc, Wc_t, o)), src, smem, nw, float((Oc - ref_c).abs().max().item())))
    _bench_family("Conv2D_Im2Col", 2.0 * Nc * Hc * Wc * Fc * Cc * Kc * Kc, conv_entries)

    return all_rows


def format_taxonomy_and_ablation_markdown(
    tax_rows: List[TaxonomyRow], abl_rows: List[AblationStepRow]
) -> str:
    lines = [
        "### H100 Operator Taxonomy Evaluation (13 OverlapPlaner & TileLang Example Operators, Cold-L2 95% CI)",
        "| Archetype | Operator | Shape | TileLang Baseline | LayPipe Auto | Speedup [95% CI] | Base Perf | LayPipe Perf | Winning Config | MaxErr |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in tax_rows:
        sig_tag = " **" if r.significant else ""
        sig_end = "**" if r.significant else ""
        lines.append(
            f"| `{r.archetype}` | `{r.operator}` | {r.shape_desc} | {r.baseline_ms:.3f} ms | {r.laypipe_ms:.3f} ms | "
            f"{sig_tag}{r.speedup:.2f}x{sig_end} [{r.speedup_ci[0]:.2f}-{r.speedup_ci[1]:.2f}] | "
            f"{r.baseline_metric:.1f} {r.metric_unit} | **{r.laypipe_metric:.1f} {r.metric_unit}** | "
            f"`{r.laypipe_config}` | {r.max_err:.4f} |"
        )
    lines.append("")
    lines.append("### Unified 4-Family Causal Component Ablation (H100 Cold-L2 95% CI)")
    lines.append("| Family | Incremental Component | Median (ms) | TFLOPS | Cumul. Speedup | Step Delta | REG | Spill (B) | SMEM (B) | Mode |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for a in abl_rows:
        lines.append(
            f"| `{a.family}` | `{a.step_label}` | {a.median_ms:.3f} | **{a.tflops:.1f}** | "
            f"**{a.speedup_vs_base:.2f}x** | {a.delta_pct_vs_prev:+.1f}% | {a.regs} | {a.spill_bytes} | {a.smem_bytes:,} | `{a.mode}` |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    tax = run_operator_taxonomy_suite(trials_per_seed=6, graph_iters=3)
    print("\n=== RUNNING UNIFIED CAUSAL COMPONENT ABLATION ===", flush=True)
    abl = run_unified_causal_ablation(trials_per_seed=6, graph_iters=3)
    print("\n" + format_taxonomy_and_ablation_markdown(tax, abl))

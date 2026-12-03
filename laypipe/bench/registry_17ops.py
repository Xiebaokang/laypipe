"""17-Operator Benchmark Registry covering the complete LayPipe evaluation matrix."""

from __future__ import annotations

from dataclasses import dataclass

from laypipe.algebra import F2Matrix, HybridAddressMap, LinearLayout
from laypipe.ir import FlowEdge, FlowNode, TensorBoundaryAttr, TileFlowGraph
from laypipe.schedule import ScheduleSpaceConfig


@dataclass(frozen=True, slots=True)
class OperatorBenchmarkSpec:
    """Declarative specification for one operator in the 17-operator benchmark matrix."""

    op_index: int
    op_id: str
    category: str
    description: str
    expected_mechanism: str
    expected_stop_point: str  # Primary expected winning stop-point / behavior
    has_live_h100_kernel: bool
    graph: TileFlowGraph
    schedule_cfg: ScheduleSpaceConfig


def _row_major_layout(rows_bits: int, cols_bits: int, reg_cols: int = 3, lane_cols: int = 5) -> LinearLayout:
    total = rows_bits + cols_bits
    assert reg_cols + lane_cols == total
    return LinearLayout(
        in_dims={"reg": reg_cols, "lane": lane_cols},
        out_dims={"d0": rows_bits, "d1": cols_bits},
        matrix=F2Matrix.identity(total),
    )


def _transposed_layout(rows_bits: int, cols_bits: int, reg_cols: int = 3, lane_cols: int = 5) -> LinearLayout:
    total = rows_bits + cols_bits
    assert reg_cols + lane_cols == total
    cols = []
    for c in range(total):
        dst = (c + rows_bits) % total
        cols.append(1 << dst)
    return LinearLayout(
        in_dims={"reg": reg_cols, "lane": lane_cols},
        out_dims={"d0": rows_bits, "d1": cols_bits},
        matrix=F2Matrix(total, cols),
    )


def _make_standard_17_specs() -> tuple[OperatorBenchmarkSpec, ...]:
    specs: list[OperatorBenchmarkSpec] = []

    # 1. Standard BF16 GEMM (aligned baseline)
    fg1 = TileFlowGraph("op01_bf16_gemm")
    fg1.add_node(FlowNode(0, "A", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg1.add_node(FlowNode(1, "B", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("static_weight", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16, reuse_count_r=1024)))
    fg1.add_node(FlowNode(2, "wgmma", "wgmma", anchor_layout=_row_major_layout(4, 4)))
    fg1.add_edge(FlowEdge(0, 0, 2, "lhs", tile_bytes=16384))
    fg1.add_edge(FlowEdge(1, 1, 2, "rhs", tile_bytes=16384))
    specs.append(OperatorBenchmarkSpec(1, "bf16_gemm", "GEMM", "Standard BF16 Hopper GEMM", "Aligned async TMA/cp.async ring (zero conflict)", "stop1c_g2s", True, fg1, ScheduleSpaceConfig(stage_depths=(1, 2, 3, 4), topologies=("single_wg", "ws_1cons"), ring_slot_policy="full_stages")))

    # 2. Marlin 4-bit W4A16 GEMM (sub-byte b_{-1} + LOP3 + auto repack)
    m_ldm = F2Matrix.identity(8)
    m_marlin = F2Matrix(8, [1 << 0, 1 << 4, 1 << 1, 1 << 2, 1 << 3, 1 << 5, 1 << 6, 1 << 7])
    lay_4b_hbm = LinearLayout({"reg": 3, "lane": 5}, {"k": 4, "n": 4}, F2Matrix.identity(8))
    lay_4b_ldm = LinearLayout({"reg": 3, "lane": 5}, {"k": 4, "n": 4}, m_ldm)
    lay_4b_marlin = LinearLayout({"reg": 3, "lane": 5}, {"k": 4, "n": 4}, m_marlin)
    fg2 = TileFlowGraph("op02_marlin_w4a16")
    fg2.add_node(FlowNode(0, "A_fp16", "load"))
    fg2.add_node(FlowNode(1, "W_int4", "load", anchor_layout=lay_4b_hbm, boundary_attr=TensorBoundaryAttr("static_weight", HybridAddressMap.from_strides({"k": 4, "n": 4}, (16, 1), 4), 4, reuse_count_r=2048, tile_shape=(16, 16), full_shape=(1024, 1024))))
    fg2.add_node(FlowNode(2, "lop3_dequant", "lop3_dequant", anchor_layout=lay_4b_marlin, ldmatrix_layout=lay_4b_ldm))
    fg2.add_node(FlowNode(3, "wgmma", "wgmma"))
    fg2.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=16384))
    fg2.add_edge(FlowEdge(1, 1, 2, "rhs", tile_bytes=4096, elem_bits=4))
    fg2.add_edge(FlowEdge(2, 2, 3, "rhs", tile_bytes=16384))
    specs.append(OperatorBenchmarkSpec(2, "marlin_w4a16", "QuantGEMM", "Marlin 4-bit W4A16 GEMM", "Sub-byte b_{-1} + LOP3 -> Stop 2 A_marlin + 4-stage compressed SMEM ring", "stop2_prepack_hbm", True, fg2, ScheduleSpaceConfig(stage_depths=(2, 3, 4), topologies=("single_wg", "ws_1cons"), ring_slot_policy="full_stages")))

    # 3. Exp 2A W8A16 Group-32 GEMM (SMEM capacity wall)
    fg3 = TileFlowGraph("op03_w8a16_group32")
    fg3.add_node(FlowNode(0, "A", "load"))
    fg3.add_node(FlowNode(1, "B_i8", "load"))
    fg3.add_node(FlowNode(2, "Scale", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("static_weight", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16, reuse_count_r=512, traffic_fraction=0.05)))
    fg3.add_node(FlowNode(3, "dequant_mma", "wgmma", anchor_layout=_transposed_layout(4, 4)))
    fg3.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=32768))
    fg3.add_edge(FlowEdge(1, 1, 3, "rhs", tile_bytes=32768, elem_bits=8))
    fg3.add_edge(FlowEdge(2, 2, 3, "scale", tile_bytes=2048))
    specs.append(OperatorBenchmarkSpec(3, "w8a16_group32", "QuantGEMM", "Exp 2A W8A16 Group-32 GEMM", "SMEM 227 KiB wall forces zero-SMEM Scale at d=4", "stop1b_g2r", True, fg3, ScheduleSpaceConfig(stage_depths=(1, 3, 4), topologies=("single_wg",), scratch_smem_bytes=32768, base_regs_per_thread=96)))

    # 4. MXFP4 MoE fc1 K-loop scale (stride_n=90 non-pow2 + broadcast increase)
    # 10 bits: 8 bits n (256) + 2 bits g (4); warp=2, lane=5, reg=3
    m_src_moe = F2Matrix.identity(10)
    # Broadcast on warp bits (columns 8,9 -> 0) -> triggers broadcast increase!
    m_dst_moe = F2Matrix(10, [1 << 8, 1 << 9, 1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 0, 0])
    lay_moe_src = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, {"n": 8, "g": 2}, m_src_moe)
    lay_moe_dst = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, {"n": 8, "g": 2}, m_dst_moe)
    fg4 = TileFlowGraph("op04_moe_kloop_scale")
    fg4.add_node(FlowNode(0, "Scale_mxfp4", "load", anchor_layout=lay_moe_src, boundary_attr=TensorBoundaryAttr("static_weight", HybridAddressMap.from_strides({"n": 8, "g": 2}, (90, 1), 8), 8, reuse_count_r=512, tile_shape=(256, 4), full_shape=(512, 90))))
    fg4.add_node(FlowNode(1, "dequant_mul", "elem", anchor_layout=lay_moe_dst))
    fg4.add_edge(FlowEdge(0, 0, 1, "scale", tile_bytes=1024, elem_bits=8))
    specs.append(OperatorBenchmarkSpec(4, "moe_kloop_scale", "MoE", "MXFP4 MoE fc1 K-loop Scale (stride=90)", "Cross-warp + broadcast increase -> Stop 2 packed (8->1 sector, -24.95%)", "stop2_prepack_hbm", True, fg4, ScheduleSpaceConfig(stage_depths=(1, 2), topologies=("single_wg",))))

    # 5. MoE fc1 GEMM -> SwiGLU (Stage 3.5 Store Coalescing Closure rollback!)
    lay_store_wide = _row_major_layout(4, 4)
    lay_store_narrow = _transposed_layout(4, 4)
    fg5 = TileFlowGraph("op05_moe_swiglu_store_closure")
    fg5.add_node(FlowNode(0, "W_fc1", "load", in_loop=False, anchor_layout=lay_store_wide, boundary_attr=TensorBoundaryAttr("static_weight", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16, reuse_count_r=256)))
    fg5.add_node(FlowNode(1, "gemm_out", "wgmma", in_loop=False, anchor_layout=lay_store_wide))
    fg5.add_node(FlowNode(2, "swiglu", "elem", in_loop=False, anchor_layout=lay_store_narrow))
    fg5.add_node(FlowNode(3, "store_out", "store", in_loop=False, anchor_layout=lay_store_wide, permuted_store_layout=lay_store_narrow, boundary_attr=TensorBoundaryAttr("output_abi", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg5.add_edge(FlowEdge(0, 0, 1, "rhs", tile_bytes=16384, in_loop=False))
    fg5.add_edge(FlowEdge(1, 1, 2, "data", tile_bytes=16384, in_loop=False))
    fg5.add_edge(FlowEdge(2, 2, 3, "out", tile_bytes=16384, in_loop=False))
    specs.append(OperatorBenchmarkSpec(5, "moe_swiglu_store_closure", "MoE", "MoE fc1 GEMM -> SwiGLU Epilogue", "Stage 3.5 catches 16B->2B store narrowing & rolls back to Stop 0", "stop0_cvt", False, fg5, ScheduleSpaceConfig(stage_depths=(1,), topologies=("single_wg",))))

    # 6. Exp 1A / Exp 4 BF16 Gated GEMM
    fg6 = TileFlowGraph("op06_bf16_gated_gemm")
    fg6.add_node(FlowNode(0, "X", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg6.add_node(FlowNode(1, "G", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg6.add_node(FlowNode(2, "W", "load"))
    fg6.add_node(FlowNode(3, "gate_mul", "elem", anchor_layout=_transposed_layout(4, 4), allow_ldsm_trans=True))
    fg6.add_node(FlowNode(4, "wgmma", "wgmma"))
    fg6.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=16384))
    fg6.add_edge(FlowEdge(1, 1, 3, "gate", tile_bytes=16384))
    fg6.add_edge(FlowEdge(2, 3, 4, "lhs", tile_bytes=16384))
    fg6.add_edge(FlowEdge(3, 2, 4, "rhs", tile_bytes=16384))
    specs.append(OperatorBenchmarkSpec(6, "bf16_gated_gemm", "CoupledSaddle", "Exp 1A/4 BF16 Gated GEMM (X * G^T) @ W", "d=3 Stop 1a RingSMEM_Bridge (Sw<3,3,3> + LDSM.T) hits 2 CTA/SM optimum", "stop1a_s2r", True, fg6, ScheduleSpaceConfig(stage_depths=(1, 2, 3, 4), topologies=("single_wg",), base_regs_per_thread=104)))

    # 7. Exp 1B Channel Matched Filter
    fg7 = TileFlowGraph("op07_channel_matched_filter")
    fg7.add_node(FlowNode(0, "signal", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 32), 32)))
    fg7.add_node(FlowNode(1, "template", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("static_weight", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 32), 32, reuse_count_r=4096)))
    fg7.add_node(FlowNode(2, "corr", "reduce", anchor_layout=_row_major_layout(4, 4)))
    fg7.add_edge(FlowEdge(0, 0, 2, "lhs", tile_bytes=4096, elem_bits=32))
    fg7.add_edge(FlowEdge(1, 1, 2, "rhs", tile_bytes=4096, elem_bits=32))
    specs.append(OperatorBenchmarkSpec(7, "channel_matched_filter", "Signal", "Exp 1B Channel Matched Filter", "Preserves zero-SMEM d=1 RegDirect avoiding BAR.SYNC inflation", "stop1b_g2r", True, fg7, ScheduleSpaceConfig(stage_depths=(1, 3), topologies=("single_wg",), num_warps=2, base_regs_per_thread=32)))

    # 8. Exp 2B FP8 MLA Shared KV FanOut
    fg8 = TileFlowGraph("op08_fp8_mla_fanout")
    fg8.add_node(FlowNode(0, "KV_latent", "load", boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 8), 8)))
    fg8.add_node(FlowNode(1, "qk_dot", "wgmma", anchor_layout=_row_major_layout(4, 4)))
    fg8.add_node(FlowNode(2, "pv_dot", "wgmma", anchor_layout=_transposed_layout(4, 4)))
    fg8.add_edge(FlowEdge(0, 0, 1, "rhs", tile_bytes=8192, elem_bits=8))
    fg8.add_edge(FlowEdge(1, 0, 2, "rhs", tile_bytes=8192, elem_bits=8))
    specs.append(OperatorBenchmarkSpec(8, "fp8_mla_fanout", "Attention", "Exp 2B FP8 MLA Shared-KV FanOut", "FanOut decouple restores 3-4 stage async cp.async (+1.58x)", "fanout_decouple", True, fg8, ScheduleSpaceConfig(stage_depths=(1, 3, 4), topologies=("single_wg",), num_warps=4, base_regs_per_thread=64)))

    # 9. FP8 FA3 HD128 (Paired P/V contraction-axis K perm)
    fg9 = TileFlowGraph("op09_fp8_fa3_hd128")
    fg9.add_node(FlowNode(0, "Q", "load", in_loop=False))
    fg9.add_node(FlowNode(1, "K", "load"))
    fg9.add_node(FlowNode(2, "V", "load"))
    fg9.add_node(FlowNode(3, "qk", "wgmma", anchor_layout=_row_major_layout(4, 4)))
    fg9.add_node(FlowNode(4, "pv", "wgmma", anchor_layout=_transposed_layout(4, 4), contraction_dim="K"))
    fg9.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=16384, elem_bits=8, in_loop=False))
    fg9.add_edge(FlowEdge(1, 1, 3, "rhs", tile_bytes=16384, elem_bits=8))
    fg9.add_edge(FlowEdge(2, 3, 4, "lhs", tile_bytes=16384, elem_bits=8, relocatable=True))
    fg9.add_edge(FlowEdge(3, 2, 4, "rhs", tile_bytes=16384, elem_bits=8))
    specs.append(OperatorBenchmarkSpec(9, "fp8_fa3_hd128", "Attention", "FP8 FlashAttention-3 HD128", "Paired on-chip contraction-axis (P_K, P_K) eliminates 16 SHFL.IDX", "paired_onchip", True, fg9, ScheduleSpaceConfig(stage_depths=(1, 2), topologies=("single_wg", "overlap", "ws_1cons"), ring_slot_policy="full_stages", base_regs_per_thread=96)))

    # 10. Exp 3A FP8 FA3 HD256 (RS vs SS + setmaxnreg saddle)
    fg10 = TileFlowGraph("op10_fp8_fa3_hd256")
    fg10.add_node(FlowNode(0, "Q", "load", in_loop=False))
    fg10.add_node(FlowNode(1, "K", "load"))
    fg10.add_node(FlowNode(2, "V", "load"))
    fg10.add_node(FlowNode(3, "qk", "wgmma", anchor_layout=_row_major_layout(4, 4)))
    fg10.add_node(FlowNode(4, "pv", "wgmma", anchor_layout=_transposed_layout(4, 4), contraction_dim="K"))
    fg10.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=16384, elem_bits=8, in_loop=False))
    fg10.add_edge(FlowEdge(1, 1, 3, "rhs", tile_bytes=32768, elem_bits=8))
    fg10.add_edge(FlowEdge(2, 3, 4, "lhs", tile_bytes=16384, elem_bits=8, relocatable=True))
    fg10.add_edge(FlowEdge(3, 2, 4, "rhs", tile_bytes=32768, elem_bits=8))
    specs.append(OperatorBenchmarkSpec(10, "fp8_fa3_hd256", "Attention", "Exp 3A FP8 FA3 HD256 64x128", "Coupled RS->SS + overlap_d2_reg escapes register spill saddle", "paired_onchip", False, fg10, ScheduleSpaceConfig(stage_depths=(1, 2), topologies=("single_wg", "overlap", "ws_1cons"), ring_slot_policy="full_stages", base_regs_per_thread=144)))

    # 11. Exp 3B BF16 FA3 1/2/3-WG Phase Diagram
    fg11 = TileFlowGraph("op11_bf16_fa3_multiwg")
    fg11.add_node(FlowNode(0, "Q", "load", in_loop=False))
    fg11.add_node(FlowNode(1, "K", "load"))
    fg11.add_node(FlowNode(2, "V", "load"))
    fg11.add_node(FlowNode(3, "qk", "wgmma"))
    fg11.add_node(FlowNode(4, "pv", "wgmma"))
    fg11.add_edge(FlowEdge(0, 0, 3, "lhs", tile_bytes=32768, in_loop=False))
    fg11.add_edge(FlowEdge(1, 1, 3, "rhs", tile_bytes=32768))
    fg11.add_edge(FlowEdge(2, 3, 4, "lhs", tile_bytes=32768, relocatable=True))
    fg11.add_edge(FlowEdge(3, 2, 4, "rhs", tile_bytes=32768))
    specs.append(OperatorBenchmarkSpec(11, "bf16_fa3_multiwg", "Attention", "Exp 3B BF16 FA3 1/2/3-WG Phase Diagram", "Dual-regime phase switch: d=3 rejects SS (262 KiB), keeps RS (229 KiB)", "stop1c_g2s", True, fg11, ScheduleSpaceConfig(stage_depths=(2, 3), topologies=("ws_1cons", "ws_2cons"), ws_reg_profiles=((40, 232), (24, 240)), ring_slot_policy="full_stages", base_regs_per_thread=128)))

    # 12. GQA Single-Token Decode (S=8192, D=128)
    fg12 = TileFlowGraph("op12_gqa_decode")
    fg12.add_node(FlowNode(0, "Q", "load", in_loop=False))
    fg12.add_node(FlowNode(1, "KV_cache", "load"))
    fg12.add_node(FlowNode(2, "attn_reduce", "reduce"))
    fg12.add_edge(FlowEdge(0, 0, 2, "lhs", tile_bytes=4096, in_loop=False))
    fg12.add_edge(FlowEdge(1, 1, 2, "rhs", tile_bytes=16384))
    specs.append(OperatorBenchmarkSpec(12, "gqa_decode", "Attention", "GQA Single-Token Decode (S=8192, D=128)", "Memory-BW bound; prefers deep async KV prefetch without extra repack", "stop1c_g2s", False, fg12, ScheduleSpaceConfig(stage_depths=(1, 2, 3, 4), topologies=("single_wg",), num_warps=4, base_regs_per_thread=48)))

    # 13. LayerNorm Forward (512x4096 BF16 — dynamic_act Stop 1b)
    fg13 = TileFlowGraph("op13_layernorm_fwd")
    fg13.add_node(FlowNode(0, "X", "load", in_loop=False, anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg13.add_node(FlowNode(1, "norm_reduce", "reduce", in_loop=False, anchor_layout=_row_major_layout(4, 4)))
    fg13.add_node(FlowNode(2, "Y_store", "store", in_loop=False, anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("output_abi", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg13.add_edge(FlowEdge(0, 0, 1, "data", tile_bytes=8192, in_loop=False))
    fg13.add_edge(FlowEdge(1, 1, 2, "out", tile_bytes=8192, in_loop=False))
    specs.append(OperatorBenchmarkSpec(13, "layernorm_fwd", "Norm", "LayerNorm Forward (512x4096 BF16)", "dynamic_act hard-stop; coalesced direct load/store (-16.09%)", "stop1b_g2r", False, fg13, ScheduleSpaceConfig(stage_depths=(1,), topologies=("single_wg",), num_warps=4, base_regs_per_thread=40)))

    # 14. Gated DeltaNet (GDN) Chunk Scan (256 token/chunk)
    fg14 = TileFlowGraph("op14_gdn_chunk_scan")
    fg14.add_node(FlowNode(0, "U_chunk", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg14.add_node(FlowNode(1, "scan_state", "reduce", anchor_layout=_transposed_layout(4, 4), allow_ldsm_trans=True))
    fg14.add_edge(FlowEdge(0, 0, 1, "data", tile_bytes=8192))
    specs.append(OperatorBenchmarkSpec(14, "gdn_chunk_scan", "LinearAttn", "Gated DeltaNet Chunk Scan (256 tok)", "Paired input/output layout or SMEM bridge absorbs cross-warp scan (-12.73%)", "stop1a_s2r", False, fg14, ScheduleSpaceConfig(stage_depths=(1, 2, 3), topologies=("single_wg",), num_warps=4, base_regs_per_thread=56)))

    # 15. Kimi Delta Attention (KDA) Vector Gated Scan
    fg15 = TileFlowGraph("op15_kda_vector_scan")
    fg15.add_node(FlowNode(0, "G_vec", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg15.add_node(FlowNode(1, "cumsum_op", "reduce", anchor_layout=_row_major_layout(4, 4)))
    fg15.add_edge(FlowEdge(0, 0, 1, "data", tile_bytes=4096))
    specs.append(OperatorBenchmarkSpec(15, "kda_vector_scan", "LinearAttn", "KDA Vector Gated Cumsum Scan", "Low conflict / negative repack benefit -> retains clean native direct path", "stop1b_g2r", False, fg15, ScheduleSpaceConfig(stage_depths=(1, 2), topologies=("single_wg",), num_warps=4, base_regs_per_thread=40)))

    # 16. Mamba SSD Chunk-State
    fg16 = TileFlowGraph("op16_mamba_ssd_chunk")
    fg16.add_node(FlowNode(0, "X_ssd", "load"))
    fg16.add_node(FlowNode(1, "B_ssd", "load"))
    fg16.add_node(FlowNode(2, "chunk_mma", "wgmma"))
    fg16.add_edge(FlowEdge(0, 0, 2, "lhs", tile_bytes=16384))
    fg16.add_edge(FlowEdge(1, 1, 2, "rhs", tile_bytes=16384))
    specs.append(OperatorBenchmarkSpec(16, "mamba_ssd_chunk", "SSM", "Mamba-2 SSD Chunk-State", "Pipelined SMEM ring hides chunk state latency without breaking coalescing", "stop1c_g2s", False, fg16, ScheduleSpaceConfig(stage_depths=(1, 2, 3), topologies=("single_wg", "ws_1cons"), ring_slot_policy="full_stages", base_regs_per_thread=72)))

    # 17. Embedding Bag / Diagonal Recurrence (negative-gain rollback guard!)
    fg17 = TileFlowGraph("op17_embedding_bag_rollback")
    # Strided non-coalesced load where propagating consumer layout explodes sectors -> must rollback to Stop 0!
    fg17.add_node(FlowNode(0, "Emb_table", "load", anchor_layout=_row_major_layout(4, 4), boundary_attr=TensorBoundaryAttr("dynamic_act", HybridAddressMap.from_strides({"d0": 4, "d1": 4}, (16, 1), 16), 16)))
    fg17.add_node(FlowNode(1, "bag_sum", "reduce", anchor_layout=_transposed_layout(4, 4), allow_ldsm_trans=False))
    fg17.add_edge(FlowEdge(0, 0, 1, "data", tile_bytes=4096))
    specs.append(OperatorBenchmarkSpec(17, "embedding_bag_rollback", "NegativeGuard", "Embedding Bag / State Recurrence", "DeltaMem > DeltaComm -> BPP intercepts negative optimization & rolls back", "stop0_cvt", False, fg17, ScheduleSpaceConfig(stage_depths=(1, 2), topologies=("single_wg",), num_warps=4, base_regs_per_thread=40)))

    assert len(specs) == 17
    return tuple(specs)


OPERATOR_REGISTRY_17: tuple[OperatorBenchmarkSpec, ...] = _make_standard_17_specs()


def get_operator_spec(op_id: str) -> OperatorBenchmarkSpec:
    for spec in OPERATOR_REGISTRY_17:
        if spec.op_id == op_id:
            return spec
    raise KeyError(f"Unknown operator op_id={op_id!r}. Available: {[s.op_id for s in OPERATOR_REGISTRY_17]}")

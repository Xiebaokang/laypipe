"""Isolated GPU audit worker launched under NVIDIA `compute-sanitizer --tool memcheck`.

Exercises all 4 LayPipe GPU kernel families on H100:
  1. Auto-derived Marlin 4-bit repack_4bit_kernel (from A_marlin^{-1});
  2. Auto-derived non-power-of-2 byte-tiled repack_byte_kernel (MoE scale 512x90);
  3. C++ ApplyJointPlanPass + Backend A BF16 GatedGEMM (Prop_G_SMEM, s=3);
  4. C++ ApplyJointPlanPass + Backend A DualGEMM (RS vs SS).
"""

import numpy as np
import torch

from laypipe.algebra import F2Matrix
from laypipe.backends import (
    TileLangBackendA,
    build_chained_dequant_gemm_prim_func,
    build_matched_filter_prim_func,
    build_shared_kv_mla_prim_func,
    build_subbyte_linear_prim_func,
    build_tilelang_4bit_repack_kernel,
    build_tilelang_byte_repack_kernel,
    build_w4a16_marlin_main_prim_func,
    build_w8a16_group32_prim_func,
    pack_rowmajor_int4_u8,
    repack_4bit_cpu,
    repack_byte_tiled_cpu,
)
from laypipe.bpp import derive_ldmatrix_repack_matrix
from laypipe.ir import CarrierSpec, JointPlan, NodeState, extract_tile_flow_from_prim_func


def run_all_audit_kernels() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for compute-sanitizer audit")

    rng = np.random.default_rng(77)

    # 1. Auto-derived Marlin 4-bit repack kernel
    m_ldm = F2Matrix.identity(8)
    m_marlin = F2Matrix(8, [1 << 0, 1 << 4, 1 << 1, 1 << 2, 1 << 3, 1 << 5, 1 << 6, 1 << 7])
    a_marlin = derive_ldmatrix_repack_matrix(m_ldm, m_marlin)
    w_int4 = rng.integers(0, 16, size=(64, 64), dtype=np.uint8)
    w_packed = pack_rowmajor_int4_u8(w_int4)
    ref_4b = repack_4bit_cpu(w_packed, a_marlin, tile_k=16, tile_n=16)
    k_4b = build_tilelang_4bit_repack_kernel(64, 64, a_marlin, tile_k=16, tile_n=16)
    out_4b = k_4b(torch.from_numpy(w_packed).cuda()).cpu().numpy()
    assert np.array_equal(out_4b, ref_4b), "Marlin 4-bit GPU repack mismatch"

    # 2. Non-pow2 byte-tiled MoE scale repack kernel (512 x 90)
    a_byte = F2Matrix.identity(10)
    s_np = rng.integers(0, 255, size=(512, 90), dtype=np.uint8)
    ref_byte = repack_byte_tiled_cpu(s_np, a_byte, tile_d0=256, tile_d1=4)
    k_byte = build_tilelang_byte_repack_kernel(512, 90, a_byte, tile_d0=256, tile_d1=4)
    out_byte = k_byte(torch.from_numpy(s_np).cuda()).cpu().numpy()
    assert np.array_equal(out_byte, ref_byte), "MoE byte-tiled GPU repack mismatch"

    # 3. Backend A BF16 Gated GEMM (Prop_G_SMEM, s=3)
    backend = TileLangBackendA(target="cuda")
    dummy_nodes = {0: NodeState(0, "wgmma", warpgroup_id=0, issue_order=0)}
    plan_g = JointPlan(
        graph_name="audit_gated_gemm",
        node_states=dummy_nodes,
        carriers={
            0: CarrierSpec(0, "RingSMEM", "stop1a_s2r", 2, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3))
        },
        num_warps=8,
        topology="single_wg",
        pipeline_stages=3,
    )
    art_g = backend.compile_gated_gemm_from_plan(plan_g, M=256, N=256, K=256, variant="Prop_G_SMEM", out_idx=None)
    torch.manual_seed(9)
    X = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    G = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    W = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    Y = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
    art_g.kernel(X, G, W, Y)
    torch.cuda.synchronize()
    ref_y = ((X.float() * G.T.float()) @ W.float()).to(torch.bfloat16)
    assert torch.allclose(Y.float(), ref_y.float(), atol=3e-2, rtol=3e-2), "GatedGEMM audit mismatch"

    # 4. Backend A DualGEMM RS & SS
    Q = torch.randn((128, 64), device="cuda", dtype=torch.float16) * 0.2
    Km = torch.randn((128, 64), device="cuda", dtype=torch.float16) * 0.2
    Vm = torch.randn((128, 64), device="cuda", dtype=torch.float16) * 0.2
    ref_o = ((Q.float() @ Km.T.float()) @ Vm.float()).to(torch.float16)
    plan_d = JointPlan("audit_dual", dummy_nodes, {}, num_warps=4, topology="single_wg", pipeline_stages=2)
    for mode in ("RS", "SS"):
        f_d = backend.build_dual_gemm_rs_ss_prim_func(M=128, K=128, D=64, p_storage=mode)
        art_d = backend.compile_prim_func(
            f_d,
            plan=plan_d,
            variant=mode,
            buffer_swizzle_b={"Q_shared": 3, "K_shared": 3, "V_shared": 3},
            out_idx=None,
        )
        O = torch.empty((128, 64), device="cuda", dtype=torch.float16)
        art_d.kernel(Q, Km, Vm, O)
        torch.cuda.synchronize()
        assert torch.allclose(O.float(), ref_o.float(), atol=2e-2, rtol=2e-2), f"DualGEMM {mode} audit mismatch"

    # 5. Dual-Codegen Marlin W4A16 main_kernel consuming auto-repacked weights
    w4_np = rng.integers(0, 16, size=(128, 128), dtype=np.uint8)
    w4_u8 = torch.from_numpy(pack_rowmajor_int4_u8(w4_np)).cuda()
    k_4b_128 = build_tilelang_4bit_repack_kernel(128, 128, a_marlin, tile_k=16, tile_n=16)
    w4_packed = k_4b_128(w4_u8)
    A_m = torch.randn((128, 128), device="cuda", dtype=torch.float16) * 0.1
    S_m = torch.randn((128,), device="cuda", dtype=torch.float16) * 0.1 + 0.5
    Y_m = torch.empty((128, 128), device="cuda", dtype=torch.float16)
    plan_m = JointPlan("audit_marlin_main", dummy_nodes, {}, num_warps=4, pipeline_stages=3)
    art_m = backend.compile_prim_func(
        build_w4a16_marlin_main_prim_func(M=128, N=128, K=128, a_matrix=a_marlin, num_stages=3),
        plan=plan_m, variant="w4_marlin", out_idx=None,
    )
    art_m.kernel(A_m, w4_packed, S_m, Y_m)
    torch.cuda.synchronize()
    ref_m = (A_m.float() @ ((torch.from_numpy(w4_np).cuda().float() - 8.0) * S_m.float()[None, :])).to(torch.float16)
    assert torch.allclose(Y_m.float(), ref_m.float(), atol=5e-2, rtol=5e-2), "Marlin main_kernel audit mismatch"

    # 6. W8A16 Zero-SMEM Scale + Exp 1B Matched Filter + Exp 2B Shared-KV MLA
    B_i8 = torch.randint(-64, 64, (128, 128), device="cuda", dtype=torch.int8)
    S_kn = torch.randn((4, 128), device="cuda", dtype=torch.float16) * 0.02 + 0.05
    Y_w8 = torch.empty((128, 128), device="cuda", dtype=torch.float16)
    art_w8 = backend.compile_prim_func(
        build_w8a16_group32_prim_func(M=128, N=128, K=128, num_stages=2, scale_mode="S_kn_zero_smem"),
        plan=plan_d, variant="w8_zero", out_idx=None,
    )
    art_w8.kernel(A_m, B_i8, S_kn, Y_w8)
    torch.cuda.synchronize()

    Sig = torch.randn((1024, 32, 128), device="cuda", dtype=torch.float32) * 0.2
    Tpl = torch.randn((32, 128), device="cuda", dtype=torch.float32) * 0.2
    Out_mf = torch.empty((1024, 32), device="cuda", dtype=torch.float32)
    art_mf = backend.compile_prim_func(
        build_matched_filter_prim_func(B=1024, use_smem_ring=False),
        plan=JointPlan("audit_mf", dummy_nodes, {}, num_warps=2, pipeline_stages=1),
        variant="mf_d1", out_idx=None,
    )
    art_mf.kernel(Sig, Tpl, Out_mf)
    torch.cuda.synchronize()

    Q_mla = torch.randn((128, 64), device="cuda", dtype=torch.float16) * 0.15
    KV_mla = torch.randn((256, 64), device="cuda", dtype=torch.float16) * 0.15
    O_mla = torch.empty((128, 64), device="cuda", dtype=torch.float16)
    art_mla = backend.compile_prim_func(
        build_shared_kv_mla_prim_func(M=128, S=256, D=64, decouple_fanout=True, num_stages=2),
        plan=plan_d, variant="mla_dec", out_idx=None,
    )
    art_mla.kernel(Q_mla, KV_mla, O_mla)
    torch.cuda.synchronize()

    # 7. Generic C++ Algebraic GEMM Duality (W4A16 & Decode M=32 + Marlin RS) + Coalesced Exp 1B CTB
    for elem_bits, bm_tile, m_dim in ((4, 128, 128), (4, 32, 32), (2, 128, 128)):
        pack = 8 // elem_bits
        zp = float(1 << (elem_bits - 1))
        A_sb = torch.randn((m_dim, 128), device="cuda", dtype=torch.float16) * 0.2
        Wq_sb = torch.randint(0, 1 << elem_bits, (128, 128), device="cuda", dtype=torch.uint8)
        Wp_sb = torch.zeros((128, 128 // pack), device="cuda", dtype=torch.uint8)
        for p in range(pack):
            Wp_sb |= Wq_sb[:, p::pack] << (p * elem_bits)
        Sc_sb = torch.rand((128, 4), device="cuda", dtype=torch.float16) * 0.1 + 0.05
        C_sb = torch.empty((m_dim, 128), device="cuda", dtype=torch.float16)
        raw_sb = build_subbyte_linear_prim_func(
            M=m_dim, N=128, K=128, elem_bits=elem_bits, block_M=bm_tile, block_N=128, block_K=64
        )
        flow_sb = extract_tile_flow_from_prim_func(raw_sb)
        wf_eid = flow_sb.buffer_to_edge_ids["Wf_s"][0]
        plan_rs = JointPlan(
            f"audit_w{elem_bits}_m{m_dim}_dual_rs",
            dummy_nodes,
            {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4,
            pipeline_stages=2,
        )
        art_sb = backend.lower_from_joint_plan(raw_sb, flow_sb, plan_rs, out_idx=None)
        assert art_sb.tir_after.get("gemm_duality_applied", False), "Expected C++ GEMM Duality"
        assert "wgmma_rs" in art_sb.cuda_source.lower(), "Expected Hopper wgmma_rs"
        art_sb.kernel(A_sb, Wp_sb, Sc_sb, C_sb)
        torch.cuda.synchronize()
        W_deq_sb = (Wq_sb.to(torch.float16) - zp) * Sc_sb.repeat_interleave(32, dim=1)
        ref_sb = (A_sb.float() @ W_deq_sb.T.float()).to(torch.float16)
        assert torch.allclose(C_sb.float(), ref_sb.float(), atol=5e-2, rtol=5e-2), (
            f"Dual-RS W{elem_bits}A16 M={m_dim} audit mismatch"
        )

    # Coalesced [C, T, B] Exp 1B Matched Filter (RegDirect d=1 & RingSMEM d=3)
    Sig_ctb = torch.randn((32, 128, 1024), device="cuda", dtype=torch.float32) * 0.2
    Out_ctb = torch.empty((32, 1024), device="cuda", dtype=torch.float32)
    ref_ctb = (Sig_ctb * Tpl[:, :, None]).sum(dim=1)
    for use_smem in (False, True):
        art_ctb = backend.compile_prim_func(
            build_matched_filter_prim_func(B=1024, use_smem_ring=use_smem, layout="CTB", num_stages=3),
            plan=JointPlan("audit_mf_ctb", dummy_nodes, {}, num_warps=2, pipeline_stages=3 if use_smem else 1),
            variant="mf_ctb",
            out_idx=None,
        )
        Out_ctb.zero_()
        art_ctb.kernel(Sig_ctb, Tpl, Out_ctb)
        torch.cuda.synchronize()
        assert torch.allclose(Out_ctb, ref_ctb, atol=1e-4, rtol=1e-4), "Coalesced CTB Exp 1B audit mismatch"

    # 8. Chained Dequant-K GEMM (Chained Duality + SMEM Bridge + Signed INT8 FastSubByteCast)
    Q_ch = torch.randn((128, 64), device="cuda", dtype=torch.float16) * 0.15
    Ki8_ch = torch.randint(-8, 7, (128, 64), device="cuda", dtype=torch.int8)
    Sc_ch = torch.rand((128,), device="cuda", dtype=torch.float16) * 0.05 + 0.05
    V_ch = torch.randn((128, 64), device="cuda", dtype=torch.float16) * 0.15
    O_ch = torch.empty((128, 64), device="cuda", dtype=torch.float16)
    ref_ch = ((Q_ch.float() @ (Ki8_ch.to(torch.float16) * Sc_ch[:, None]).T.float()) @ V_ch.float()).to(torch.float16)
    raw_ch = build_chained_dequant_gemm_prim_func(M=128, K=128, D=64, num_stages=2)
    flow_ch = extract_tile_flow_from_prim_func(raw_ch)
    kf_eid = flow_ch.buffer_to_edge_ids["Kf_s"][0]
    art_ch = backend.lower_from_joint_plan(
        raw_ch,
        flow_ch,
        JointPlan(
            "audit_chained_dual",
            dummy_nodes,
            {kf_eid: CarrierSpec(kf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4,
            pipeline_stages=2,
        ),
        out_idx=None,
    )
    assert art_ch.tir_after.get("chained_duality_bridges", 0) == 1
    assert art_ch.tir_after.get("fast_subbyte_casts", 0) >= 1
    art_ch.kernel(Q_ch, Ki8_ch, Sc_ch, V_ch, O_ch)
    torch.cuda.synchronize()
    assert torch.allclose(O_ch.float(), ref_ch.float(), atol=5e-2, rtol=5e-2), "Chained Dual GEMM audit mismatch"

    # 9. Hopper Warp Specialization (ws_1p_2c + explicit setmaxnreg 24/240) on BF16 Gated GEMM
    raw_ws = backend.build_gated_gemm_prim_func(M=256, N=256, K=256, variant="Prop_G_SMEM", threads=256)
    flow_ws = extract_tile_flow_from_prim_func(raw_ws)
    sw3_ws = {
        eid: CarrierSpec(eid, "RingSMEM", "stop1a_s2r", 3, "shared.dyn", "merged_ring_mbarrier", common_swizzle=(3, 3, 3))
        for eid in flow_ws.edge_buffer_names
    }
    art_ws = backend.lower_from_joint_plan(
        raw_ws,
        flow_ws,
        JointPlan("audit_gated_ws1p2c", dummy_nodes, sw3_ws, num_warps=12, topology="ws_1p_2c", pipeline_stages=3),
        ws_producer_reg=24,
        ws_consumer_reg=240,
        out_idx=None,
    )
    Y_ws = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
    art_ws.kernel(X, G, W, Y_ws)
    torch.cuda.synchronize()
    assert torch.allclose(Y_ws.float(), ref_y.float(), atol=3e-2, rtol=3e-2), "WS 1P2C GatedGEMM audit mismatch"

    # 10. Generic C++ F2 Paired-Permutation FP8 wgmma_rs FlashAttention-3
    import tilelang
    import torch.nn.functional as F
    from laypipe.bench.fa3_bench import build_fa3_fp8_prim_func, permute_last_axis_f2_fp8

    Qf = (torch.randn((1, 4, 256, 128), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Kf = (torch.randn((1, 4, 256, 128), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Vf = (torch.randn((1, 4, 256, 128), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    Vf_T_perm = permute_last_axis_f2_fp8(Vf.transpose(-1, -2).contiguous())
    ref_f8 = F.scaled_dot_product_attention(Qf.to(torch.float16), Kf.to(torch.float16), Vf.to(torch.float16))
    raw_f8 = build_fa3_fp8_prim_func(1, 4, 256, 128, block_M=128, block_N=128, num_stages=2, threads=256)
    flow_f8 = extract_tile_flow_from_prim_func(raw_f8)
    asc_f8 = flow_f8.buffer_to_edge_ids["acc_s_cast"][0]
    art_f8 = backend.lower_from_joint_plan(
        raw_f8, flow_f8,
        JointPlan(
            "audit_fp8_f2rs", dummy_nodes,
            {asc_f8: CarrierSpec(asc_f8, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=12, topology="ws_1p_2c", pipeline_stages=2,
        ),
        ws_producer_reg=24, ws_consumer_reg=240,
        extra_pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}, out_idx=None,
    )
    assert art_f8.tir_after.get("paired_f2_perm_applied", False), "Expected C++ F2 Paired-Perm"
    assert "wgmma_rs" in art_f8.cuda_source.lower(), "Expected Hopper FP8 wgmma_rs"
    O_f8 = torch.empty((1, 4, 256, 128), device="cuda", dtype=torch.float16)
    art_f8.kernel(Qf, Kf, Vf_T_perm, O_f8)
    torch.cuda.synchronize()
    assert float((O_f8 - ref_f8).abs().max().item()) < 0.05, "F2-RS FP8 FA3 audit mismatch"

    # 11. Generic C++ Post-WS Async WGMMA FP16 FA3 (Non-Causal + Causal with N==1 dynamic guard)
    from laypipe.bench.fa3_bench import build_official_fa3_fp16_prim_func

    Q16 = torch.randn((1, 4, 256, 128), device="cuda", dtype=torch.float16) * 0.5
    K16 = torch.randn((1, 4, 256, 128), device="cuda", dtype=torch.float16) * 0.5
    V16 = torch.randn((1, 4, 256, 128), device="cuda", dtype=torch.float16) * 0.5
    for is_causal in (False, True):
        ref_16 = F.scaled_dot_product_attention(Q16, K16, V16, is_causal=is_causal)
        raw_16 = build_official_fa3_fp16_prim_func(
            1, 4, 256, 128, block_M=128, block_N=128, num_stages=1, threads=128, is_causal=is_causal
        )
        flow_16 = extract_tile_flow_from_prim_func(raw_16)
        art_16 = backend.lower_from_joint_plan(
            raw_16,
            flow_16,
            JointPlan(
                f"audit_fa3_fp16_async_c{int(is_causal)}",
                dummy_nodes,
                {},
                num_warps=12,
                topology="ws_2cons",
                pipeline_stages=2,
                post_ws_schedule="async_wg",
            ),
            ws_producer_reg=24,
            ws_consumer_reg=240,
            extra_pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
            out_idx=None,
        )
        assert art_16.tir_after.get("post_ws_async_wgmma_applied", False), "Expected Post-WS Async WGMMA"
        O_16 = torch.empty_like(Q16)
        art_16.kernel(Q16, K16, V16, O_16)
        torch.cuda.synchronize()
        assert float((O_16 - ref_16).abs().max().item()) < 0.02, f"AsyncWG FP16 FA3 causal={is_causal} mismatch"

    # 12. Generic C++ Heterogeneous If/Else Branch SMEM Auto-Cloning
    import tilelang.language as T_lang

    @T_lang.prim_func
    def audit_branch_hetero_gemm(
        A: T_lang.Tensor((128, 128), "float16"),
        B: T_lang.Tensor((128, 128), "float16"),
        Mode: T_lang.Tensor((1,), "int32"),
        C: T_lang.Tensor((128, 128), "float16"),
    ):
        with T_lang.Kernel(2, 2, threads=128) as (bx, by):
            A_s = T_lang.alloc_shared((64, 64), "float16")
            B_s = T_lang.alloc_shared((64, 64), "float16")
            C_loc = T_lang.alloc_fragment((64, 64), "float32")
            T_lang.clear(C_loc)
            for k in T_lang.Pipelined(2, num_stages=2):
                T_lang.copy(A[by * 64, k * 64], A_s)
                T_lang.copy(B[k * 64, bx * 64], B_s)
                if Mode[0] == 0:
                    T_lang.gemm(A_s, B_s, C_loc, transpose_B=False)
                else:
                    T_lang.gemm(A_s, B_s, C_loc, transpose_B=True)
            T_lang.copy(C_loc, C[by * 64, bx * 64])

    flow_br = extract_tile_flow_from_prim_func(audit_branch_hetero_gemm)
    art_br = backend.lower_from_joint_plan(
        audit_branch_hetero_gemm,
        flow_br,
        JointPlan("audit_branch_clone", dummy_nodes, {}, num_warps=4, topology="single_wg", pipeline_stages=2),
        out_idx=None,
    )
    assert art_br.tir_after.get("branch_smem_clones", 0) >= 1, "Expected Branch SMEM auto-clone"
    Ab = torch.randn((128, 128), device="cuda", dtype=torch.float16) * 0.5
    Bb = torch.randn((128, 128), device="cuda", dtype=torch.float16) * 0.5
    Cb0 = torch.empty((128, 128), device="cuda", dtype=torch.float16)
    art_br.kernel(Ab, Bb, torch.tensor([0], device="cuda", dtype=torch.int32), Cb0)
    torch.cuda.synchronize()
    assert float((Cb0 - (Ab @ Bb)).abs().max().item()) < 0.02, "Branch clone mode=0 mismatch"

    print("LAYPIPE_AUDIT_WORKER_OK")


if __name__ == "__main__":
    run_all_audit_kernels()

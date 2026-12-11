"""M6 Real H100 TileLang PrimFunc kernels for Dual-Codegen Marlin W4A16, W8A16, Exp 1B, and Exp 2B.

NOTE: Intentionally omits `from __future__ import annotations` so TileLang's
`@T.prim_func` type-hint inspection resolves closure-captured shape variables.
"""

import tilelang.language as T
import tvm

from laypipe.algebra import F2Matrix


def build_w4a16_naive_prim_func(
    *,
    M: int,
    N: int,
    K: int,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 64,
    threads: int = 128,
    num_stages: int = 2,
) -> tvm.tirx.PrimFunc:
    """Baseline row-major W4A16 GEMM reading unpacked [K, N//2] uint8 weights (no repack)."""
    n_half = N // 2
    num_k_tiles = K // block_K

    @T.prim_func
    def w4a16_naive_gemm(
        A: T.Tensor((M, K), "float16"),
        W_u8: T.Tensor((K, n_half), "uint8"),
        Scale: T.Tensor((N,), "float16"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), "float16")
            W_u8_shared = T.alloc_shared((block_K, block_N // 2), "uint8")
            W_f16_shared = T.alloc_shared((block_K, block_N), "float16")
            C_local = T.alloc_fragment((block_M, block_N), "float")
            T.clear(C_local)
            for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(W_u8[ko * block_K, bx * (block_N // 2)], W_u8_shared)
                for k, n in T.Parallel(block_K, block_N):
                    bval = T.Cast("int32", W_u8_shared[k, n >> 1])
                    nib = (bval >> ((n & 1) << 2)) & 0xF
                    W_f16_shared[k, n] = T.Cast("float16", nib - 8) * Scale[bx * block_N + n]
                T.gemm(A_shared, W_f16_shared, C_local)
            T.copy(C_local, Y[by * block_M, bx * block_N])

    return w4a16_naive_gemm


def build_w4a16_marlin_main_prim_func(
    *,
    M: int,
    N: int,
    K: int,
    a_matrix: F2Matrix,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 64,
    threads: int = 128,
    num_stages: int = 3,
) -> tvm.tirx.PrimFunc:
    """Dual-Codegen Marlin W4A16 main_kernel consuming A_marlin-repacked [K//16, N//16, 32] int32 weights.

    Directly pairs with `build_tilelang_4bit_repack_kernel(K, N, a_matrix)`:
    stores compressed 4-bit int32 tiles in the SMEM ring (1/4 volume of FP16) and
    unpacks using the exact algebraic forward map `phys = A_marlin * [k_local | n_local]`.
    """
    tk_total = K // 16
    tn_total = N // 16
    tk_blk = block_K // 16
    tn_blk = block_N // 16
    num_k_tiles = K // block_K
    fwd_cols = tuple(a_matrix.cols)
    assert a_matrix.num_rows == 8 and a_matrix.num_cols == 8

    @T.prim_func
    def w4a16_marlin_main_gemm(
        A: T.Tensor((M, K), "float16"),
        W_packed: T.Tensor((tk_total, tn_total, 32), "int32"),
        Scale: T.Tensor((N,), "float16"),
        Y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), "float16")
            # Compressed 4-bit SMEM ring slot: only 1/4 the bytes of unpacked FP16!
            W_q_shared = T.alloc_shared((tk_blk, tn_blk, 32), "int32")
            W_f16_shared = T.alloc_shared((block_K, block_N), "float16")
            C_local = T.alloc_fragment((block_M, block_N), "float")
            T.clear(C_local)
            for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(W_packed[ko * tk_blk, bx * tn_blk, 0], W_q_shared)
                for k, n in T.Parallel(block_K, block_N):
                    tk_l = k >> 4
                    tn_l = n >> 4
                    kl = k & 15
                    nl = n & 15
                    logical = kl | (nl << 4)
                    phys = T.int32(0)
                    for c, col_mask in enumerate(fwd_cols):
                        if col_mask != 0:
                            phys = phys ^ (((logical >> c) & 1) * col_mask)
                    word_idx = phys >> 3
                    nib_idx = phys & 7
                    qword = W_q_shared[tk_l, tn_l, word_idx]
                    nib = (qword >> (nib_idx << 2)) & 0xF
                    W_f16_shared[k, n] = T.Cast("float16", nib - 8) * Scale[bx * block_N + n]
                T.gemm(A_shared, W_f16_shared, C_local)
            T.copy(C_local, Y[by * block_M, bx * block_N])

    return w4a16_marlin_main_gemm


def build_subbyte_linear_prim_func(
    *,
    M: int,
    N: int,
    K: int,
    elem_bits: int = 4,
    group_size: int = 32,
    block_M: int = 128,
    block_N: int = 128,
    block_K: int = 64,
    threads: int = 128,
    num_stages: int = 2,
) -> tvm.tirx.PrimFunc:
    """Generic vanilla SS sub-byte Linear C = A @ dequant(W_packed).T for elem_bits in {2, 4, 8}.

    Written purely in standard SS form (`Wf_s` in shared.dyn). When LayPipe's JointPlan
    relocates `Wf_s` to `local.fragment`, C++ `ApplyFullJointPlanPass` automatically invokes
    Algebraic GEMM Duality (`(A B)^T = B^T A^T`) to emit true Hopper `wgmma_rs` with zero
    dequant SMEM buffer — including unlocking WGMMA for small-batch decode (BM < 64 <= BN).
    """
    if elem_bits not in (2, 4, 8):
        raise ValueError(f"elem_bits must be 2, 4, or 8, got {elem_bits}")
    pack = 8 // elem_bits
    mask_val = (1 << elem_bits) - 1
    zp = float(1 << (elem_bits - 1))
    num_k_tiles = K // block_K
    num_groups = K // group_size
    k_packed = K // pack
    bk_packed = block_K // pack

    @T.prim_func
    def subbyte_linear_ss(
        A: T.Tensor((M, K), "float16"),
        W_packed: T.Tensor((N, k_packed), "uint8"),
        Sc: T.Tensor((N, num_groups), "float16"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), "float16")
            Wp_s = T.alloc_shared((block_N, bk_packed), "uint8")
            Wf_s = T.alloc_shared((block_N, block_K), "float16")
            C_loc = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_loc)
            for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_s)
                T.copy(W_packed[bx * block_N, ko * bk_packed], Wp_s)
                for n, k in T.Parallel(block_N, block_K):
                    byte_val = Wp_s[n, k // pack]
                    q = (byte_val >> ((k % pack) * elem_bits)) & T.uint8(mask_val)
                    Wf_s[n, k] = (
                        (T.cast(q, "float16") - T.float16(zp))
                        * Sc[bx * block_N + n, (ko * block_K + k) // group_size]
                    )
                T.gemm(A_s, Wf_s, C_loc, transpose_B=True)
            T.copy(C_loc, C[by * block_M, bx * block_N])

    return subbyte_linear_ss


def build_fp4_marlin_linear_prim_func(
    *,
    M: int,
    N: int,
    K: int,
    group_size: int = 32,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 64,
    threads: int = 128,
    num_stages: int = 2,
) -> tvm.tirx.PrimFunc:
    """IEEE-754 FP4 (E2M1) Marlin-style Quantized Linear: C = A @ dequant_fp4(Wp, Sc).T.

    Uses zero-branch 2-instruction IEEE-754 E2M1 -> FP16 bit-decoding (exact on all 16 nibbles
    +/-{0, 0.5, 1, 1.5, 2, 3, 4, 6}):
      raw_u16 = ((nib & 8) << 12) | ((nib & 7) << 9)
      w_f16   = reinterpret_fp16(raw_u16) * fp16(16384.0) * Sc[n, k // group_size]

    Written in canonical SS form (`Wf_s` in shared.dyn). On Hopper (sm_90a), when LayPipe
    relocates `Wf_s` -> `local.fragment`, C++ `ApplyFullJointPlanPass` applies Algebraic GEMM
    Duality (`(AB)^T = B^T A^T`) to lower `HBM(4b) -> SMEM(4b) -> Reg(FP4 decode) -> WGMMA-RS`
    with ZERO dequantized FP16 weight SMEM! On Ampere A100 (sm_80), `mma.sync` is natively
    Reg x Reg -> Reg, so relocating `Wf_s` -> `local.fragment` lowers directly to
    `ldmatrix(A_s) + mma.sync(RR)` without transposing C.
    """
    if K % 2 != 0 or block_K % 2 != 0:
        raise ValueError(f"K ({K}) and block_K ({block_K}) must be even for 4-bit FP4 packing")
    if K % group_size != 0 or block_K % group_size != 0:
        raise ValueError(f"K ({K}) and block_K ({block_K}) must be multiples of group_size ({group_size})")
    k_packed = K // 2
    bk_packed = block_K // 2
    num_groups = K // group_size
    bg_k = block_K // group_size
    num_k_tiles = K // block_K

    @T.prim_func
    def fp4_marlin_linear(
        A: T.Tensor((M, K), "float16"),
        Wp: T.Tensor((N, k_packed), "uint8"),
        Sc: T.Tensor((N, num_groups), "float16"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), "float16")
            Wp_s = T.alloc_shared((block_N, bk_packed), "uint8")
            Sc_s = T.alloc_shared((block_N, bg_k), "float16")
            Wf_s = T.alloc_shared((block_N, block_K), "float16")
            C_loc = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_loc)

            for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_s)
                T.copy(Wp[bx * block_N, ko * bk_packed], Wp_s)
                T.copy(Sc[bx * block_N, ko * bg_k], Sc_s)

                for i, j in T.Parallel(block_N, block_K):
                    packed = T.cast(Wp_s[i, j // 2], "uint16")
                    nib = (packed >> T.cast((j % 2) * 4, "uint16")) & T.uint16(0xF)
                    sign_bits = (nib & T.uint16(0x8)) << T.uint16(12)
                    exp_mant = (nib & T.uint16(0x7)) << T.uint16(9)
                    raw_f16 = T.reinterpret(sign_bits | exp_mant, "float16")
                    Wf_s[i, j] = raw_f16 * T.float16(16384.0) * Sc_s[i, j // group_size]

                T.gemm(A_s, Wf_s, C_loc, transpose_B=True)

            T.copy(C_loc, C[by * block_M, bx * block_N])

    return fp4_marlin_linear


def build_w8a16_group32_prim_func(
    *,
    M: int,
    N: int,
    K: int,
    group_size: int = 32,
    block_M: int = 128,
    block_N: int = 128,
    block_K: int = 64,
    threads: int = 128,
    num_stages: int = 2,
    scale_mode: str = "S_kn_smem",
) -> tvm.tirx.PrimFunc:
    """Exp 2A W8A16 Group-32 Dequant GEMM switching Scale between SMEM ring vs zero-SMEM RegDirect.

    scale_mode:
      - "S_kn_smem":      Scale [K//G, N] buffered in SMEM ring (consumes extra SMEM slots)
      - "S_nk_zero_smem": Prepacked Scale [N, K//G] read directly G2R (zero SMEM for Scale)
      - "S_kn_zero_smem": Scale [K//G, N] read directly G2R (zero SMEM for Scale, coalesced N)
    """
    num_groups = K // group_size
    groups_per_k = block_K // group_size
    num_k_tiles = K // block_K

    if scale_mode == "S_kn_smem":

        @T.prim_func
        def w8a16_s_kn_smem(
            A: T.Tensor((M, K), "float16"),
            B_i8: T.Tensor((K, N), "int8"),
            S_kn: T.Tensor((num_groups, N), "float16"),
            Y: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(
                T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
            ) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), "float16")
                B_i8_shared = T.alloc_shared((block_K, block_N), "int8")
                S_shared = T.alloc_shared((groups_per_k, block_N), "float16")
                B_f16_shared = T.alloc_shared((block_K, block_N), "float16")
                C_local = T.alloc_fragment((block_M, block_N), "float")
                T.clear(C_local)
                for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    T.copy(B_i8[ko * block_K, bx * block_N], B_i8_shared)
                    T.copy(S_kn[ko * groups_per_k, bx * block_N], S_shared)
                    for k, n in T.Parallel(block_K, block_N):
                        B_f16_shared[k, n] = (
                            T.Cast("float16", B_i8_shared[k, n]) * S_shared[k // group_size, n]
                        )
                    T.gemm(A_shared, B_f16_shared, C_local)
                T.copy(C_local, Y[by * block_M, bx * block_N])

        return w8a16_s_kn_smem

    if scale_mode == "S_kn_zero_smem":

        @T.prim_func
        def w8a16_s_kn_zero_smem(
            A: T.Tensor((M, K), "float16"),
            B_i8: T.Tensor((K, N), "int8"),
            S_kn: T.Tensor((num_groups, N), "float16"),
            Y: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(
                T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
            ) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), "float16")
                B_i8_shared = T.alloc_shared((block_K, block_N), "int8")
                B_f16_shared = T.alloc_shared((block_K, block_N), "float16")
                C_local = T.alloc_fragment((block_M, block_N), "float")
                T.clear(C_local)
                for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    T.copy(B_i8[ko * block_K, bx * block_N], B_i8_shared)
                    for k, n in T.Parallel(block_K, block_N):
                        B_f16_shared[k, n] = (
                            T.Cast("float16", B_i8_shared[k, n])
                            * S_kn[ko * groups_per_k + (k // group_size), bx * block_N + n]
                        )
                    T.gemm(A_shared, B_f16_shared, C_local)
                T.copy(C_local, Y[by * block_M, bx * block_N])

        return w8a16_s_kn_zero_smem

    if scale_mode == "S_nk_zero_smem":

        @T.prim_func
        def w8a16_s_nk_zero_smem(
            A: T.Tensor((M, K), "float16"),
            B_i8: T.Tensor((K, N), "int8"),
            S_nk: T.Tensor((N, num_groups), "float16"),
            Y: T.Tensor((M, N), "float16"),
        ):
            with T.Kernel(
                T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
            ) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), "float16")
                B_i8_shared = T.alloc_shared((block_K, block_N), "int8")
                B_f16_shared = T.alloc_shared((block_K, block_N), "float16")
                C_local = T.alloc_fragment((block_M, block_N), "float")
                T.clear(C_local)
                for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    T.copy(B_i8[ko * block_K, bx * block_N], B_i8_shared)
                    for k, n in T.Parallel(block_K, block_N):
                        B_f16_shared[k, n] = (
                            T.Cast("float16", B_i8_shared[k, n])
                            * S_nk[bx * block_N + n, ko * groups_per_k + (k // group_size)]
                        )
                    T.gemm(A_shared, B_f16_shared, C_local)
                T.copy(C_local, Y[by * block_M, bx * block_N])

        return w8a16_s_nk_zero_smem

    raise ValueError(f"Unsupported scale_mode: {scale_mode}")


def build_matched_filter_prim_func(
    *,
    B: int = 4096,
    C: int = 32,
    T_len: int = 128,
    block_B: int = 64,
    block_T: int = 32,
    threads: int = 64,
    use_smem_ring: bool = False,
    num_stages: int = 3,
    layout: str = "BCT",
) -> tvm.tirx.PrimFunc:
    """Exp 1B Channel Matched Filter: compares zero-SMEM RegDirect (d=1) vs RingSMEM (d=3).

    layout:
      - "BCT": uncoalesced batch-major Sig[B, C, T] (threads strided along B by C*T)
      - "CTB": coalesced channel-time-batch Sig[C, T, B] (consecutive threads unit-stride on B)
    """
    num_t_tiles = T_len // block_T

    if layout == "CTB":
        if not use_smem_ring:

            @T.prim_func
            def matched_filter_ctb_reg_direct(
                Sig: T.Tensor((C, T_len, B), "float32"),
                Tpl: T.Tensor((C, T_len), "float32"),
                Out: T.Tensor((C, B), "float32"),
            ):
                with T.Kernel(T.ceildiv(B, block_B), C, threads=threads) as (bx, by):
                    tid = T.get_thread_binding(0)
                    acc = T.alloc_local((1,), "float32")
                    acc[0] = 0.0
                    for to in T.serial(T_len // 4):
                        for ti in T.unroll(4):
                            t = to * 4 + ti
                            acc[0] = acc[0] + Sig[by, t, bx * block_B + tid] * Tpl[by, t]
                    Out[by, bx * block_B + tid] = acc[0]

            return matched_filter_ctb_reg_direct

        @T.prim_func
        def matched_filter_ctb_smem_ring(
            Sig: T.Tensor((C, T_len, B), "float32"),
            Tpl: T.Tensor((C, T_len), "float32"),
            Out: T.Tensor((C, B), "float32"),
        ):
            with T.Kernel(T.ceildiv(B, block_B), C, threads=threads) as (bx, by):
                Sig_s = T.alloc_shared((block_T, block_B), "float32")
                Tpl_s = T.alloc_shared((block_T,), "float32")
                acc = T.alloc_fragment((block_B,), "float32")
                T.clear(acc)
                for ko in T.Pipelined(num_t_tiles, num_stages=num_stages):
                    for tt, i in T.Parallel(block_T, block_B):
                        Sig_s[tt, i] = Sig[by, ko * block_T + tt, bx * block_B + i]
                    for tt in T.Parallel(block_T):
                        Tpl_s[tt] = Tpl[by, ko * block_T + tt]
                    for i in T.Parallel(block_B):
                        for tt in T.serial(block_T):
                            acc[i] = acc[i] + Sig_s[tt, i] * Tpl_s[tt]
                for i in T.Parallel(block_B):
                    Out[by, bx * block_B + i] = acc[i]

        return matched_filter_ctb_smem_ring

    if layout != "BCT":
        raise ValueError(f"Unsupported matched filter layout: {layout}")

    if not use_smem_ring:

        @T.prim_func
        def matched_filter_reg_direct(
            Sig: T.Tensor((B, C, T_len), "float32"),
            Tpl: T.Tensor((C, T_len), "float32"),
            Out: T.Tensor((B, C), "float32"),
        ):
            with T.Kernel(T.ceildiv(B, block_B), C, threads=threads) as (bx, by):
                tid = T.get_thread_binding(0)
                acc = T.alloc_local((1,), "float32")
                acc[0] = 0.0
                for t in T.serial(T_len):
                    acc[0] = acc[0] + Sig[bx * block_B + tid, by, t] * Tpl[by, t]
                Out[bx * block_B + tid, by] = acc[0]

        return matched_filter_reg_direct

    @T.prim_func
    def matched_filter_smem_ring(
        Sig: T.Tensor((B, C, T_len), "float32"),
        Tpl: T.Tensor((C, T_len), "float32"),
        Out: T.Tensor((B, C), "float32"),
    ):
        with T.Kernel(T.ceildiv(B, block_B), C, threads=threads) as (bx, by):
            Sig_s = T.alloc_shared((block_B, block_T), "float32")
            Tpl_s = T.alloc_shared((block_T,), "float32")
            acc = T.alloc_fragment((block_B,), "float32")
            T.clear(acc)
            for ko in T.Pipelined(num_t_tiles, num_stages=num_stages):
                for i, tt in T.Parallel(block_B, block_T):
                    Sig_s[i, tt] = Sig[bx * block_B + i, by, ko * block_T + tt]
                for tt in T.Parallel(block_T):
                    Tpl_s[tt] = Tpl[by, ko * block_T + tt]
                for i in T.Parallel(block_B):
                    for tt in T.serial(block_T):
                        acc[i] = acc[i] + Sig_s[i, tt] * Tpl_s[tt]
            for i in T.Parallel(block_B):
                Out[bx * block_B + i, by] = acc[i]

    return matched_filter_smem_ring


def build_shared_kv_mla_prim_func(
    *,
    M: int = 256,
    S: int = 512,
    D: int = 64,
    block_M: int = 64,
    block_N: int = 64,
    threads: int = 128,
    num_stages: int = 3,
    decouple_fanout: bool = True,
) -> tvm.tirx.PrimFunc:
    """Exp 2B Shared-KV FanOut projection O = (Q @ KV^T) @ KV using a single shared KV latent."""
    num_s_tiles = S // block_N

    if decouple_fanout:

        @T.prim_func
        def shared_kv_mla_decoupled(
            Q: T.Tensor((M, D), "float16"),
            KV: T.Tensor((S, D), "float16"),
            O: T.Tensor((M, D), "float16"),
        ):
            with T.Kernel(T.ceildiv(M, block_M), threads=threads) as bx:
                Q_s = T.alloc_shared((block_M, D), "float16")
                KV_s = T.alloc_shared((block_N, D), "float16")
                KV_v_s = T.alloc_shared((block_N, D), "float16")
                S_loc = T.alloc_fragment((block_M, block_N), "float")
                P_frag = T.alloc_fragment((block_M, block_N), "float16")
                O_loc = T.alloc_fragment((block_M, D), "float")
                T.copy(Q[bx * block_M, 0], Q_s)
                T.clear(O_loc)
                for ko in T.Pipelined(num_s_tiles, num_stages=num_stages):
                    T.copy(KV[ko * block_N, 0], KV_s)
                    T.copy(KV_s, KV_v_s)
                    T.clear(S_loc)
                    T.gemm(Q_s, KV_s, S_loc, transpose_B=True)
                    T.copy(S_loc, P_frag)
                    T.gemm(P_frag, KV_v_s, O_loc)
                T.copy(O_loc, O[bx * block_M, 0])

        return shared_kv_mla_decoupled

    @T.prim_func
    def shared_kv_mla_native(
        Q: T.Tensor((M, D), "float16"),
        KV: T.Tensor((S, D), "float16"),
        O: T.Tensor((M, D), "float16"),
    ):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as bx:
            Q_s = T.alloc_shared((block_M, D), "float16")
            KV_s = T.alloc_shared((block_N, D), "float16")
            S_loc = T.alloc_fragment((block_M, block_N), "float")
            P_frag = T.alloc_fragment((block_M, block_N), "float16")
            O_loc = T.alloc_fragment((block_M, D), "float")
            T.copy(Q[bx * block_M, 0], Q_s)
            T.clear(O_loc)
            for ko in T.Pipelined(num_s_tiles, num_stages=1):
                T.copy(KV[ko * block_N, 0], KV_s)
                T.clear(S_loc)
                T.gemm(Q_s, KV_s, S_loc, transpose_B=True)
                T.copy(S_loc, P_frag)
                T.gemm(P_frag, KV_s, O_loc)
            T.copy(O_loc, O[bx * block_M, 0])

    return shared_kv_mla_native


def build_chained_dequant_gemm_prim_func(
    *,
    M: int = 256,
    K: int = 256,
    D: int = 64,
    block_M: int = 64,
    block_N: int = 64,
    threads: int = 128,
    num_stages: int = 2,
) -> tvm.tirx.PrimFunc:
    """Vanilla SS Chained Dequant-K Attention-like GEMM: S = Q @ deq(K_i8)^T, O = S @ V.

    Tests direct chained GEMM duality (S_loc is both GEMM1 accumulator and GEMM2 LHS)
    where C++ ApplyLayPipePlanPass automatically inserts a shared.dyn transpose bridge
    and rewrites signed int8 -> fp16 via FastSubByteCast.
    """
    num_k_tiles = K // block_N

    @T.prim_func
    def chained_dequant_gemm_ss(
        Q: T.Tensor((M, D), "float16"),
        K_i8: T.Tensor((K, D), "int8"),
        Sc: T.Tensor((K,), "float16"),
        V: T.Tensor((K, D), "float16"),
        O: T.Tensor((M, D), "float16"),
    ):
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as bx:
            Q_s = T.alloc_shared((block_M, D), "float16")
            Kq_s = T.alloc_shared((block_N, D), "int8")
            Kf_s = T.alloc_shared((block_N, D), "float16")
            V_s = T.alloc_shared((block_N, D), "float16")
            S_loc = T.alloc_fragment((block_M, block_N), "float16")
            O_loc = T.alloc_fragment((block_M, D), "float32")
            T.copy(Q[bx * block_M, 0], Q_s)
            T.clear(O_loc)
            for ko in T.Pipelined(num_k_tiles, num_stages=num_stages):
                T.copy(K_i8[ko * block_N, 0], Kq_s)
                T.copy(V[ko * block_N, 0], V_s)
                for n, d in T.Parallel(block_N, D):
                    Kf_s[n, d] = T.cast(Kq_s[n, d], "float16") * Sc[ko * block_N + n]
                T.clear(S_loc)
                T.gemm(Q_s, Kf_s, S_loc, transpose_B=True)
                T.gemm(S_loc, V_s, O_loc)
            T.copy(O_loc, O[bx * block_M, 0])

    return chained_dequant_gemm_ss

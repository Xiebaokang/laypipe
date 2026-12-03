"""Automatic bit-exact Dual Codegen repack_kernel emitter from F2Matrix A_new.

Generates both CPU NumPy reference repackers and JIT-compiled TileLang GPU
repack kernels directly from the inverse F2 bit-mapping A_new^{-1} — zero
hand-written _get_perms() tables.
"""

import math
from typing import Callable

import numpy as np

from laypipe.algebra import F2Matrix


def unpack_rowmajor_int4_u8(w_packed_u8: np.ndarray) -> np.ndarray:
    """Unpack row-major [K, N//2] uint8 (2 nibbles/byte, low=even n) -> [K, N] uint8."""
    assert w_packed_u8.dtype == np.uint8 and w_packed_u8.ndim == 2
    k, n_half = w_packed_u8.shape
    out = np.empty((k, n_half * 2), dtype=np.uint8)
    out[:, 0::2] = w_packed_u8 & 0x0F
    out[:, 1::2] = (w_packed_u8 >> 4) & 0x0F
    return out


def pack_rowmajor_int4_u8(w_int4: np.ndarray) -> np.ndarray:
    """Pack [K, N] uint8 values in [0..15] into row-major [K, N//2] uint8."""
    assert w_int4.ndim == 2 and w_int4.shape[1] % 2 == 0
    lo = w_int4[:, 0::2].astype(np.uint8) & 0x0F
    hi = w_int4[:, 1::2].astype(np.uint8) & 0x0F
    return (lo | (hi << 4)).astype(np.uint8)


def repack_subbyte_cpu(
    w_packed_u8: np.ndarray,
    a_matrix: F2Matrix,
    *,
    elem_bits: int = 4,
    tile_k: int = 16,
    tile_n: int = 16,
) -> np.ndarray:
    """Generic bit-exact CPU repacker for ANY elem_bits in {2, 4, 8} driven purely by A_new^{-1}.

    Zero operator/Marlin special cases: unpacks elems_per_byte = 8 // elem_bits values per
    row-major input byte and packs elems_per_word = 32 // elem_bits values per uint32 lane
    word strictly according to `y = A_new^{-1} * phys`.
    """
    if elem_bits not in (2, 4, 8):
        raise ValueError(f"elem_bits must be in (2, 4, 8), got {elem_bits}")
    a_inv = a_matrix.inverse()
    if a_inv is None:
        raise ValueError("a_matrix must be invertible")

    elems_per_byte = 8 // elem_bits
    elems_per_word = 32 // elem_bits
    val_mask = (1 << elem_bits) - 1
    k_total, n_packed = w_packed_u8.shape
    n_total = n_packed * elems_per_byte
    assert k_total % tile_k == 0 and n_total % tile_n == 0

    k_bits = tile_k.bit_length() - 1
    n_bits = tile_n.bit_length() - 1
    assert a_matrix.num_rows == k_bits + n_bits
    k_mask = tile_k - 1
    n_mask = tile_n - 1
    words_per_tile = (tile_k * tile_n) // elems_per_word
    epw_bits = elems_per_word.bit_length() - 1
    epb_mask = elems_per_byte - 1
    epb_shift = elems_per_byte.bit_length() - 1

    tk_num = k_total // tile_k
    tn_num = n_total // tile_n
    out = np.zeros((tk_num, tn_num, words_per_tile), dtype=np.uint32)

    for word_idx in range(words_per_tile):
        acc = np.zeros((tk_num, tn_num), dtype=np.uint32)
        for sub in range(elems_per_word):
            phys = (word_idx << epw_bits) | sub
            y = a_inv.apply(phys)
            kl = y & k_mask
            nl = (y >> k_bits) & n_mask
            byte_col = nl >> epb_shift
            sub_in_byte = nl & epb_mask
            raw_b = w_packed_u8[kl::tile_k, byte_col::(tile_n // elems_per_byte)].astype(np.uint32)
            vals = (raw_b >> np.uint32(sub_in_byte * elem_bits)) & np.uint32(val_mask)
            acc |= vals << np.uint32(sub * elem_bits)
        out[:, :, word_idx] = acc
    return out.view(np.int32)


def build_tilelang_subbyte_repack_kernel(
    k_total: int,
    n_total: int,
    a_matrix: F2Matrix,
    *,
    elem_bits: int = 4,
    tile_k: int = 16,
    tile_n: int = 16,
) -> Callable:
    """Generic TileLang GPU repack_kernel emitter for ANY elem_bits in {2, 4, 8} from A_new^{-1}."""
    if elem_bits not in (2, 4, 8):
        raise ValueError(f"elem_bits must be in (2, 4, 8), got {elem_bits}")
    import tilelang
    import tilelang.language as T

    a_inv = a_matrix.inverse()
    if a_inv is None:
        raise ValueError("a_matrix must be invertible")

    elems_per_byte = 8 // elem_bits
    elems_per_word = 32 // elem_bits
    val_mask = (1 << elem_bits) - 1
    assert k_total % tile_k == 0 and n_total % tile_n == 0
    k_bits = tile_k.bit_length() - 1
    n_bits = tile_n.bit_length() - 1
    total_bits = k_bits + n_bits
    assert a_inv.num_rows == total_bits and a_inv.num_cols == total_bits

    tk_num = k_total // tile_k
    tn_num = n_total // tile_n
    words_per_tile = (tile_k * tile_n) // elems_per_word
    epw_bits = elems_per_word.bit_length() - 1
    epb_mask = elems_per_byte - 1
    epb_shift = elems_per_byte.bit_length() - 1
    k_mask = tile_k - 1
    n_mask = tile_n - 1
    inv_cols = tuple(a_inv.cols)
    n_packed = n_total // elems_per_byte

    @tilelang.jit(out_idx=[-1])
    def _make_kernel():
        @T.prim_func
        def repack_subbyte_kernel(
            W_in: T.Tensor((k_total, n_packed), "uint8"),
            W_out: T.Tensor((tk_num, tn_num, words_per_tile), "int32"),
        ):
            with T.Kernel(tn_num, tk_num, threads=words_per_tile) as (tn, tk):
                lane = T.get_thread_binding(0)
                acc = T.alloc_local((1,), "int32")
                acc[0] = 0
                for sub in range(elems_per_word):
                    phys = (lane << epw_bits) | sub
                    y = T.int32(0)
                    for c, col_mask in enumerate(inv_cols):
                        if col_mask != 0:
                            y = y ^ (((phys >> c) & 1) * col_mask)
                    kl = y & k_mask
                    nl = (y >> k_bits) & n_mask
                    bval = T.Cast(
                        "int32", W_in[tk * tile_k + kl, (tn * tile_n + nl) >> epb_shift]
                    )
                    sub_val = (bval >> ((nl & epb_mask) * elem_bits)) & val_mask
                    acc[0] = acc[0] | (sub_val << (sub * elem_bits))
                W_out[tk, tn, lane] = acc[0]

        return repack_subbyte_kernel

    return _make_kernel()


def repack_4bit_cpu(
    w_packed_u8: np.ndarray,
    a_matrix: F2Matrix,
    tile_k: int = 16,
    tile_n: int = 16,
) -> np.ndarray:
    """4-bit convenience wrapper over generic `repack_subbyte_cpu(..., elem_bits=4)`."""
    return repack_subbyte_cpu(
        w_packed_u8, a_matrix, elem_bits=4, tile_k=tile_k, tile_n=tile_n
    )


def simulate_marlin_lop3_unpack_tile(packed_tile_i32: np.ndarray) -> np.ndarray:
    """Verify Marlin LOP3 bit extraction on a single 16x16 tile's 32 int32 lane words.

    Applies the exact 4 Marlin LOP3 masks ((q >> (4*p)) & 0x000F000F) to each
    lane's uint32 word (extracting nibble pairs (0,4), (1,5), (2,6), (3,7)) and
    places the resulting f16x2 (k, n) & (k+1, n) values via mma.m16n8k16 lane map.
    """
    words = packed_tile_i32.view(np.uint32)
    assert words.shape == (32,)
    out = np.zeros((16, 16), dtype=np.uint8)
    for lane in range(32):
        q = int(words[lane])
        # mma.m16n8k16 B-operand lane coordinates:
        #   l0, l1 -> k_pair_base = 2 * (lane & 3)
        #   l2, l3, l4 -> n_base = (lane >> 2) & 7
        k_base = 2 * (lane & 3)
        n_base = (lane >> 2) & 7
        for p in range(4):
            pair = (q >> (4 * p)) & 0x000F000F
            v_even = pair & 0xF          # nibble p   -> k = k_base + 8*(p>>1)
            v_odd = (pair >> 16) & 0xF   # nibble p+4 -> k = k_base + 8*(p>>1) + 1
            k0 = k_base + 8 * ((p >> 1) & 1)
            n0 = n_base + 8 * (p & 1)
            out[k0, n0] = v_even
            out[k0 + 1, n0] = v_odd
    return out


def repack_byte_tiled_cpu(
    src_u8: np.ndarray,
    a_matrix: F2Matrix,
    tile_d0: int = 256,
    tile_d1: int = 4,
) -> np.ndarray:
    """Bit-exact CPU reference byte-level tiled repacker supporting non-pow2 shapes.

    Handles arbitrary [D0, D1] uint8 tensors (e.g. MoE scale [N=512, G=90]) by
    tiling into [ceildiv(D0, tile_d0), ceildiv(D1, tile_d1), tile_d0 * tile_d1]
    ordered strictly by a_matrix^{-1}, zero-padding out-of-bounds tail elements.
    """
    a_inv = a_matrix.inverse()
    if a_inv is None:
        raise ValueError("a_matrix must be invertible")
    d0_total, d1_total = src_u8.shape
    b0 = tile_d0.bit_length() - 1
    b1 = tile_d1.bit_length() - 1
    assert a_matrix.num_rows == b0 + b1
    m0 = tile_d0 - 1
    m1 = tile_d1 - 1

    t0_num = math.ceil(d0_total / tile_d0)
    t1_num = math.ceil(d1_total / tile_d1)
    tile_elems = tile_d0 * tile_d1
    out = np.zeros((t0_num, t1_num, tile_elems), dtype=np.uint8)

    for phys in range(tile_elems):
        y = a_inv.apply(phys)
        l0 = y & m0
        l1 = (y >> b0) & m1
        for t0 in range(t0_num):
            g0 = t0 * tile_d0 + l0
            if g0 >= d0_total:
                continue
            for t1 in range(t1_num):
                g1 = t1 * tile_d1 + l1
                if g1 < d1_total:
                    out[t0, t1, phys] = src_u8[g0, g1]
    return out


def build_tilelang_4bit_repack_kernel(
    k_total: int,
    n_total: int,
    a_matrix: F2Matrix,
    tile_k: int = 16,
    tile_n: int = 16,
) -> Callable:
    """4-bit convenience wrapper over generic `build_tilelang_subbyte_repack_kernel(..., elem_bits=4)`."""
    return build_tilelang_subbyte_repack_kernel(
        k_total, n_total, a_matrix, elem_bits=4, tile_k=tile_k, tile_n=tile_n
    )


def build_tilelang_byte_repack_kernel(
    d0_total: int,
    d1_total: int,
    a_matrix: F2Matrix,
    tile_d0: int = 256,
    tile_d1: int = 4,
) -> Callable:
    """Auto-generate & JIT-compile a TileLang GPU byte-tiled repack_kernel from A_new^{-1}.

    Supports arbitrary non-power-of-2 shapes such as MoE scale [N=512, G=90].
    """
    import tilelang
    import tilelang.language as T

    a_inv = a_matrix.inverse()
    if a_inv is None:
        raise ValueError("a_matrix must be invertible")

    b0 = tile_d0.bit_length() - 1
    b1 = tile_d1.bit_length() - 1
    total_bits = b0 + b1
    assert a_inv.num_rows == total_bits and a_inv.num_cols == total_bits

    t0_num = math.ceil(d0_total / tile_d0)
    t1_num = math.ceil(d1_total / tile_d1)
    tile_elems = tile_d0 * tile_d1
    m0 = tile_d0 - 1
    m1 = tile_d1 - 1
    inv_cols = tuple(a_inv.cols)
    threads = min(256, tile_elems)
    iters = tile_elems // threads

    @tilelang.jit(out_idx=[-1])
    def _make_kernel():
        @T.prim_func
        def repack_byte_kernel(
            S_in: T.Tensor((d0_total, d1_total), "uint8"),
            S_out: T.Tensor((t0_num, t1_num, tile_elems), "uint8"),
        ):
            with T.Kernel(t1_num, t0_num, threads=threads) as (t1, t0):
                tid = T.get_thread_binding(0)
                for it in T.serial(iters):
                    phys = it * threads + tid
                    y = T.int32(0)
                    for c, col_mask in enumerate(inv_cols):
                        if col_mask != 0:
                            y = y ^ (((phys >> c) & 1) * col_mask)
                    l0 = y & m0
                    l1 = (y >> b0) & m1
                    g0 = t0 * tile_d0 + l0
                    g1 = t1 * tile_d1 + l1
                    val = T.if_then_else(
                        (g0 < d0_total) and (g1 < d1_total),
                        S_in[g0, g1],
                        T.uint8(0),
                    )
                    S_out[t0, t1, phys] = val

        return repack_byte_kernel

    return _make_kernel()

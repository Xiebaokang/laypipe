"""Stage 0 Unified Extended Linear Layout (ELL) over F2.

Unifies:
  1. Hardware coordinate filtration H = V_bit (+) V_reg (+) V_lane (+) V_warp;
  2. Logical tensor transforms (Triton `tl.trans`, TileLang `[j, i]` index swap,
     W4A16/FP8 sub-byte packing) as a single F2 linear operator;
  3. Stage-0 Default Memory Domain tags (`reg`, `smem_fixed`, `dual_mode`) so
     layout inference breaks the circular dependency with memory hierarchy selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from laypipe.algebra.f2_matrix import F2Matrix, LinearLayout
from laypipe.algebra.hybrid_stride import HybridAddressMap

MemoryDomain = Literal["reg", "smem_fixed", "dual_mode"]


@dataclass(frozen=True, slots=True)
class HardwareFiltration:
    """Graded F2 hardware vector space F0=(bit+reg) c F1=(F0+lane) c F2=(F1+warp)."""

    reg_bits: int
    lane_bits: int
    warp_bits: int = 0
    subbyte_bits: int = 0

    @property
    def f0_bits(self) -> int:
        return self.subbyte_bits + self.reg_bits

    @property
    def n(self) -> int:
        return self.f0_bits + self.lane_bits + self.warp_bits

    @property
    def f0_slice(self) -> range:
        return range(0, self.f0_bits)

    @property
    def lane_slice(self) -> range:
        return range(self.f0_bits, self.f0_bits + self.lane_bits)

    @property
    def f1_slice(self) -> range:
        return range(0, self.f0_bits + self.lane_bits)

    @property
    def warp_slice(self) -> range:
        return range(self.f0_bits + self.lane_bits, self.n)


@dataclass(frozen=True, slots=True)
class SubBytePackingOp:
    """Bit-level sub-word packing operator G_pack = (elem_bits, word_bits, P_bit).

    For sub-byte types (e.g. Marlin W4A16: elem_bits=4, word_bits=32 => 8 slots = 3 bit-index bits),
    bit_perm encodes the intra-word nibble permutation over GF(2) so mixed-precision unpacking
    conflicts are algebraically isomorphic to standard tensor layout permutations.
    """

    elem_bits: int = 16
    word_bits: int = 32
    bit_perm: F2Matrix | None = None

    @property
    def slots_per_word(self) -> int:
        return max(1, self.word_bits // max(1, self.elem_bits))

    @property
    def subbyte_index_bits(self) -> int:
        if self.elem_bits >= 8:
            return 0
        slots = self.slots_per_word
        return max(0, slots.bit_length() - 1)


@dataclass(frozen=True, slots=True)
class ExtendedLinearLayout:
    """Unified Stage-0 Extended Linear Layout L = (M_F2, G_pack, Domain, HBM_Map)."""

    layout: LinearLayout
    packing: SubBytePackingOp = SubBytePackingOp()
    domain: MemoryDomain = "reg"
    hbm_map: HybridAddressMap | None = None
    swizzle_b: int = 0
    tile_shape: tuple[int, ...] = ()

    @property
    def matrix(self) -> F2Matrix:
        return self.layout.matrix

    @property
    def elem_bits(self) -> int:
        return self.packing.elem_bits

    @property
    def filtration(self) -> HardwareFiltration:
        sub_b = self.layout.in_dims.get("bit", 0)
        reg_b = self.layout.in_dims.get("reg", 0)
        lane_b = self.layout.in_dims.get("lane", 0)
        warp_b = self.layout.in_dims.get("warp", 0)
        return HardwareFiltration(
            reg_bits=reg_b,
            lane_bits=lane_b,
            warp_bits=warp_b,
            subbyte_bits=sub_b,
        )

    @classmethod
    def from_tile_2d(
        cls,
        tile_shape: tuple[int, int] = (16, 16),
        *,
        num_warps: int = 4,
        elem_bits: int = 16,
        transposed: bool = False,
        domain: MemoryDomain = "reg",
        hbm_map: HybridAddressMap | None = None,
        subbyte_perm: F2Matrix | None = None,
        max_tile_bits: int = 12,
    ) -> "ExtendedLinearLayout":
        """Construct a canonical 2D ELL reflecting real tile dimensions, warps, & element bits.

        Caps total F2 rank to `max_tile_bits` (default 12 => up to 4096 elements per tile slice)
        so algebraic operations and bit-exact verification stay sub-millisecond while preserving
        exact reg/lane/warp filtration structure.
        """
        r_dim = max(2, int(tile_shape[0]))
        c_dim = max(2, int(tile_shape[1]))
        r_bits = max(1, (r_dim - 1).bit_length())
        c_bits = max(1, (c_dim - 1).bit_length())

        # Clamp gently if huge tile exceeds max_tile_bits while keeping row/col balance
        while r_bits + c_bits > max_tile_bits:
            if r_bits >= c_bits and r_bits > 4:
                r_bits -= 1
            elif c_bits > 4:
                c_bits -= 1
            else:
                break

        total_bits = r_bits + c_bits
        # Determine hardware filtration split: low reg bits (128-bit vectorization), lane=5, warp=log2(warps)
        vec_elems = max(1, 128 // max(1, elem_bits))
        vec_bits = min(c_bits, max(0, vec_elems.bit_length() - 1))
        lane_bits = min(5, max(0, total_bits - vec_bits))
        warp_bits_req = max(0, (max(1, num_warps) - 1).bit_length())
        warp_bits = min(warp_bits_req, max(0, total_bits - vec_bits - lane_bits))
        reg_bits = total_bits - lane_bits - warp_bits

        packing = SubBytePackingOp(elem_bits=elem_bits, word_bits=32, bit_perm=subbyte_perm)
        sub_bits = min(packing.subbyte_index_bits, reg_bits)
        pure_reg_bits = reg_bits - sub_bits

        # Canonical logical bit order: [col bits 0..c_bits-1 | row bits 0..r_bits-1]
        # (innermost contiguous dimension d1 occupies lowest address bits [0..c_bits)!)
        if not transposed:
            cols = [1 << i for i in range(total_bits)]
        else:
            # Transposed index swap [j, i] / tl.trans swaps row bits and col bits over F2!
            cols = [1 << ((i + c_bits) % total_bits) for i in range(total_bits)]

        mat = F2Matrix(total_bits, cols)
        if subbyte_perm is not None and sub_bits > 0 and subbyte_perm.num_rows == sub_bits:
            # Embed sub-byte intra-word permutation P_bit directly into lowest F0 bits!
            embed_cols = list(range(total_bits))
            full_cols = []
            for idx in embed_cols:
                if idx < sub_bits:
                    full_cols.append(subbyte_perm.cols[idx])
                else:
                    full_cols.append(1 << idx)
            mat = mat @ F2Matrix(total_bits, full_cols)

        in_dims: dict[str, int] = {}
        if sub_bits > 0:
            in_dims["bit"] = sub_bits
        if pure_reg_bits > 0 or not in_dims:
            in_dims["reg"] = pure_reg_bits
        in_dims["lane"] = lane_bits
        if warp_bits > 0:
            in_dims["warp"] = warp_bits

        out_dims = {"d1": c_bits, "d0": r_bits}
        ll = LinearLayout(in_dims=in_dims, out_dims=out_dims, matrix=mat)
        return cls(
            layout=ll,
            packing=packing,
            domain=domain,
            hbm_map=hbm_map,
            tile_shape=(r_dim, c_dim),
        )

    def with_transpose(self) -> "ExtendedLinearLayout":
        """Apply exact F2 logical coordinate swap (unifies Triton `tl.trans` & TileLang `[j, i]`)."""
        dims = list(self.layout.out_dims.items())
        if len(dims) < 2:
            return self
        b0 = dims[0][1]
        b1 = dims[1][1]
        total = self.matrix.num_rows
        if b0 + b1 > total:
            return self
        # Build swap matrix P_swap swapping bit-range [0..b0) and [b0..b0+b1)
        p_cols: list[int] = []
        for i in range(total):
            if i < b0:
                p_cols.append(1 << (i + b1))
            elif i < b0 + b1:
                p_cols.append(1 << (i - b0))
            else:
                p_cols.append(1 << i)
        p_swap = F2Matrix(total, p_cols)
        new_ll = LinearLayout(
            in_dims=dict(self.layout.in_dims),
            out_dims={dims[1][0]: b1, dims[0][0]: b0, **{k: v for k, v in dims[2:]}},
            matrix=p_swap @ self.matrix,
        )
        new_shape = (
            (self.tile_shape[1], self.tile_shape[0], *self.tile_shape[2:])
            if len(self.tile_shape) >= 2
            else self.tile_shape
        )
        return ExtendedLinearLayout(
            layout=new_ll,
            packing=self.packing,
            domain=self.domain,
            hbm_map=self.hbm_map,
            swizzle_b=self.swizzle_b,
            tile_shape=new_shape,
        )

    def with_domain(self, new_domain: MemoryDomain) -> "ExtendedLinearLayout":
        return ExtendedLinearLayout(
            layout=self.layout,
            packing=self.packing,
            domain=new_domain,
            hbm_map=self.hbm_map,
            swizzle_b=self.swizzle_b,
            tile_shape=self.tile_shape,
        )

    def vec_reg_bits(self, target_vec_bytes: int = 16) -> int:
        """Number of leading F0 bits required to reach target_vec_bytes (e.g. 16B = 128-bit)."""
        vec_elems = max(1, (target_vec_bytes * 8) // max(1, self.elem_bits))
        return min(self.filtration.f0_bits, max(0, vec_elems.bit_length() - 1))


def f2_submatrix_rank(mat: F2Matrix, row_indices: Sequence[int], col_indices: Sequence[int]) -> int:
    """Compute exact GF(2) rank of submatrix mat[row_indices, col_indices]."""
    projected_cols: list[int] = []
    for c in col_indices:
        col_val = mat.cols[c]
        proj = 0
        for out_bit, r in enumerate(row_indices):
            if (col_val >> r) & 1:
                proj |= 1 << out_bit
        if proj:
            projected_cols.append(proj)
    basis: list[int] = []
    for v in projected_cols:
        x = v
        for b in basis:
            msb = b.bit_length() - 1
            if (x >> msb) & 1:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


def leading_contiguous_vec_bits(cols: Sequence[int], f0_bits: int) -> int:
    """Count contiguous leading logical bits {0, 1, ..., k-1} covered by F0 columns."""
    covered = 0
    for c in range(min(f0_bits, len(cols))):
        v = cols[c]
        if v != 0 and (v & (v - 1)) == 0:
            covered |= 1 << (v.bit_length() - 1)
    k = 0
    while (covered >> k) & 1:
        k += 1
    return k

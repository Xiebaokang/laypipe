"""Hybrid F2-tile + non-power-of-2 integer-stride HBM address mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from laypipe.algebra.f2_matrix import F2Matrix


@dataclass(frozen=True, slots=True)
class HybridAddressMap:
    """Maps logical coordinate bits [dim0_bits..., dim1_bits...] -> element units.

    When strides are powers of 2 and dims are powers of 2, degrades cleanly to an
    exact F2Matrix; when strides are arbitrary integers (e.g. MoE scale stride_n=90),
    preserves exact integer bit-weights for Hybrid G2R sector & width analysis.
    """

    out_dims: dict[str, int]
    elem_bits: int
    bit_strides_units: tuple[int, ...]

    @classmethod
    def from_strides(
        cls,
        out_dims: dict[str, int],
        dim_strides_units: Sequence[int],
        elem_bits: int = 16,
    ) -> "HybridAddressMap":
        if len(dim_strides_units) != len(out_dims):
            raise ValueError("dim_strides_units must match out_dims count")
        bit_strides: list[int] = []
        for nbits, base_stride in zip(out_dims.values(), dim_strides_units):
            for b in range(nbits):
                bit_strides.append(int(base_stride) * (1 << b))
        return cls(dict(out_dims), int(elem_bits), tuple(bit_strides))

    def is_power_of_two_f2(self) -> bool:
        return all(s > 0 and (s & (s - 1)) == 0 for s in self.bit_strides_units)

    def to_f2_matrix(self) -> F2Matrix:
        if not self.is_power_of_two_f2():
            raise ValueError("Non-power-of-2 stride cannot be converted to pure F2Matrix")
        max_stride = max(self.bit_strides_units, default=1)
        num_addr_bits = max(len(self.bit_strides_units), max_stride.bit_length())
        cols = []
        for s in self.bit_strides_units:
            bit_pos = s.bit_length() - 1
            cols.append(1 << bit_pos)
        return F2Matrix(num_addr_bits, cols)

    def eval_units(self, logical_coord_mask: int) -> int:
        addr = 0
        for r, s in enumerate(self.bit_strides_units):
            if (logical_coord_mask >> r) & 1:
                addr += s
        return addr

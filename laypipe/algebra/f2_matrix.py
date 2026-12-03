"""Python wrapper for the C++17 bitmask F2 matrix engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import tvm_ffi

from laypipe._ffi import load_core

_FFI_CACHE: dict[str, object] = {}


def _get_fn(name: str):
    if name not in _FFI_CACHE:
        load_core()
        fn = tvm_ffi.get_global_func(name)
        if fn is None:
            raise RuntimeError(f"Missing C++ tvm_ffi function: {name}")
        _FFI_CACHE[name] = fn
    return _FFI_CACHE[name]


class F2Matrix:
    """Binary (num_rows x num_cols) matrix over GF(2) backed by C++17 bitmasks."""

    __slots__ = ("num_rows", "num_cols", "cols")

    def __init__(self, num_rows: int, cols: Sequence[int]) -> None:
        if not (0 <= num_rows <= 64) or len(cols) > 64:
            raise ValueError(f"F2Matrix supports up to 64x64, got {num_rows}x{len(cols)}")
        mask = (1 << num_rows) - 1
        self.num_rows = int(num_rows)
        self.cols = tuple(int(c) & mask for c in cols)
        self.num_cols = len(self.cols)

    @classmethod
    def from_rows(cls, rows: Sequence[Sequence[int]]) -> "F2Matrix":
        num_rows = len(rows)
        num_cols = len(rows[0]) if num_rows > 0 else 0
        cols = [0] * num_cols
        for r, row in enumerate(rows):
            if len(row) != num_cols:
                raise ValueError("Inconsistent row length")
            for c, val in enumerate(row):
                if int(val) & 1:
                    cols[c] |= 1 << r
        return cls(num_rows, cols)

    @classmethod
    def identity(cls, n: int) -> "F2Matrix":
        return cls(n, [1 << i for i in range(n)])

    @classmethod
    def zero(cls, num_rows: int, num_cols: int) -> "F2Matrix":
        return cls(num_rows, [0] * num_cols)

    @classmethod
    def from_col_bits(cls, num_rows: int, col_bit_lists: Sequence[Sequence[int]]) -> "F2Matrix":
        cols: list[int] = []
        for bits in col_bit_lists:
            v = 0
            for b in bits:
                v ^= 1 << int(b)
            cols.append(v)
        return cls(num_rows, cols)

    @classmethod
    def make_xor_swizzle(cls, num_bits: int, b_bits: int, m_base: int, s_shift: int) -> "F2Matrix":
        cols = _get_fn("laypipe.f2_make_swizzle")(num_bits, b_bits, m_base, s_shift)
        return cls(num_bits, [int(x) for x in cols])

    def get_bit(self, r: int, c: int) -> int:
        return (self.cols[c] >> r) & 1

    def apply(self, x: int) -> int:
        y = 0
        for c, col in enumerate(self.cols):
            if (x >> c) & 1:
                y ^= col
        return y

    def to_rows(self) -> list[list[int]]:
        return [[self.get_bit(r, c) for c in range(self.num_cols)] for r in range(self.num_rows)]

    def is_identity(self) -> bool:
        return self.num_rows == self.num_cols and all(
            c == (1 << i) for i, c in enumerate(self.cols)
        )

    def is_lower_atomic_identity(self, k: int) -> bool:
        return bool(
            _get_fn("laypipe.f2_is_lower_atomic_identity")(self.num_rows, list(self.cols), int(k))
        )

    def rank(self) -> int:
        return int(_get_fn("laypipe.f2_rank_u64")(list(self.cols)))

    def compose(self, other: "F2Matrix") -> "F2Matrix":
        if self.num_cols != other.num_rows:
            raise ValueError(
                f"Cannot compose {self.num_rows}x{self.num_cols} with {other.num_rows}x{other.num_cols}"
            )
        cols = _get_fn("laypipe.f2_compose")(
            self.num_rows, list(self.cols), other.num_rows, list(other.cols)
        )
        return F2Matrix(self.num_rows, [int(x) for x in cols])

    def __matmul__(self, other: "F2Matrix") -> "F2Matrix":
        return self.compose(other)

    def solve_left(self, rhs: "F2Matrix") -> "F2Matrix | None":
        """Solve self * X = rhs over GF(2). Returns canonical X or None."""
        sol = _get_fn("laypipe.f2_solve_left")(
            self.num_rows, list(self.cols), rhs.num_rows, list(rhs.cols)
        )
        if sol is None:
            return None
        return F2Matrix(self.num_cols, [int(x) for x in sol])

    def inverse(self) -> "F2Matrix | None":
        if self.num_rows != self.num_cols:
            return None
        return self.solve_left(F2Matrix.identity(self.num_rows))

    def invert_and_compose(self, src: "F2Matrix") -> "F2Matrix | None":
        """Compute T = self^{-1} * src satisfying self * T = src."""
        return self.solve_left(src)

    def nullspace_basis(self) -> list[int]:
        basis = _get_fn("laypipe.f2_nullspace")(self.num_rows, list(self.cols))
        return [int(x) for x in basis]

    def quotient_level(
        self,
        row_dim_bits: Sequence[int],
        col_dim_bits: Sequence[int],
        dim_names: Sequence[str],
    ) -> str:
        return str(
            _get_fn("laypipe.f2_quotient_level")(
                self.num_rows,
                list(self.cols),
                [int(v) for v in row_dim_bits],
                [int(v) for v in col_dim_bits],
                list(dim_names),
            )
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, F2Matrix):
            return False
        return self.num_rows == other.num_rows and self.cols == other.cols

    def __repr__(self) -> str:
        return f"F2Matrix({self.num_rows}x{self.num_cols}, cols={[hex(c) for c in self.cols]})"


@dataclass(frozen=True, slots=True)
class LinearLayout:
    """Named-dimension F2 linear layout mapping hardware dims -> logical coords."""

    in_dims: dict[str, int]
    out_dims: dict[str, int]
    matrix: F2Matrix

    def __post_init__(self) -> None:
        if sum(self.in_dims.values()) != self.matrix.num_cols:
            raise ValueError("Sum of in_dims bits must match matrix.num_cols")
        if sum(self.out_dims.values()) != self.matrix.num_rows:
            raise ValueError("Sum of out_dims bits must match matrix.num_rows")

    @classmethod
    def from_basis_map(
        cls,
        in_dims: Mapping[str, Sequence[Sequence[int]]],
        out_dims: Mapping[str, int],
    ) -> "LinearLayout":
        out_offsets: dict[str, int] = {}
        cur = 0
        for name, nbits in out_dims.items():
            out_offsets[name] = cur
            cur += int(nbits)
        in_sizes: dict[str, int] = {}
        cols: list[int] = []
        for in_name, basis_list in in_dims.items():
            in_sizes[in_name] = len(basis_list)
            for vec in basis_list:
                if len(vec) != len(out_dims):
                    raise ValueError(f"Basis vector in {in_name} length mismatch")
                mask = 0
                for out_name, val in zip(out_dims.keys(), vec):
                    mask |= (int(val) & ((1 << out_dims[out_name]) - 1)) << out_offsets[out_name]
                cols.append(mask)
        return cls(in_sizes, dict(out_dims), F2Matrix(cur, cols))

    def compose(self, other: "LinearLayout") -> "LinearLayout":
        return LinearLayout(other.in_dims, self.out_dims, self.matrix @ other.matrix)

    def invert_and_compose(self, src: "LinearLayout") -> F2Matrix | None:
        return self.matrix.invert_and_compose(src.matrix)

    def quotient_level(self, src: "LinearLayout") -> str:
        t = self.invert_and_compose(src)
        if t is None:
            return "unsolvable"
        names = list(self.in_dims.keys())
        if list(src.in_dims.keys()) != names:
            common = [n for n in names if n in src.in_dims]
            return t.quotient_level(
                [self.in_dims[n] for n in common],
                [src.in_dims[n] for n in common],
                common,
            )
        return t.quotient_level(
            [self.in_dims[n] for n in names],
            [src.in_dims[n] for n in names],
            names,
        )

    def nullspace_dim(self) -> int:
        return len(self.matrix.nullspace_basis())

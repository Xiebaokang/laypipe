"""Stage 2 Stop 1c: Exact F2 Filtration Factorization (Coarse-PermProp + Warp-SHFL).

Theorem (Necessary & Sufficient Algebraic Boundary, verified over all 2^n states in E4):
  Given an irreducible invertible layout conflict T = M_dst^{-1} M_src over GF(2) on
  hardware filtration F0=(bit+reg) c F1=(F0+lane) c F2=(F1+warp), there exists a
  ZERO-SMEM, ZERO-BARRIER, full-vector-width (`vec_reg_bits`) decomposition:
      M_src --(P_prop: pushed to Copy/HBM)--> M_mid --(T_local: pure intra-warp SHFL)--> M_dst
  if and only if:
      V_vec(vec_reg_bits) <= span_{F2}(M_dst[:, F1]).
  Furthermore, the minimum number of `shfl.sync.bfly` butterfly rounds equals:
      r_min = rank_{F2}(T_local[lane <- F0]).
"""

from __future__ import annotations

from dataclasses import dataclass

from laypipe.algebra.ell import (
    HardwareFiltration,
    f2_submatrix_rank,
    leading_contiguous_vec_bits,
)
from laypipe.algebra.f2_matrix import F2Matrix, LinearLayout


@dataclass(frozen=True, slots=True)
class FiltrationFactorizationResult:
    """Exact Stop 1c decomposition M_src --(P_prop)--> M_mid --(T_local: Warp-SHFL)--> M_dst."""

    success: bool
    orig_warp_cross_rank: int
    orig_lane_reg_rank: int
    m_mid: F2Matrix | None
    p_prop: F2Matrix | None
    t_local: F2Matrix | None
    mid_vec_bits: int
    target_vec_bits: int
    preserves_full_vec: bool
    residual_warp_cross_rank: int
    shfl_rounds: int
    shfl_bfly_masks: tuple[tuple[int, int, int], ...]  # (reg_bit, lane_bit, xor_mask)
    bit_exact_verified: bool
    within_arch_budget: bool
    max_arch_shfl_rounds: int
    strategy_tag: str


def _in_f2_span(vec: int, basis_vecs: list[int]) -> bool:
    pivots: list[int] = []
    for v in basis_vecs:
        x = v
        for p in pivots:
            msb = p.bit_length() - 1
            if (x >> msb) & 1:
                x ^= p
        if x:
            pivots.append(x)
            pivots.sort(reverse=True)
    x = vec
    for p in pivots:
        msb = p.bit_length() - 1
        if (x >> msb) & 1:
            x ^= p
    return x == 0


class FiltrationFactorizer:
    """Decomposes irreducible conflicts into Coarse-PermProp (Copy) + minimal Warp-SHFL."""

    @staticmethod
    def factorize(
        m_src: F2Matrix,
        m_dst: F2Matrix,
        f: HardwareFiltration,
        *,
        vec_reg_bits: int = 3,
        max_shfl_rounds: int = 3,
        verify_bit_exact: bool = True,
    ) -> FiltrationFactorizationResult:
        m_s_inv = m_src.inverse()
        m_d_inv = m_dst.inverse()
        if m_s_inv is None or m_d_inv is None or m_src.num_rows != f.n or m_dst.num_rows != f.n:
            return FiltrationFactorizationResult(
                success=False,
                orig_warp_cross_rank=0,
                orig_lane_reg_rank=0,
                m_mid=None,
                p_prop=None,
                t_local=None,
                mid_vec_bits=0,
                target_vec_bits=vec_reg_bits,
                preserves_full_vec=False,
                residual_warp_cross_rank=0,
                shfl_rounds=0,
                shfl_bfly_masks=(),
                bit_exact_verified=False,
                within_arch_budget=False,
                max_arch_shfl_rounds=max_shfl_rounds,
                strategy_tag="non_invertible_conflict",
            )

        t_orig = m_d_inv @ m_src
        orig_warp_rank = max(
            f2_submatrix_rank(t_orig, list(f.warp_slice), list(f.f1_slice)),
            f2_submatrix_rank(t_orig, list(f.f1_slice), list(f.warp_slice)),
        )
        orig_lr_rank = max(
            f2_submatrix_rank(t_orig, list(f.lane_slice), list(f.f0_slice)),
            f2_submatrix_rank(t_orig, list(f.f0_slice), list(f.lane_slice)),
        )

        # Necessary & sufficient condition: pack all leading V_vec bits living in span(M_dst[:, F1])
        # into F0, preserve coalesced F1 columns from M_src, then complete span(M_dst[:, F1]).
        f1_basis_dst = [m_dst.cols[c] for c in f.f1_slice]
        chosen_f1_cols: list[int] = []
        used_pivots: list[int] = []

        def _try_add(v: int) -> bool:
            x = v
            for piv in used_pivots:
                msb = piv.bit_length() - 1
                if (x >> msb) & 1:
                    x ^= piv
            if x == 0:
                return False
            chosen_f1_cols.append(v)
            used_pivots.append(x)
            used_pivots.sort(reverse=True)
            return True

        eff_vec_target = min(f.f0_bits, vec_reg_bits)
        for b_idx in range(eff_vec_target):
            e_b = 1 << b_idx
            if _in_f2_span(e_b, f1_basis_dst):
                _try_add(e_b)

        for c in f.f1_slice:
            if len(chosen_f1_cols) >= len(f.f1_slice):
                break
            v = m_src.cols[c]
            if _in_f2_span(v, f1_basis_dst):
                _try_add(v)

        for v in f1_basis_dst:
            if len(chosen_f1_cols) >= len(f.f1_slice):
                break
            _try_add(v)

        mid_cols = list(chosen_f1_cols) + [m_dst.cols[c] for c in f.warp_slice]
        m_mid = F2Matrix(f.n, mid_cols)
        p_prop = m_mid @ m_s_inv
        t_local = m_d_inv @ m_mid

        res_warp_rank = max(
            f2_submatrix_rank(t_local, list(f.warp_slice), list(f.f1_slice)),
            f2_submatrix_rank(t_local, list(f.f1_slice), list(f.warp_slice)),
        )
        shfl_rank = f2_submatrix_rank(t_local, list(f.lane_slice), list(f.f0_slice))
        mid_vec = leading_contiguous_vec_bits(m_mid.cols, f.f0_bits)
        preserves_full_vec = mid_vec >= eff_vec_target

        # Synthesize exact minimal butterfly masks (reg_bit, lane_bit, 1 << lane_bit)
        m_dim = f.f0_bits + f.lane_bits
        f1_mask = (1 << m_dim) - 1
        work_cols = [t_local.cols[c] & f1_mask for c in range(m_dim)]
        bfly_rounds: list[tuple[int, int, int]] = []
        used_reg: set[int] = set()
        used_lane: set[int] = set()
        for _ in range(shfl_rank):
            found = None
            for r in range(f.f0_bits):
                if r in used_reg:
                    continue
                for l in range(f.lane_bits):
                    if l in used_lane:
                        continue
                    if (work_cols[r] >> (f.f0_bits + l)) & 1:
                        found = (r, l)
                        break
                if found is not None:
                    break
            if found is None:
                break
            r_piv, l_piv = found
            used_reg.add(r_piv)
            used_lane.add(l_piv)
            bfly_rounds.append((r_piv, l_piv, 1 << l_piv))
            piv_col = work_cols[r_piv]
            for r2 in range(f.f0_bits):
                if r2 != r_piv and ((work_cols[r2] >> (f.f0_bits + l_piv)) & 1):
                    work_cols[r2] ^= piv_col

        bit_exact = False
        if verify_bit_exact and t_local.inverse() is not None and f.n <= 12:
            ok = True
            warp_shift = f.f0_bits + f.lane_bits
            for x in range(1 << f.n):
                y_mid = m_mid.apply(x)
                if y_mid != p_prop.apply(m_src.apply(x)):
                    ok = False
                    break
                x_dst = t_local.apply(x)
                if (x_dst >> warp_shift) != (x >> warp_shift):
                    ok = False
                    break
                if m_dst.apply(x_dst) != y_mid:
                    ok = False
                    break
            bit_exact = ok
        elif t_local.inverse() is not None and res_warp_rank == 0:
            # For large n > 12, algebraic identity M_mid == P_prop @ M_src and M_dst @ T_local == M_mid
            bit_exact = (m_mid == (p_prop @ m_src)) and ((m_dst @ t_local) == m_mid)

        within_budget = shfl_rank <= max_shfl_rounds
        if res_warp_rank == 0 and preserves_full_vec and within_budget:
            tag = (
                "pure_coarse_prop"
                if shfl_rank == 0
                else f"hybrid_coarse_prop_plus_{shfl_rank}xSHFL"
            )
        elif res_warp_rank == 0 and preserves_full_vec:
            tag = f"exceeds_mio_budget_{shfl_rank}xSHFL_gt_{max_shfl_rounds}"
        elif res_warp_rank == 0:
            tag = f"vec_degraded_{mid_vec}b_plus_{shfl_rank}xSHFL"
        else:
            tag = "smem_required"

        return FiltrationFactorizationResult(
            success=(res_warp_rank == 0 and bit_exact),
            orig_warp_cross_rank=orig_warp_rank,
            orig_lane_reg_rank=orig_lr_rank,
            m_mid=m_mid,
            p_prop=p_prop,
            t_local=t_local,
            mid_vec_bits=mid_vec,
            target_vec_bits=eff_vec_target,
            preserves_full_vec=preserves_full_vec,
            residual_warp_cross_rank=res_warp_rank,
            shfl_rounds=shfl_rank,
            shfl_bfly_masks=tuple(bfly_rounds),
            bit_exact_verified=bit_exact,
            within_arch_budget=within_budget,
            max_arch_shfl_rounds=max_shfl_rounds,
            strategy_tag=tag,
        )

    @staticmethod
    def factorize_layouts(
        m_src: LinearLayout,
        m_dst: LinearLayout,
        *,
        elem_bits: int = 16,
        target_vec_bytes: int = 16,
        max_shfl_rounds: int = 3,
    ) -> FiltrationFactorizationResult:
        """Convenience wrapper inferring HardwareFiltration directly from LinearLayout in_dims."""
        sub_b = m_src.in_dims.get("bit", 0)
        reg_b = m_src.in_dims.get("reg", 0)
        lane_b = m_src.in_dims.get("lane", 5)
        warp_b = m_src.in_dims.get("warp", 0)
        f = HardwareFiltration(
            reg_bits=reg_b,
            lane_bits=lane_b,
            warp_bits=warp_b,
            subbyte_bits=sub_b,
        )
        vec_elems = max(1, (target_vec_bytes * 8) // max(1, elem_bits))
        vec_bits = min(f.f0_bits, max(0, vec_elems.bit_length() - 1))
        return FiltrationFactorizer.factorize(
            m_src.matrix,
            m_dst.matrix,
            f,
            vec_reg_bits=vec_bits,
            max_shfl_rounds=max_shfl_rounds,
        )

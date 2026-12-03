"""Hierarchical Copy-Absorption Analyzer & SMEM marginal cost estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import tvm_ffi

from laypipe._ffi import load_core
from laypipe.algebra.f2_matrix import F2Matrix
from laypipe.algebra.hybrid_stride import HybridAddressMap


def _get_fn(name: str):
    load_core()
    fn = tvm_ffi.get_global_func(name)
    if fn is None:
        raise RuntimeError(f"Missing C++ tvm_ffi function: {name}")
    return fn


@dataclass(frozen=True, slots=True)
class CopyAbsorptionReport:
    """Exact algebraic hardware contract report for G2S / S2R / G2R edges."""

    path_kind: str  # "G2S" | "S2R" | "G2R"
    selected_inst: str
    max_vec_bytes: int
    can_cp_async: bool
    can_tma: bool
    tma_splits: int
    gmem_sectors_32b: int
    bank_conflict_way: int
    free_broadcast_dim: int
    breaks_subbyte: bool
    subbyte_unpack_ops: int
    common_swizzle: tuple[int, int, int]
    column_action: tuple[int, ...]
    best_reordered_vec_bytes: int
    downgrade_cost_cyc: float


@dataclass(frozen=True, slots=True)
class S2RPortSpec:
    phi: F2Matrix
    reg_cols: int
    lane_cols: int
    elem_bits: int = 16
    allow_ldsm_trans: bool = False


class HierarchicalCopyAnalyzer:
    """Top-down priority copy feasibility & cost probe backed by C++17."""

    @staticmethod
    def analyze_g2s(
        c_mat: F2Matrix,
        elem_bits: int,
        max_tma_splits: int = 8,
        supports_tma: bool = True,
    ) -> CopyAbsorptionReport:
        m = _get_fn("laypipe.analyze_g2s")(
            c_mat.num_rows, list(c_mat.cols), int(elem_bits), int(max_tma_splits)
        )
        selected_inst = str(m["selected_inst"])
        max_vec_bytes = int(m["max_vec_bytes"])
        can_cp_async = bool(m["can_cp_async"])
        can_tma = bool(m["can_tma"])
        tma_splits = int(m["tma_splits"])
        if not supports_tma:
            can_tma = False
            tma_splits = 0
            if selected_inst == "TMA":
                if can_cp_async and max_vec_bytes >= 16:
                    selected_inst = "cp.async.16B"
                elif can_cp_async and max_vec_bytes >= 4:
                    selected_inst = "cp.async.4B"
                else:
                    selected_inst = "LDG_Reg_STS"
        return CopyAbsorptionReport(
            path_kind="G2S",
            selected_inst=selected_inst,
            max_vec_bytes=max_vec_bytes,
            can_cp_async=can_cp_async,
            can_tma=can_tma,
            tma_splits=tma_splits,
            gmem_sectors_32b=1,
            bank_conflict_way=1,
            free_broadcast_dim=0,
            breaks_subbyte=bool(m["breaks_subbyte"]),
            subbyte_unpack_ops=int(m["subbyte_unpack_ops"]),
            common_swizzle=(int(m["swizzle_b"]), int(m["swizzle_m"]), int(m["swizzle_s"])),
            column_action=(),
            best_reordered_vec_bytes=max_vec_bytes,
            downgrade_cost_cyc=float(m["downgrade_cost_cyc"]),
        )

    @staticmethod
    def analyze_s2r(
        phi: F2Matrix,
        reg_cols: int,
        lane_cols: int,
        elem_bits: int = 16,
        allow_ldsm_trans: bool = False,
    ) -> CopyAbsorptionReport:
        m = _get_fn("laypipe.analyze_s2r")(
            phi.num_rows,
            list(phi.cols),
            int(reg_cols),
            int(lane_cols),
            int(elem_bits),
            bool(allow_ldsm_trans),
        )
        return CopyAbsorptionReport(
            path_kind="S2R",
            selected_inst=str(m["selected_inst"]),
            max_vec_bytes=int(m["max_vec_bytes"]),
            can_cp_async=False,
            can_tma=False,
            tma_splits=0,
            gmem_sectors_32b=0,
            bank_conflict_way=int(m["bank_conflict_way"]),
            free_broadcast_dim=int(m["free_broadcast_dim"]),
            breaks_subbyte=bool(m["breaks_subbyte"]),
            subbyte_unpack_ops=int(m["subbyte_unpack_ops"]),
            common_swizzle=(0, 0, 0),
            column_action=tuple(int(x) for x in m["column_action"]),
            best_reordered_vec_bytes=int(m["max_vec_bytes"]),
            downgrade_cost_cyc=float(m["downgrade_cost_cyc"]),
        )

    @staticmethod
    def synthesize_common_swizzle(
        ports: Sequence[S2RPortSpec],
        num_bits: int,
        elem_bits: int,
        tma_restricted: bool = True,
    ) -> tuple[tuple[int, int, int], int, int]:
        m = _get_fn("laypipe.synthesize_swizzle")(
            int(num_bits),
            int(elem_bits),
            bool(tma_restricted),
            [list(p.phi.cols) for p in ports],
            [int(p.reg_cols) for p in ports],
            [int(p.lane_cols) for p in ports],
            [int(p.elem_bits) for p in ports],
            [1 if p.allow_ldsm_trans else 0 for p in ports],
        )
        return (
            (int(m["swizzle_b"]), int(m["swizzle_m"]), int(m["swizzle_s"])),
            int(m["max_bank_conflict_way"]),
            int(m["min_max_vec_bytes"]),
        )

    @staticmethod
    def analyze_g2r_hybrid(
        m_dst: F2Matrix,
        hbm_map: HybridAddressMap,
        reg_cols: int,
        lane_cols: int,
    ) -> CopyAbsorptionReport:
        m = _get_fn("laypipe.analyze_g2r_hybrid")(
            m_dst.num_rows,
            list(m_dst.cols),
            list(hbm_map.bit_strides_units),
            int(reg_cols),
            int(lane_cols),
            int(hbm_map.elem_bits),
        )
        max_vec = int(m["max_vec_bytes"])
        return CopyAbsorptionReport(
            path_kind="G2R",
            selected_inst=str(m["selected_inst"]),
            max_vec_bytes=max_vec,
            can_cp_async=(max_vec >= 4),
            can_tma=False,
            tma_splits=0,
            gmem_sectors_32b=int(m["gmem_sectors_32b"]),
            bank_conflict_way=1,
            free_broadcast_dim=int(m["free_broadcast_dim"]),
            breaks_subbyte=bool(m["breaks_subbyte"]),
            subbyte_unpack_ops=16 if bool(m["breaks_subbyte"]) else 0,
            common_swizzle=(0, 0, 0),
            column_action=tuple(int(x) for x in m["column_action"]),
            best_reordered_vec_bytes=int(m["best_reordered_vec_bytes"]),
            downgrade_cost_cyc=float(m["downgrade_cost_cyc"]),
        )

    @staticmethod
    def smem_absorption_marginal_cost(
        report: CopyAbsorptionReport, depth_d: int, fix_toll_cyc: float = 48.0
    ) -> float:
        """Principle 4 two-term SMEM absorption marginal cost.

        d >= 2 amortizes the fixed SMEM+barrier toll to 0, while any S2R
        copy-instruction downgrade penalty remains >= 0 unless aligned (e.g. LDSM.T).
        """
        fix_term = fix_toll_cyc if depth_d <= 1 else 0.0
        return fix_term + report.downgrade_cost_cyc

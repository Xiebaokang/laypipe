"""Symmetric joint feature extraction phi(x) and validity classifier p_valid(x)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from laypipe.ir import JointPlan, TileFlowGraph
from laypipe.schedule import GpuHardwareSpec, VerificationReport
from laypipe.tuner.interval_mcm import (
    HardwareRegime,
    SIX_HARDWARE_REGIMES,
    compute_mio_and_short_sb_cost,
    compute_wave_quantization_factor,
    evaluate_plan_regimes,
)
from laypipe.tuner.ptxas_gate import PtxasResourceLedger

STOP_POINTS: tuple[str, ...] = (
    "stop0_cvt",
    "stop1a_s2r",
    "stop1b_g2r",
    "stop1c_g2s",
    "stop1c_filtration_shfl",
    "stop1c_prestore_shfl",
    "stop1d_carrier_duality",
    "stop2_prepack_hbm",
    "paired_onchip",
    "fanout_decouple",
)

TOPOLOGIES: tuple[str, ...] = (
    "single_wg",
    "overlap",
    "ws_1cons",
    "ws_2cons",
    "ws_3cons",
)

FEATURE_NAMES: tuple[str, ...] = (
    # 1. Stop-point fractions (7)
    *(f"stop_frac_{s}" for s in STOP_POINTS),
    # 2. Carrier & topology indicators (11)
    "num_prepack_inputs",
    "num_ss_tiles",
    "num_rs_tiles",
    "fanout_decoupled_cnt",
    "cvt_in_loop_cnt",
    "early_rs_release_cnt",
    "pipeline_stages",
    "mean_version_count",
    "max_version_count",
    "num_warps_norm",
    "max_cons_reg_quota_norm",
    # 3. Topology one-hot (5)
    *(f"topo_{t}" for t in TOPOLOGIES),
    # 4. CopyAbsorptionReport metrics (7)
    "min_v_max_log2",
    "max_tma_splits",
    "total_gmem_sectors_log1p",
    "max_bank_conflict_log2",
    "total_subbyte_unpack_ops",
    "total_downgrade_cyc_log1p",
    "async_ring_edge_frac",
    # 5. Hardware dual-cliff margins (7)
    "reg_margin_2cta",
    "smem_margin_2cta",
    "smem_margin_cap",
    "is_1cta",
    "cta_per_sm",
    "stack_bytes_log1p",
    "spill_or_risk_flag",
    # 6. Multi-regime Max-Plus & TMA sensitivity (5)
    "log_mcm_l2_hot",
    "log_mcm_hbm_stream",
    "log_mcm_hbm_congested",
    "tma_sensitivity",
    "valu_sensitivity",
    # 7. Post-WS schedule, tile-shape, MIO/SHFL, async_cp, & Wave Quantization descriptors (10)
    "post_ws_async_wg",
    "post_ws_pingpong",
    "tile_bm_log2",
    "tile_bn_log2",
    "tile_area_log2",
    "total_shfl_rounds",
    "mio_load_log1p",
    "async_cp_count_log1p",
    "wave_waste_log",
    "reg_near_cliff_flag",
)


@dataclass(frozen=True, slots=True)
class FeatureExtractionResult:
    """Extracted joint feature vector plus physical cliff & regime metadata."""

    vector: np.ndarray  # shape (D,), dtype float64
    regime_cycles: tuple[float, ...]
    actual_or_est_cta: int
    actual_or_est_reg: int
    actual_or_est_smem: int
    actual_stack_bytes: int
    actual_spill_bytes: int
    downgrade_cost_cyc: float
    repack_amortized_ratio: float
    spill_or_risk_flag: float = 0.0
    wave_waste: float = 1.0
    mio_load_cyc: float = 0.0
    total_shfl_rounds: int = 0
    async_cp_count: int = 0
    has_real_async_feedback: bool = False


def extract_joint_features(
    fg: TileFlowGraph,
    plan: JointPlan,
    report: VerificationReport,
    ledger: PtxasResourceLedger | None = None,
    regime_cycles: tuple[float, ...] | None = None,
    regimes: Sequence[HardwareRegime] | None = None,
    *,
    problem_shape: tuple[int, ...] | None = None,
    hw: GpuHardwareSpec | None = None,
) -> FeatureExtractionResult:
    """Extract the full symmetric joint feature vector phi(x) for Gray-Box BO."""
    active_regimes = tuple(regimes) if regimes is not None else SIX_HARDWARE_REGIMES
    if regime_cycles is None:
        if len(plan.predicted_regime_cycles) == len(active_regimes):
            regime_cycles = plan.predicted_regime_cycles
        else:
            regime_cycles, _ = evaluate_plan_regimes(
                fg, plan, report, active_regimes, problem_shape=problem_shape, hw=hw
            )

    carriers = list(plan.carriers.values())
    n_edges = max(1, len(carriers))

    # 1. Stop-point fractions
    stop_counts = {s: 0 for s in STOP_POINTS}
    for cs in carriers:
        if cs.stop_point in stop_counts:
            stop_counts[cs.stop_point] += 1
    stop_fracs = [stop_counts[s] / n_edges for s in STOP_POINTS]

    # 2. Carrier & topology indicators
    num_prepack = float(len(plan.repacks))
    num_ss = float(
        sum(
            1
            for eid, cs in plan.carriers.items()
            if eid in fg.edges and fg.edges[eid].relocatable and cs.storage_scope == "shared.dyn"
        )
    )
    num_rs = float(
        sum(
            1
            for eid, cs in plan.carriers.items()
            if eid in fg.edges and fg.edges[eid].relocatable and cs.storage_scope == "local.fragment"
        )
    )
    fanout_decoupled = float(sum(1 for cs in carriers if cs.carrier_kind == "DecoupledFanOut"))
    cvt_in_loop = float(
        sum(
            1
            for eid, cs in plan.carriers.items()
            if cs.stop_point == "stop0_cvt" and (eid in fg.edges and fg.edges[eid].in_loop)
        )
    )
    early_rs = float(sum(1 for cs in carriers if cs.sync_protocol == "early_rs_release"))
    mean_ver = sum(cs.version_count for cs in carriers) / n_edges if carriers else 1.0
    max_ver = float(max((cs.version_count for cs in carriers), default=1))
    num_warps_norm = plan.num_warps / 16.0
    max_cons_quota = max((ns.reg_quota for ns in plan.node_states.values()), default=255) / 255.0

    # 3. Topology one-hot (normalize ws_1p_* aliases cleanly)
    topo_norm = {
        "ws_1p_1c": "ws_1cons",
        "ws_1p_2c": "ws_2cons",
        "ws_1p_3c": "ws_3cons",
    }.get(plan.topology, plan.topology)
    topo_oh = [1.0 if topo_norm == t else 0.0 for t in TOPOLOGIES]

    # 4. CopyAbsorptionReport metrics
    min_v_max = 16
    max_tma_splits = 0
    total_sectors = 0
    max_bc = 1
    total_unpack = 0
    total_downgrade = 0.0
    async_ring_cnt = 0
    for cs in carriers:
        if cs.sync_protocol in ("merged_ring_mbarrier", "tma_mbarrier", "cp_async_ring") and cs.version_count >= 2:
            async_ring_cnt += 1
        rep = cs.absorption
        if rep is not None:
            if rep.max_vec_bytes > 0:
                min_v_max = min(min_v_max, rep.max_vec_bytes)
            max_tma_splits = max(max_tma_splits, rep.tma_splits)
            total_sectors += max(0, rep.gmem_sectors_32b)
            max_bc = max(max_bc, rep.bank_conflict_way)
            total_unpack += max(0, rep.subbyte_unpack_ops)
            total_downgrade += max(0.0, rep.downgrade_cost_cyc)

    # 5. Hardware dual-cliff margins (real ptxas ledger overrides analytical estimates!)
    if ledger is not None and ledger.compile_ok:
        actual_reg = ledger.regs_per_thread
        actual_smem = max(ledger.total_smem_bytes, report.total_smem_bytes)
        actual_cta = ledger.actual_cta_per_sm
        actual_stack = ledger.stack_frame_bytes
        actual_spill = ledger.spill_stores_bytes + ledger.spill_loads_bytes
        spill_flag = 1.0 if (actual_stack > 0 or actual_spill > 0) else 0.0
    else:
        actual_reg = report.est_regs_aligned
        actual_smem = report.total_smem_bytes
        actual_cta = report.est_cta_per_sm
        actual_stack = 0
        actual_spill = 0
        spill_flag = 1.0 if report.spill_risk else 0.0

    cliff_reg = max(1, report.reg_2cta_cliff)
    reg_margin_2cta = (cliff_reg - actual_reg) / float(cliff_reg)
    smem_cap = max(1.0, float(report.total_smem_bytes + report.smem_margin_cap))
    smem_2cta = max(1.0, float(report.total_smem_bytes + report.smem_margin_2cta))
    smem_margin_2cta = (smem_2cta - actual_smem) / smem_2cta
    smem_margin_cap = (smem_cap - actual_smem) / smem_cap
    is_1cta = 1.0 if actual_cta <= 1 else 0.0

    # 6. Multi-regime Max-Plus & TMA sensitivity
    c_l2 = max(1.0, regime_cycles[0])
    c_l2_valu = max(1.0, regime_cycles[1] if len(regime_cycles) > 1 else c_l2)
    c_stream = max(1.0, regime_cycles[2] if len(regime_cycles) > 2 else c_l2)
    c_cong = max(1.0, regime_cycles[4] if len(regime_cycles) > 4 else regime_cycles[-1])
    tma_sens = c_cong / c_l2
    valu_sens = c_l2_valu / c_l2

    # Amortized repack overhead ratio sum(T_pack / (R * T_cp))
    repack_ratio = 0.0
    for rp in plan.repacks:
        r_reuse = max(1, rp.reuse_count_r)
        # Approximate repack cost proportional to 1 / reuse_count_r
        repack_ratio += 0.25 / float(r_reuse)

    pws_async = 1.0 if plan.post_ws_schedule in ("async_wg", "pingpong_async") else 0.0
    pws_pp = 1.0 if plan.post_ws_schedule in ("pingpong", "pingpong_async") else 0.0
    t_bm = float(plan.tile_shape[0]) if len(plan.tile_shape) >= 1 and plan.tile_shape[0] > 0 else 0.0
    t_bn = float(plan.tile_shape[1]) if len(plan.tile_shape) >= 2 and plan.tile_shape[1] > 0 else 0.0
    tile_bm_log2 = math.log2(t_bm) / 8.0 if t_bm > 0 else 0.0
    tile_bn_log2 = math.log2(t_bn) / 8.0 if t_bn > 0 else 0.0
    tile_area_log2 = math.log2(t_bm * t_bn) / 16.0 if (t_bm > 0 and t_bn > 0) else 0.0

    total_shfl_rounds = sum(int(cs.shfl_rounds) for cs in carriers)
    t_mio, _ = compute_mio_and_short_sb_cost(fg, plan, report, active_regimes[0], hw=hw)
    num_sms = hw.num_sms if hw is not None else 114
    wave_waste, _ = compute_wave_quantization_factor(
        plan.tile_shape, problem_shape, actual_cta, num_sms=num_sms
    )
    has_real_async = bool(ledger is not None and ledger.compile_ok)
    async_cp_cnt = int(ledger.async_cp_count) if has_real_async else int(async_ring_cnt)
    reg_near_flag = 1.0 if report.reg_near_cliff else 0.0

    vec = np.array(
        [
            *stop_fracs,
            num_prepack,
            num_ss,
            num_rs,
            fanout_decoupled,
            cvt_in_loop,
            early_rs,
            float(plan.pipeline_stages),
            mean_ver,
            max_ver,
            num_warps_norm,
            max_cons_quota,
            *topo_oh,
            math.log2(max(1, min_v_max)),
            float(max_tma_splits),
            math.log1p(total_sectors),
            math.log2(max(1, max_bc)),
            float(total_unpack),
            math.log1p(total_downgrade),
            async_ring_cnt / n_edges,
            reg_margin_2cta,
            smem_margin_2cta,
            smem_margin_cap,
            is_1cta,
            float(actual_cta),
            math.log1p(actual_stack),
            spill_flag,
            math.log(c_l2),
            math.log(c_stream),
            math.log(c_cong),
            tma_sens,
            valu_sens,
            pws_async,
            pws_pp,
            tile_bm_log2,
            tile_bn_log2,
            tile_area_log2,
            float(total_shfl_rounds),
            math.log1p(max(0.0, t_mio)),
            math.log1p(max(0, async_cp_cnt)),
            math.log(max(1.0, wave_waste)),
            reg_near_flag,
        ],
        dtype=np.float64,
    )
    assert vec.shape[0] == len(FEATURE_NAMES)
    return FeatureExtractionResult(
        vector=vec,
        regime_cycles=tuple(regime_cycles),
        actual_or_est_cta=actual_cta,
        actual_or_est_reg=actual_reg,
        actual_or_est_smem=actual_smem,
        actual_stack_bytes=actual_stack,
        actual_spill_bytes=actual_spill,
        downgrade_cost_cyc=total_downgrade,
        repack_amortized_ratio=repack_ratio,
        spill_or_risk_flag=spill_flag,
        wave_waste=wave_waste,
        mio_load_cyc=t_mio,
        total_shfl_rounds=total_shfl_rounds,
        async_cp_count=async_cp_cnt,
        has_real_async_feedback=has_real_async,
    )


class ValidityClassifier:
    """Kernel-smoothed probability estimator p_valid(x) in (0, 1] for cEI gating.

    Updates immediately from failed compilations, ptxas rejections, OutOfResources,
    or numerical errors without requiring fragile gradient-based logistic convergence
    on tiny sample sizes (n = 4..40).
    """

    def __init__(
        self,
        lengthscale: float = 0.85,
        prior_valid: float = 1.5,
        prior_fail: float = 0.20,
    ) -> None:
        self.lengthscale = float(lengthscale)
        self.prior_valid = float(prior_valid)
        self.prior_fail = float(prior_fail)
        self._x_obs: np.ndarray | None = None
        self._y_obs: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def fit(self, X: Sequence[np.ndarray], is_valid: Sequence[bool]) -> None:
        if not X:
            self._x_obs = None
            self._y_obs = None
            return
        mat = np.asarray(X, dtype=np.float64)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self._mean = mean
        self._std = std
        self._x_obs = (mat - mean) / std
        self._y_obs = np.asarray([1.0 if v else 0.0 for v in is_valid], dtype=np.float64)

    def predict_proba(self, x: np.ndarray) -> float:
        if self._x_obs is None or self._y_obs is None or self._mean is None or self._std is None:
            return self.prior_valid / (self.prior_valid + self.prior_fail)
        z = (np.asarray(x, dtype=np.float64) - self._mean) / self._std
        diff = self._x_obs - z[None, :]
        dist2 = np.sum(diff * diff, axis=1) / max(1.0, float(z.shape[0]))
        weights = np.exp(-0.5 * dist2 / (self.lengthscale ** 2))
        # Exact match to an already-failed point gets strongly suppressed
        min_d2 = float(np.min(dist2))
        if min_d2 < 1e-10:
            nearest_idx = int(np.argmin(dist2))
            if self._y_obs[nearest_idx] < 0.5:
                return 0.01
        valid_mass = self.prior_valid + float(np.sum(weights * self._y_obs))
        fail_mass = self.prior_fail + float(np.sum(weights * (1.0 - self._y_obs)))
        return float(np.clip(valid_mass / (valid_mass + fail_mass), 0.01, 0.999))

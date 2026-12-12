"""Stage 3: Online-Calibrated Gray-Box Bayesian Optimization (MAP Prior + Matern-5/2 ARD GP + cEI)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from laypipe.ir import JointPlan, TileFlowGraph
from laypipe.schedule import VerificationReport, VerifiedPlan
from laypipe.tuner.features import (
    FeatureExtractionResult,
    ValidityClassifier,
    extract_joint_features,
)
from laypipe.tuner.interval_mcm import (
    IntervalMaxPlusPruner,
    SIX_HARDWARE_REGIMES,
    ScoredCandidate,
)
from laypipe.tuner.mutations import SymmetricMutationEngine
from laypipe.tuner.ptxas_gate import PtxasResourceLedger

_SQRT5 = math.sqrt(5.0)
_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(u: float) -> float:
    return _INV_SQRT2PI * math.exp(-0.5 * u * u)


def _norm_cdf(u: float) -> float:
    return 0.5 * (1.0 + math.erf(u / _SQRT2))


def expected_improvement_min(mean: float, std: float, y_best: float, xi: float = 0.005) -> float:
    """Closed-form Expected Improvement E[max(0, y_best - xi - Y)] for minimization."""
    if std <= 1e-10:
        return max(0.0, y_best - xi - mean)
    imp = y_best - xi - mean
    u = imp / std
    ei = imp * _norm_cdf(u) + std * _norm_pdf(u)
    return max(0.0, float(ei))


@dataclass(frozen=True, slots=True)
class EvalOutcome:
    """Result returned by the hardware / benchmark evaluator callback for one JointPlan."""

    ok: bool
    latency_us: float | None = None
    ledger: PtxasResourceLedger | None = None
    error_msg: str = ""


@dataclass(frozen=True, slots=True)
class TuningRecord:
    """Single step in the Gray-Box BO optimization trace."""

    step: int
    plan_fp: str
    plan_tag: str
    phase: str  # "init_stratified" | "graybox_bo"
    ok: bool
    latency_us: float | None
    predicted_mean_log: float | None
    predicted_std_log: float | None
    p_valid: float
    cei_score: float
    actual_or_est_cta: int
    error_msg: str = ""


@dataclass(frozen=True, slots=True)
class TuningResult:
    """Final output of GrayBoxJointTuner."""

    graph_name: str
    best_plan: JointPlan | None
    best_report: VerificationReport | None
    best_latency_us: float | None
    best_eval_step: int
    total_evals: int
    ok_evals: int
    fail_evals: int
    calibrated_regime_name: str
    calibrated_weights: tuple[float, ...]
    history: tuple[TuningRecord, ...]


@dataclass(frozen=True, slots=True)
class TileShapeTuningResult:
    """Result of joint (BM, BN) Tile-Shape x Layout x Pipeline x Post-WS Gray-Box BO."""

    best_tile_shape: tuple[int, ...] | None
    best_plan: JointPlan | None
    best_report: VerificationReport | None
    best_latency_us: float | None
    best_eval_step: int
    per_shape_legal_counts: dict[tuple[int, ...], int]
    per_shape_pruned_counts: dict[tuple[int, ...], int]
    tuning_result: TuningResult


# Candidate regime mixtures over the 6 anchor regimes: pure anchors + physically meaningful blends
_REGIME_MIXTURES: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("l2_hot_tc", (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ("l2_hot_valu", (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)),
    ("hbm_stream_tc", (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)),
    ("hbm_stream_valu", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)),
    ("hbm_congested_tc", (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
    ("hbm_congested_valu", (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
    ("blend_l2_stream_tc", (0.5, 0.0, 0.5, 0.0, 0.0, 0.0)),
    ("blend_stream_cong_tc", (0.0, 0.0, 0.5, 0.0, 0.5, 0.0)),
    ("blend_l2_stream_valu", (0.0, 0.5, 0.0, 0.5, 0.0, 0.0)),
    ("blend_stream_cong_valu", (0.0, 0.0, 0.0, 0.5, 0.0, 0.5)),
    ("blend_tc_valu_stream", (0.0, 0.0, 0.5, 0.5, 0.0, 0.0)),
    ("blend_uniform", (1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6)),
)


class CalibratedPhysicsPrior:
    """Online Ridge-MAP calibrated parametric physics prior m_theta(x).

    Models:
      m_theta(x) = b + w0 * log(T_cp(x; theta)) + beta1 * I[cta <= 1]
                   + beta2 * spill_term(x) + beta3 * log1p(downgrade_cyc)
                   + log1p(repack_amortized_ratio)
    """

    def __init__(self, ridge_lambda: float = 0.5) -> None:
        self.ridge_lambda = float(ridge_lambda)
        # Default physical prior weights: [b, w0, beta1_1cta, beta2_spill, beta3_downgrade]
        self.prior_w = np.array([0.0, 1.0, 0.30, 0.25, 0.08], dtype=np.float64)
        self.weights = self.prior_w.copy()
        self.regime_name = "hbm_stream_tc"
        self.regime_alpha = np.array(_REGIME_MIXTURES[2][1], dtype=np.float64)
        self._is_fitted = False

    @staticmethod
    def _design_row(feat: FeatureExtractionResult, alpha: np.ndarray) -> tuple[np.ndarray, float]:
        rc = np.asarray(feat.regime_cycles, dtype=np.float64)
        if rc.shape[0] != alpha.shape[0]:
            tcp = float(np.mean(rc))
        else:
            tcp = float(np.dot(rc, alpha))
        log_tcp = math.log(max(1.0, tcp))
        is_1cta = 1.0 if feat.actual_or_est_cta <= 1 else 0.0
        spill_term = (
            math.log1p(feat.actual_stack_bytes + feat.actual_spill_bytes) / 6.0
            if (feat.actual_stack_bytes + feat.actual_spill_bytes) > 0
            else float(feat.spill_or_risk_flag) * 0.5
        )
        downgrade_term = math.log1p(max(0.0, feat.downgrade_cost_cyc)) / 5.0
        repack_offset = math.log1p(max(0.0, feat.repack_amortized_ratio)) + math.log(
            max(1.0, float(feat.wave_waste))
        ) * 0.35
        return np.array([1.0, log_tcp, is_1cta, spill_term, downgrade_term], dtype=np.float64), repack_offset

    def fit(self, feats: Sequence[FeatureExtractionResult], y_log: Sequence[float]) -> None:
        n = len(feats)
        if n == 0:
            return
        y = np.asarray(y_log, dtype=np.float64)
        if n == 1:
            row, off = self._design_row(feats[0], self.regime_alpha)
            self.weights = self.prior_w.copy()
            self.weights[0] = float(y[0] - off - float(np.dot(row[1:], self.prior_w[1:])))
            self._is_fitted = True
            return

        best_loss = float("inf")
        best_name = self.regime_name
        best_alpha = self.regime_alpha
        best_w = self.weights

        # Stronger regularization on slope/cliff terms; light regularization on intercept b
        reg_diag = np.array([1e-3, self.ridge_lambda, self.ridge_lambda, self.ridge_lambda, self.ridge_lambda])
        reg_mat = np.diag(reg_diag)

        for rname, alpha_tup in _REGIME_MIXTURES:
            alpha = np.asarray(alpha_tup, dtype=np.float64)
            rows = []
            offs = []
            for f in feats:
                row, off = self._design_row(f, alpha)
                rows.append(row)
                offs.append(off)
            psi = np.asarray(rows, dtype=np.float64)
            y_adj = y - np.asarray(offs, dtype=np.float64)

            # Closed-form Ridge-MAP around physical prior_w
            lhs = psi.T @ psi + reg_mat
            rhs = psi.T @ (y_adj - psi @ self.prior_w)
            delta_w = np.linalg.solve(lhs, rhs)
            w_hat = self.prior_w + delta_w

            # Enforce physical sign constraints so small noisy batches never invert cliffs
            w_hat[1] = float(np.clip(w_hat[1], 0.15, 2.5))
            w_hat[2] = float(np.clip(w_hat[2], 0.0, 1.5))
            w_hat[3] = float(np.clip(w_hat[3], 0.0, 2.0))
            w_hat[4] = float(np.clip(w_hat[4], 0.0, 1.0))

            # Re-center intercept exactly after clipping
            w_hat[0] = float(np.mean(y_adj - psi[:, 1:] @ w_hat[1:]))

            pred = psi @ w_hat
            resid = y_adj - pred
            map_loss = float(np.dot(resid, resid) + np.dot((w_hat - self.prior_w) ** 2, reg_diag))
            if map_loss < best_loss:
                best_loss = map_loss
                best_name = rname
                best_alpha = alpha
                best_w = w_hat

        self.regime_name = best_name
        self.regime_alpha = best_alpha
        self.weights = best_w
        self._is_fitted = True

    def predict(self, feat: FeatureExtractionResult) -> float:
        row, off = self._design_row(feat, self.regime_alpha)
        return float(np.dot(row, self.weights) + off)


class Matern52ArdGP:
    """Pure-NumPy Matern-5/2 ARD Gaussian Process modeling nonlinear residuals r(x)."""

    def __init__(self, jitter: float = 1e-6) -> None:
        self.jitter = float(jitter)
        self._active_cols: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._x_train: np.ndarray | None = None
        self._L: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._lengthscales: np.ndarray | None = None
        self._signal_var: float = 0.05
        self._noise_var: float = 1e-3

    @staticmethod
    def _matern52_kernel(
        X1: np.ndarray,
        X2: np.ndarray,
        lengthscales: np.ndarray,
        signal_var: float,
    ) -> np.ndarray:
        s1 = X1 / lengthscales[None, :]
        s2 = X2 / lengthscales[None, :]
        # Squared Euclidean distances using ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        sq1 = np.sum(s1 * s1, axis=1, keepdims=True)
        sq2 = np.sum(s2 * s2, axis=1, keepdims=True).T
        d2 = np.maximum(0.0, sq1 + sq2 - 2.0 * (s1 @ s2.T))
        r = np.sqrt(d2 + 1e-18)
        sr = _SQRT5 * r
        return signal_var * (1.0 + sr + (5.0 / 3.0) * d2) * np.exp(-sr)

    def fit(self, X_obs: Sequence[np.ndarray], residuals: Sequence[float]) -> None:
        n = len(X_obs)
        if n == 0:
            self._x_train = None
            return
        X_raw = np.asarray(X_obs, dtype=np.float64)
        r = np.asarray(residuals, dtype=np.float64)

        # Keep only active (non-constant) dimensions so ARD stays well-conditioned
        col_std = X_raw.std(axis=0)
        active = np.where(col_std > 1e-6)[0]
        if active.size == 0:
            active = np.array([0], dtype=np.int64)
            mean = X_raw[:, active].mean(axis=0)
            std = np.ones_like(mean)
        else:
            mean = X_raw[:, active].mean(axis=0)
            std = col_std[active]

        Z = (X_raw[:, active] - mean) / std
        d = Z.shape[1]

        # ARD per-dimension relevance weighting from regularized residual correlation
        r_centered = r - r.mean()
        r_norm = float(np.linalg.norm(r_centered))
        if r_norm > 1e-8 and n >= 3:
            z_norms = np.linalg.norm(Z, axis=0)
            corrs = np.abs((Z.T @ r_centered) / np.maximum(1e-8, z_norms * r_norm))
            # Higher correlation => shorter lengthscale (stronger ARD sensitivity)
            ard_base = 1.0 / (0.25 + 1.5 * corrs)
            ard_base = ard_base / float(np.mean(ard_base))
        else:
            ard_base = np.ones(d, dtype=np.float64)

        emp_var = max(0.01, float(np.var(r)))
        best_lml = -float("inf")
        best_params = (ard_base * math.sqrt(d), emp_var, 1e-3, None, None)

        # Select global lengthscale multiplier, signal variance, and noise via exact LML
        scale_grid = (0.35, 0.7, 1.2, 2.2, 4.0)
        var_grid = (emp_var * 0.5, emp_var * 1.2, max(0.04, emp_var * 2.5))
        noise_grid = (1e-4, 1e-3, 1e-2)

        for sc in scale_grid:
            ls = np.maximum(0.15, ard_base * (sc * math.sqrt(max(1, d))))
            K_unit = self._matern52_kernel(Z, Z, ls, 1.0)
            for sv in var_grid:
                for nv in noise_grid:
                    K = sv * K_unit
                    K[np.diag_indices(n)] += nv + self.jitter
                    try:
                        L = np.linalg.cholesky(K)
                    except np.linalg.LinAlgError:
                        continue
                    v = np.linalg.solve(L, r)
                    lml = (
                        -0.5 * float(np.dot(v, v))
                        - float(np.sum(np.log(np.diag(L))))
                        - 0.5 * n * math.log(2.0 * math.pi)
                    )
                    if lml > best_lml:
                        alpha = np.linalg.solve(L.T, v)
                        best_lml = lml
                        best_params = (ls, sv, nv, L, alpha)

        ls, sv, nv, L, alpha = best_params
        if L is None:
            K = sv * self._matern52_kernel(Z, Z, ls, 1.0)
            K[np.diag_indices(n)] += nv + 1e-4
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, r))

        self._active_cols = active
        self._mean = mean
        self._std = std
        self._x_train = Z
        self._lengthscales = ls
        self._signal_var = float(sv)
        self._noise_var = float(nv)
        self._L = L
        self._alpha = alpha

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        if (
            self._x_train is None
            or self._active_cols is None
            or self._mean is None
            or self._std is None
            or self._L is None
            or self._alpha is None
            or self._lengthscales is None
        ):
            return 0.0, math.sqrt(self._signal_var)

        z = ((np.asarray(x, dtype=np.float64)[self._active_cols] - self._mean) / self._std)[None, :]
        k_star = self._matern52_kernel(self._x_train, z, self._lengthscales, self._signal_var)[:, 0]
        mu = float(np.dot(k_star, self._alpha))
        v = np.linalg.solve(self._L, k_star)
        var = max(1e-10, self._signal_var - float(np.dot(v, v)))
        return mu, math.sqrt(var)


def select_stratified_coverage_seeds(
    scored_candidates: Sequence[ScoredCandidate],
    limit: int,
) -> list[int]:
    """Select diverse initial candidates spanning stop-points x pipeline stages x TMA sensitivity."""
    if not scored_candidates or limit <= 0:
        return []
    limit = min(limit, len(scored_candidates))

    # Group by (stop_point_signature, pipeline_stages, topology)
    buckets: dict[tuple, list[int]] = {}
    for idx, sc in enumerate(scored_candidates):
        stop_sig = tuple(
            (eid, sc.plan.carriers[eid].stop_point, sc.plan.carriers[eid].storage_scope)
            for eid in sorted(sc.plan.carriers)
        )
        bkey = (stop_sig, sc.plan.pipeline_stages, sc.plan.topology)
        buckets.setdefault(bkey, []).append(idx)

    # Sort each bucket internally by geometric-mean regime cycle cost
    bucket_reps: list[tuple[float, int]] = []
    for indices in buckets.values():
        best_idx = min(indices, key=lambda i: float(np.mean(scored_candidates[i].regime_cycles)))
        bucket_reps.append((float(np.mean(scored_candidates[best_idx].regime_cycles)), best_idx))

    # Pick representatives spanning lowest cycle cost AND highest/lowest TMA sensitivity
    selected: list[int] = []
    seen: set[int] = set()

    def _add(i: int) -> None:
        if i not in seen and len(selected) < limit:
            seen.add(i)
            selected.append(i)

    # 1. Include top winner of each distinct pipeline_stages first (guarantees stage-slope
    #    observability for online MAP calibration and prevents single-stage failure clustering!)
    by_stage: dict[int, list[int]] = {}
    for idx, sc in enumerate(scored_candidates):
        by_stage.setdefault(sc.plan.pipeline_stages, []).append(idx)
    stage_reps = [
        (
            float(np.mean(scored_candidates[min(idxs, key=lambda i: float(np.mean(scored_candidates[i].regime_cycles)))].regime_cycles)),
            min(idxs, key=lambda i: float(np.mean(scored_candidates[i].regime_cycles))),
        )
        for _, idxs in sorted(by_stage.items())
    ]
    for _, idx in sorted(stage_reps, key=lambda pair: pair[0]):
        _add(idx)

    # 2. Include top winner of each of the 6 regimes (guarantees L2-Hot & HBM-Congested coverage!)
    num_regimes = len(scored_candidates[0].regime_cycles)
    for r in range(num_regimes):
        best_r = min(range(len(scored_candidates)), key=lambda i: scored_candidates[i].regime_cycles[r])
        _add(best_r)

    # 3. Fill remaining slots from diverse structural buckets sorted by mean cycle cost
    for _, idx in sorted(bucket_reps, key=lambda pair: pair[0]):
        _add(idx)

    # 4. If still under limit, add remaining candidates by mean cycle cost
    for idx in sorted(
        range(len(scored_candidates)),
        key=lambda i: float(np.mean(scored_candidates[i].regime_cycles)),
    ):
        _add(idx)

    return selected


def select_ternary_stratified_seeds(
    pool_entries: Sequence[tuple[str, tuple[int, ...], JointPlan, FeatureExtractionResult]],
    limit: int,
    *,
    top_k_tiles: int = 3,
) -> list[str]:
    """Stage 3b Top-3 Tile x Cross-Carrier x Shallow/Deep Diagonal Stratified Initialization.

    Guarantees crossing strict Nash traps (e.g. FP8 MLA (Native,s1) -> (Decoupled,s3)
    and W4A16 64x64 noWS vs 128x128 WS) within the initial B=4..6 evaluations!
    """
    if not pool_entries or limit <= 0:
        return []

    def _mean_cyc(feat: FeatureExtractionResult) -> float:
        return float(np.mean(feat.regime_cycles)) if feat.regime_cycles else 1e9

    def _carrier_mode(plan: JointPlan) -> str:
        stops = {cs.stop_point for cs in plan.carriers.values()}
        kinds = {cs.carrier_kind for cs in plan.carriers.values()}
        scopes = {cs.storage_scope for cs in plan.carriers.values()}
        if "DecoupledFanOut" in kinds or "fanout_decouple" in stops:
            return "decoupled"
        if "FiltrationSHFL" in kinds or "stop1c_filtration_shfl" in stops:
            return "filtration_shfl"
        if "stop2_prepack_hbm" in stops:
            return "prepack_hbm"
        if "stop1a_s2r" in stops and "shared.dyn" in scopes:
            return "smem_ss"
        if "paired_onchip" in stops:
            return "reg_rs"
        if "stop0_cvt" in stops:
            return "native"
        return "shared" if "shared.dyn" in scopes else "reg"

    # Rank distinct tile shapes by their best analytical cycle score and pick Top-K tiles
    by_tile: dict[tuple[int, ...], list[tuple[str, JointPlan, FeatureExtractionResult]]] = {}
    for fp, ts, pl, ft in pool_entries:
        by_tile.setdefault(ts, []).append((fp, pl, ft))

    ranked_tiles = sorted(
        by_tile.keys(),
        key=lambda ts: min(_mean_cyc(ft) for _, _, ft in by_tile[ts]),
    )
    focus_tiles = ranked_tiles[: max(1, min(top_k_tiles, len(ranked_tiles)))]

    selected: list[str] = []
    seen: set[str] = set()

    def _add(fp: str) -> None:
        if fp not in seen and len(selected) < limit:
            seen.add(fp)
            selected.append(fp)

    # 1. Round-robin across Top-K tiles FIRST so EVERY focus tile is guaranteed coverage,
    #    while cycling across (deepest stage >=3, mid stage, shallow stage d=1) so GP-BO
    #    always observes strong variance along both Tile AND Pipeline depth!
    tile_mode_lists: dict[tuple[int, ...], list[list[tuple[str, JointPlan, FeatureExtractionResult]]]] = {}
    for ts in focus_tiles:
        by_mode: dict[str, list[tuple[str, JointPlan, FeatureExtractionResult]]] = {}
        for item in by_tile[ts]:
            by_mode.setdefault(_carrier_mode(item[1]), []).append(item)
        tile_mode_lists[ts] = sorted(
            by_mode.values(),
            key=lambda lst: min(_mean_cyc(x[2]) for x in lst),
        )

    def _pick_by_stage_pref(
        items: list[tuple[str, JointPlan, FeatureExtractionResult]], pref: str
    ) -> str:
        if pref == "deepest":
            max_d = max(x[1].pipeline_stages for x in items)
            sub = [x for x in items if x[1].pipeline_stages >= max(3, max_d - 1)]
        elif pref == "shallow":
            sub = [x for x in items if x[1].pipeline_stages <= 1]
        else:
            sub = [x for x in items if x[1].pipeline_stages >= 2]
        pool_sub = sub if sub else items
        return min(pool_sub, key=lambda x: _mean_cyc(x[2]))[0]

    # Round 1: Best carrier per focus tile, preferring deepest legal pipeline (jumps Nash traps!)
    for idx_t, ts in enumerate(focus_tiles):
        if tile_mode_lists[ts]:
            pref = "deepest" if idx_t % 2 == 0 else "mid"
            _add(_pick_by_stage_pref(tile_mode_lists[ts][0], pref))

    # Round 2: Second distinct carrier mode per focus tile (cross-carrier diagonal!)
    for idx_t, ts in enumerate(focus_tiles):
        modes = tile_mode_lists[ts]
        if len(modes) >= 2:
            pref = "shallow" if idx_t == 0 else "deepest"
            _add(_pick_by_stage_pref(modes[1], pref))

    # Round 3: Guarantee both shallow (d=1) and deepest (d>=3) global representatives exist
    shallow = [x for x in pool_entries if x[2].pipeline_stages <= 1]
    if shallow:
        _add(min(shallow, key=lambda x: _mean_cyc(x[3]))[0])
    deepest_d = max(x[2].pipeline_stages for x in pool_entries)
    deepest = [x for x in pool_entries if x[2].pipeline_stages == deepest_d]
    if deepest:
        _add(min(deepest, key=lambda x: _mean_cyc(x[3]))[0])

    # Round 4: Remaining distinct carrier modes across focus tiles & remaining tile shapes
    for ts in focus_tiles:
        for mode_items in tile_mode_lists[ts][2:]:
            _add(_pick_by_stage_pref(mode_items, "deepest"))
    for ts in ranked_tiles[len(focus_tiles) :]:
        _add(min(by_tile[ts], key=lambda x: _mean_cyc(x[2]))[0])

    # Round 5: Fill any leftover init slots by global best analytical score
    for fp, _ts, _pl, _ft in sorted(pool_entries, key=lambda x: _mean_cyc(x[3])):
        _add(fp)
    return selected


class GrayBoxJointTuner:
    """End-to-end Online-Calibrated Gray-Box BO joint tuner with 10 symmetric moves."""

    def __init__(
        self,
        *,
        pruner: IntervalMaxPlusPruner | None = None,
        mutation_engine: SymmetricMutationEngine | None = None,
        ridge_lambda: float = 0.5,
        cei_xi: float = 0.005,
    ) -> None:
        self.pruner = pruner or IntervalMaxPlusPruner()
        self.mutation_engine = mutation_engine
        self.ridge_lambda = float(ridge_lambda)
        self.cei_xi = float(cei_xi)

    def tune(
        self,
        fg: TileFlowGraph,
        initial_pool: Sequence[VerifiedPlan],
        eval_fn: Callable[[JointPlan, VerificationReport], EvalOutcome],
        *,
        budget: int = 32,
        init_batch_size: int | None = None,
        allow_dynamic_mutations: bool = False,
        prune_initial_pool: bool = True,
        keep_bucket_seeds: bool = True,
        ptxas_prefilter_fn: Callable[[JointPlan, VerificationReport], PtxasResourceLedger | None] | None = None,
        convergence_patience: int | None = None,
        min_rel_gain: float = 0.005,
    ) -> TuningResult:
        """Run full Stage 1 (pruning) + Stage 3 (online MAP + Matern-5/2 ARD GP + cEI) loop."""
        if not initial_pool or budget <= 0:
            return TuningResult(
                graph_name=fg.name,
                best_plan=None,
                best_report=None,
                best_latency_us=None,
                best_eval_step=-1,
                total_evals=0,
                ok_evals=0,
                fail_evals=0,
                calibrated_regime_name="uncalibrated",
                calibrated_weights=(),
                history=(),
            )

        # 1. Stage 1: Score & optionally prune initial pool across the 6 hardware regimes
        if prune_initial_pool:
            pruned = self.pruner.prune(fg, initial_pool, keep_bucket_seeds=keep_bucket_seeds)
            scored_list = list(pruned.kept_candidates)
        else:
            pruned = IntervalMaxPlusPruner(regimes=self.pruner.regimes, eps=1.0).prune(
                fg, initial_pool, keep_bucket_seeds=True
            )
            scored_list = list(pruned.kept_candidates)

        pool_by_fp: dict[str, tuple[JointPlan, VerificationReport, FeatureExtractionResult]] = {}
        for sc in scored_list:
            fp = sc.plan.fingerprint()
            feat = extract_joint_features(
                fg, sc.plan, sc.report, ledger=None, regime_cycles=sc.regime_cycles
            )
            pool_by_fp[fp] = (sc.plan, sc.report, feat)

        # 2. Initialize online models
        prior = CalibratedPhysicsPrior(ridge_lambda=self.ridge_lambda)
        gp = Matern52ArdGP()
        vclf = ValidityClassifier()

        measured_fps: set[str] = set()
        ok_feats: list[FeatureExtractionResult] = []
        ok_y_log: list[float] = []
        all_vecs: list[np.ndarray] = []
        all_valid: list[bool] = []
        history: list[TuningRecord] = []

        best_plan: JointPlan | None = None
        best_report: VerificationReport | None = None
        best_latency: float | None = None
        best_step = -1

        def _record_eval(
            step: int,
            fp: str,
            plan: JointPlan,
            report: VerificationReport,
            phase: str,
            pred_mu: float | None,
            pred_sd: float | None,
            p_val: float,
            cei: float,
        ) -> None:
            nonlocal best_plan, best_report, best_latency, best_step
            measured_fps.add(fp)
            outcome = eval_fn(plan, report)
            # Refresh feature vector with real ptxas ledger when returned!
            base_feat = pool_by_fp[fp][2]
            feat_real = extract_joint_features(
                fg,
                plan,
                report,
                ledger=outcome.ledger,
                regime_cycles=base_feat.regime_cycles,
            )
            pool_by_fp[fp] = (plan, report, feat_real)
            all_vecs.append(feat_real.vector)
            is_ok = bool(outcome.ok and outcome.latency_us is not None and outcome.latency_us > 0.0)
            all_valid.append(is_ok)

            if is_ok and outcome.latency_us is not None:
                ok_feats.append(feat_real)
                ok_y_log.append(math.log(outcome.latency_us))
                if best_latency is None or outcome.latency_us < best_latency:
                    best_latency = outcome.latency_us
                    best_plan = plan
                    best_report = report
                    best_step = step

            history.append(
                TuningRecord(
                    step=step,
                    plan_fp=fp,
                    plan_tag=plan.plan_tag,
                    phase=phase,
                    ok=is_ok,
                    latency_us=outcome.latency_us if is_ok else None,
                    predicted_mean_log=pred_mu,
                    predicted_std_log=pred_sd,
                    p_valid=p_val,
                    cei_score=cei,
                    actual_or_est_cta=feat_real.actual_or_est_cta,
                    error_msg=outcome.error_msg,
                )
            )

        # 3. Stratified initial coverage batch
        n_init = (
            min(init_batch_size, budget, len(scored_list))
            if init_batch_size is not None
            else min(max(4, budget // 4), 10, len(scored_list))
        )
        init_indices = select_stratified_coverage_seeds(scored_list, limit=n_init)
        step = 0
        for idx in init_indices:
            if step >= budget:
                break
            sc = scored_list[idx]
            fp = sc.plan.fingerprint()
            if fp in measured_fps:
                continue
            _record_eval(step, fp, sc.plan, sc.report, "init_stratified", None, None, 1.0, 0.0)
            step += 1

        # 4. Iterative online MAP calibration + Matern-5/2 ARD GP + 10-move expansion + cEI
        no_improve_rounds = 0
        prefilter_rejected_fps: set[str] = set()
        while step < budget:
            # Fit online physics prior & GP residuals
            if ok_feats:
                prior.fit(ok_feats, ok_y_log)
                residuals = [y - prior.predict(f) for f, y in zip(ok_feats, ok_y_log)]
                gp.fit([f.vector for f in ok_feats], residuals)
            vclf.fit(all_vecs, all_valid)

            # Optionally expand pool dynamically via 10 symmetric moves around top plans
            if allow_dynamic_mutations and self.mutation_engine is not None:
                anchors: list[JointPlan] = []
                if best_plan is not None:
                    anchors.append(best_plan)
                elif scored_list:
                    # Graceful recovery if all initial seeds failed
                    anchors.append(scored_list[0].plan)
                for anchor in anchors:
                    proposals = self.mutation_engine.propose_neighbors(
                        fg,
                        anchor,
                        existing_fps=set(pool_by_fp.keys()),
                    )
                    for prop in proposals:
                        vp = prop.verified
                        pfp = vp.plan.fingerprint()
                        if pfp in pool_by_fp:
                            continue
                        feat_new = extract_joint_features(
                            fg, vp.plan, vp.report, regimes=self.pruner.regimes
                        )
                        pool_by_fp[pfp] = (vp.plan, vp.report, feat_new)

            unmeasured = [
                (fp, tup)
                for fp, tup in pool_by_fp.items()
                if fp not in measured_fps and fp not in prefilter_rejected_fps
            ]
            if not unmeasured:
                break

            y_best = min(ok_y_log) if ok_y_log else 0.0
            ranked: list[tuple[float, float, str, JointPlan, VerificationReport, float, float, float]] = []

            for fp, (plan, report, feat) in unmeasured:
                p_val = vclf.predict_proba(feat.vector)
                if ok_feats:
                    m_prior = prior.predict(feat)
                    mu_r, sd_r = gp.predict(feat.vector)
                    mu_gray = m_prior + mu_r
                    cei = p_val * expected_improvement_min(mu_gray, sd_r, y_best, xi=self.cei_xi)
                    tie_key = -mu_gray  # Tie-break by lowest predicted latency
                else:
                    mu_gray = prior.predict(feat)
                    sd_r = 1.0
                    cei = p_val
                    tie_key = -mu_gray
                ranked.append((cei, tie_key, fp, plan, report, mu_gray, sd_r, p_val))

            ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)

            # Optional Stage 2 ptxas pre-filter: intercept spills/crashes at zero GPU budget!
            selected_tuple = None
            for cand_tuple in ranked:
                cei_val, _, fp_c, plan_c, rep_c, mu_c, sd_c, pval_c = cand_tuple
                if ptxas_prefilter_fn is not None:
                    lg = ptxas_prefilter_fn(plan_c, rep_c)
                    if lg is not None:
                        base_f = pool_by_fp[fp_c][2]
                        upd_f = extract_joint_features(
                            fg, plan_c, rep_c, ledger=lg, regime_cycles=base_f.regime_cycles
                        )
                        pool_by_fp[fp_c] = (plan_c, rep_c, upd_f)
                        if not lg.compile_ok or not lg.passed_gate:
                            prefilter_rejected_fps.add(fp_c)
                            all_vecs.append(upd_f.vector)
                            all_valid.append(False)
                            history.append(
                                TuningRecord(
                                    step=step,
                                    plan_fp=fp_c,
                                    plan_tag=plan_c.plan_tag,
                                    phase="ptxas_prefilter_reject",
                                    ok=False,
                                    latency_us=None,
                                    predicted_mean_log=mu_c,
                                    predicted_std_log=sd_c,
                                    p_valid=pval_c,
                                    cei_score=cei_val,
                                    actual_or_est_cta=upd_f.actual_or_est_cta,
                                    error_msg=lg.reject_reason,
                                )
                            )
                            continue
                selected_tuple = cand_tuple
                break

            if selected_tuple is None:
                break

            prev_best = best_latency
            cei_val, _, fp_next, plan_next, rep_next, mu_next, sd_next, pval_next = selected_tuple
            _record_eval(
                step,
                fp_next,
                plan_next,
                rep_next,
                "graybox_bo",
                mu_next,
                sd_next,
                pval_next,
                cei_val,
            )
            step += 1

            if convergence_patience is not None and best_latency is not None:
                if prev_best is None or (prev_best - best_latency) / max(1e-9, prev_best) >= min_rel_gain:
                    no_improve_rounds = 0
                else:
                    no_improve_rounds += 1
                    if no_improve_rounds >= convergence_patience:
                        break

        # Final calibration refresh after last observation
        if ok_feats:
            prior.fit(ok_feats, ok_y_log)

        return TuningResult(
            graph_name=fg.name,
            best_plan=best_plan,
            best_report=best_report,
            best_latency_us=best_latency,
            best_eval_step=best_step,
            total_evals=len(history),
            ok_evals=len(ok_feats),
            fail_evals=len(history) - len(ok_feats),
            calibrated_regime_name=prior.regime_name,
            calibrated_weights=tuple(float(w) for w in prior.weights),
            history=tuple(history),
        )

    def co_search_tile_shapes(
        self,
        prim_func_builder: Callable[[tuple[int, ...]], object],
        tile_shapes: Sequence[tuple[int, ...]],
        base_config: object,
        eval_fn: Callable[[object, object, JointPlan, VerificationReport], EvalOutcome],
        *,
        budget: int = 12,
        init_per_shape: int = 1,
        convergence_patience: int | None = None,
        min_rel_gain: float = 0.005,
        hw: object | None = None,
        problem_shape: tuple[int, ...] | None = None,
        warp_choices: Sequence[int] | None = None,
        ptxas_prefilter_fn: Callable[[object, object, JointPlan, VerificationReport], PtxasResourceLedger | None] | None = None,
        prune_async_zero_basin: bool = True,
        top_k_init_tiles: int = 3,
    ) -> TileShapeTuningResult:
        """Stage 3 Ternary Co-Search: U(Tile, Warps) x L(Layout Stops) x P(Stages, WS, Post-WS).

        For each candidate `(tile_shape, num_warps)`:
          1. Builds the IR via `prim_func_builder`, lifts its Stage-0/1 TileFlowGraph + ELL;
          2. Runs Stage-2 Unified 3-Law BPP (3-Direction Propagation + Filtration + FanOut + Duality) +
             `SymmetricScheduleConstructor` + `UnifiedVerifier` (`±16r` soft margin) +
             `IntervalMaxPlusPruner` (Wave Quantization + unified MIO + short_scoreboard);
          3. Merges all surviving candidates into ONE unified Gray-Box BO loop with
             Top-3 Tile cross-carrier diagonal stratified init and real-time `ptxas(regs, smem, async_cp)`
             feedback & `async_cp == 0` basin pruning!
        """
        from dataclasses import replace

        from laypipe.ir import extract_tile_flow_from_prim_func
        from laypipe.schedule import SymmetricScheduleConstructor, get_hardware_spec

        resolved_hw = hw if hw is not None else get_hardware_spec("auto")
        constructor = SymmetricScheduleConstructor(hw=resolved_hw)
        pruner = IntervalMaxPlusPruner(
            arch=resolved_hw.arch, problem_shape=problem_shape, hw=resolved_hw
        )

        # Per-shape lifted artifacts + merged candidate pool keyed by plan fingerprint
        shape_artifacts: dict[tuple[int, ...], tuple[object, object]] = {}
        pool_by_fp: dict[
            str, tuple[tuple[int, ...], TileFlowGraph, JointPlan, VerificationReport, FeatureExtractionResult]
        ] = {}
        per_shape_legal: dict[tuple[int, ...], int] = {}
        per_shape_pruned: dict[tuple[int, ...], int] = {}

        eff_warps = tuple(int(w) for w in warp_choices) if warp_choices else (int(getattr(base_config, "num_warps", 8)),)

        for ts in tile_shapes:
            ts_tuple = tuple(int(x) for x in ts)
            func = prim_func_builder(ts_tuple)
            ext = extract_tile_flow_from_prim_func(func, hw=resolved_hw)
            fg = ext.graph
            shape_artifacts[ts_tuple] = (func, ext)

            all_legal_for_ts: list[VerifiedPlan] = []
            for nw in eff_warps:
                cfg_ts = replace(base_config, tile_shape=ts_tuple, num_warps=nw)
                pool = constructor.construct(fg, config=cfg_ts)
                all_legal_for_ts.extend(pool.legal_plans)

            per_shape_legal[ts_tuple] = len(all_legal_for_ts)
            if not all_legal_for_ts:
                per_shape_pruned[ts_tuple] = 0
                continue

            pruned = pruner.prune(fg, all_legal_for_ts)
            survivors = list(pruned.kept_candidates)
            per_shape_pruned[ts_tuple] = len(survivors)

            for sc in survivors:
                fp = sc.plan.fingerprint(resolved_hw.arch)
                if fp in pool_by_fp:
                    continue
                feat = extract_joint_features(
                    fg,
                    sc.plan,
                    sc.report,
                    regime_cycles=sc.regime_cycles,
                    regimes=pruner.regimes,
                    problem_shape=problem_shape,
                    hw=resolved_hw,
                )
                pool_by_fp[fp] = (ts_tuple, fg, sc.plan, sc.report, feat)

        init_limit = min(
            budget,
            max(len(tile_shapes) * max(1, init_per_shape), min(6, len(pool_by_fp))),
        )
        init_fps = select_ternary_stratified_seeds(
            [(fp, tup[0], tup[2], tup[4]) for fp, tup in pool_by_fp.items()],
            limit=init_limit,
            top_k_tiles=top_k_init_tiles,
        )

        if not pool_by_fp:
            empty_res = TuningResult(
                graph_name="tile_shape_co_search",
                best_plan=None,
                best_report=None,
                best_latency_us=None,
                best_eval_step=-1,
                total_evals=0,
                ok_evals=0,
                fail_evals=0,
                calibrated_regime_name="none",
                calibrated_weights=(),
                history=(),
            )
            return TileShapeTuningResult(
                best_tile_shape=None,
                best_plan=None,
                best_report=None,
                best_latency_us=None,
                best_eval_step=-1,
                per_shape_legal_counts=per_shape_legal,
                per_shape_pruned_counts=per_shape_pruned,
                tuning_result=empty_res,
            )

        prior = CalibratedPhysicsPrior(ridge_lambda=self.ridge_lambda)
        gp = Matern52ArdGP()
        vclf = ValidityClassifier()

        measured_fps: set[str] = set()
        pruned_basin_fps: set[str] = set()
        async_zero_signatures: set[tuple[tuple[int, ...], tuple[tuple[int, str, str], ...]]] = set()
        ok_feats: list[FeatureExtractionResult] = []
        ok_y_log: list[float] = []
        all_vecs: list[np.ndarray] = []
        all_valid: list[bool] = []
        history: list[TuningRecord] = []

        best_shape: tuple[int, ...] | None = None
        best_plan: JointPlan | None = None
        best_report: VerificationReport | None = None
        best_latency: float | None = None
        best_step = -1

        def _layout_sig(plan_i: JointPlan) -> tuple[tuple[int, str, str], ...]:
            return tuple(
                (eid, plan_i.carriers[eid].stop_point, plan_i.carriers[eid].storage_scope)
                for eid in sorted(plan_i.carriers)
            )

        def _record(step_i: int, fp: str, phase: str, mu: float | None, sd: float | None, pv: float, cei: float) -> None:
            nonlocal best_shape, best_plan, best_report, best_latency, best_step
            ts_t, fg_i, plan_i, rep_i, base_f = pool_by_fp[fp]
            func_i, ext_i = shape_artifacts[ts_t]
            measured_fps.add(fp)
            outcome = eval_fn(func_i, ext_i, plan_i, rep_i)
            feat_real = extract_joint_features(
                fg_i,
                plan_i,
                rep_i,
                ledger=outcome.ledger,
                regime_cycles=base_f.regime_cycles,
                problem_shape=problem_shape,
                hw=resolved_hw,
            )
            pool_by_fp[fp] = (ts_t, fg_i, plan_i, rep_i, feat_real)
            all_vecs.append(feat_real.vector)
            is_ok = bool(outcome.ok and outcome.latency_us is not None and outcome.latency_us > 0.0)
            all_valid.append(is_ok)

            # Real-time ptxas async_cp == 0 basin detection: if a multi-stage SMEM plan fails to emit
            # ANY hardware async copy (LDGSTS/UTMALDG/cp.async), prune deeper stages in the same basin!
            if (
                prune_async_zero_basin
                and outcome.ledger is not None
                and outcome.ledger.compile_ok
                and plan_i.pipeline_stages >= 2
                and outcome.ledger.async_cp_count == 0
                and any(cs.storage_scope == "shared.dyn" for cs in plan_i.carriers.values())
            ):
                sig_key = (ts_t, _layout_sig(plan_i))
                async_zero_signatures.add(sig_key)
                for c_fp, (c_ts, _c_fg, c_pl, _c_rep, _c_ft) in pool_by_fp.items():
                    if (
                        c_fp not in measured_fps
                        and c_ts == ts_t
                        and c_pl.pipeline_stages > plan_i.pipeline_stages
                        and _layout_sig(c_pl) == sig_key[1]
                    ):
                        pruned_basin_fps.add(c_fp)

            if is_ok and outcome.latency_us is not None:
                ok_feats.append(feat_real)
                ok_y_log.append(math.log(outcome.latency_us))
                if best_latency is None or outcome.latency_us < best_latency:
                    best_latency = outcome.latency_us
                    best_shape = ts_t
                    best_plan = plan_i
                    best_report = rep_i
                    best_step = step_i
            history.append(
                TuningRecord(
                    step=step_i,
                    plan_fp=fp,
                    plan_tag=plan_i.plan_tag,
                    phase=phase,
                    ok=is_ok,
                    latency_us=outcome.latency_us if is_ok else None,
                    predicted_mean_log=mu,
                    predicted_std_log=sd,
                    p_valid=pv,
                    cei_score=cei,
                    actual_or_est_cta=feat_real.actual_or_est_cta,
                    error_msg=outcome.error_msg,
                )
            )

        step = 0
        for fp in init_fps[:budget]:
            if fp not in measured_fps and fp not in pruned_basin_fps:
                _record(step, fp, "init_stratified", None, None, 1.0, 0.0)
                step += 1

        no_improve = 0
        while step < budget:
            unmeasured = [
                (fp, tup)
                for fp, tup in pool_by_fp.items()
                if fp not in measured_fps and fp not in pruned_basin_fps
            ]
            if not unmeasured:
                break
            vclf.fit(all_vecs, all_valid)
            if ok_feats:
                prior.fit(ok_feats, ok_y_log)
                res_y = np.array(
                    [y - prior.predict(f) for f, y in zip(ok_feats, ok_y_log)], dtype=np.float64
                )
                gp.fit(np.vstack([f.vector for f in ok_feats]), res_y)
            y_best = min(ok_y_log) if ok_y_log else 0.0
            ranked = []
            for fp, (_ts, _fg, _pl, _rp, feat) in unmeasured:
                pv = vclf.predict_proba(feat.vector)
                if ok_feats:
                    m_p = prior.predict(feat)
                    mu_r, sd_r = gp.predict(feat.vector)
                    mu_g = m_p + mu_r
                    cei = pv * expected_improvement_min(mu_g, sd_r, y_best, xi=self.cei_xi)
                    tie = -mu_g
                else:
                    mu_g = prior.predict(feat)
                    sd_r = 1.0
                    cei = pv
                    tie = -mu_g
                ranked.append((cei, tie, fp, mu_g, sd_r, pv))
            ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)

            selected = None
            for cand in ranked:
                cei_v, _, fp_c, mu_n, sd_n, pv_n = cand
                if ptxas_prefilter_fn is not None:
                    ts_c, fg_c, pl_c, rp_c, base_fc = pool_by_fp[fp_c]
                    func_c, ext_c = shape_artifacts[ts_c]
                    lg = ptxas_prefilter_fn(func_c, ext_c, pl_c, rp_c)
                    if lg is not None:
                        upd_fc = extract_joint_features(
                            fg_c,
                            pl_c,
                            rp_c,
                            ledger=lg,
                            regime_cycles=base_fc.regime_cycles,
                            problem_shape=problem_shape,
                            hw=resolved_hw,
                        )
                        pool_by_fp[fp_c] = (ts_c, fg_c, pl_c, rp_c, upd_fc)
                        if not lg.compile_ok or not lg.passed_gate:
                            pruned_basin_fps.add(fp_c)
                            all_vecs.append(upd_fc.vector)
                            all_valid.append(False)
                            history.append(
                                TuningRecord(
                                    step=step,
                                    plan_fp=fp_c,
                                    plan_tag=pl_c.plan_tag,
                                    phase="ptxas_prefilter_reject",
                                    ok=False,
                                    latency_us=None,
                                    predicted_mean_log=mu_n,
                                    predicted_std_log=sd_n,
                                    p_valid=pv_n,
                                    cei_score=cei_v,
                                    actual_or_est_cta=upd_fc.actual_or_est_cta,
                                    error_msg=lg.reject_reason,
                                )
                            )
                            continue
                selected = cand
                break

            if selected is None:
                break
            cei_v, _, fp_next, mu_n, sd_n, pv_n = selected
            prev_best = best_latency
            _record(step, fp_next, "graybox_bo", mu_n, sd_n, pv_n, cei_v)
            step += 1
            if convergence_patience is not None and best_latency is not None:
                if prev_best is None or (prev_best - best_latency) / max(1e-9, prev_best) >= min_rel_gain:
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= convergence_patience:
                        break

        if ok_feats:
            prior.fit(ok_feats, ok_y_log)

        t_res = TuningResult(
            graph_name="tile_shape_co_search",
            best_plan=best_plan,
            best_report=best_report,
            best_latency_us=best_latency,
            best_eval_step=best_step,
            total_evals=len(history),
            ok_evals=len(ok_feats),
            fail_evals=len(history) - len(ok_feats),
            calibrated_regime_name=prior.regime_name,
            calibrated_weights=tuple(float(w) for w in prior.weights),
            history=tuple(history),
        )
        return TileShapeTuningResult(
            best_tile_shape=best_shape,
            best_plan=best_plan,
            best_report=best_report,
            best_latency_us=best_latency,
            best_eval_step=best_step,
            per_shape_legal_counts=per_shape_legal,
            per_shape_pruned_counts=per_shape_pruned,
            tuning_result=t_res,
        )

    def co_search_ternary(
        self,
        prim_func_builder: Callable[[tuple[int, ...]], object],
        tile_shapes: Sequence[tuple[int, ...]],
        warp_choices: Sequence[int],
        base_config: object,
        eval_fn: Callable[[object, object, JointPlan, VerificationReport], EvalOutcome],
        *,
        problem_shape: tuple[int, ...] | None = None,
        budget: int = 10,
        hw: object | None = None,
        ptxas_prefilter_fn: Callable[[object, object, JointPlan, VerificationReport], PtxasResourceLedger | None] | None = None,
    ) -> TileShapeTuningResult:
        """Stage 3 First-Class Ternary Joint Decision over U(Tile, Warps) x L x P."""
        return self.co_search_tile_shapes(
            prim_func_builder=prim_func_builder,
            tile_shapes=tile_shapes,
            base_config=base_config,
            eval_fn=eval_fn,
            budget=budget,
            hw=hw,
            problem_shape=problem_shape,
            warp_choices=warp_choices,
            ptxas_prefilter_fn=ptxas_prefilter_fn,
            prune_async_zero_basin=True,
            top_k_init_tiles=3,
        )

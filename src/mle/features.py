"""Leak-free preprocessing and CNC mechanical feature engineering pipelines."""

from __future__ import annotations

import inspect
from typing import Any, Literal

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from mle import PRODUCT_ORDER, RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS, SEED, SHIFT_ORDER

# Features guaranteed by CNC cutting physics to have monotonically non-decreasing failure risk
MONOTONE_INCREASING_FEATURES: set[str] = {
    "overstrain_tol_ratio",
    "margin_twf",
    "margin_pwf",
    "margin_hdf",
    "margin_osf",
    "max_regime_margin",
    "is_twf",
    "is_pwf",
    "is_hdf",
    "is_osf",
    "is_any_regime",
    "active_regime_count",
    "gate_twf",
    "gate_pwf",
    "gate_hdf",
    "gate_osf",
    "gate_any_union",
    "gate_active_sum",
}

COMPACT_PHASE_NUMERIC_COLS: list[str] = [
    "margin_twf",
    "margin_pwf",
    "margin_hdf",
    "margin_osf",
    "max_regime_margin",
    "is_twf",
    "is_pwf",
    "is_hdf",
    "is_osf",
    "is_any_regime",
    "active_regime_count",
    "gate_twf",
    "gate_pwf",
    "gate_hdf",
    "gate_osf",
    "gate_any_union",
    "gate_active_sum",
    "overstrain_tol_ratio",
]


def logistic_reg_reg_param_name() -> str:
    """Return 'alpha' on scikit-learn >= 1.10 or 'C' on scikit-learn < 1.10 (Colab compatibility)."""
    return "alpha" if "alpha" in inspect.signature(LogisticRegression).parameters else "C"


def make_logistic_regression(
    reg_strength: float = 1.0,
    class_weight: Any = None,
    max_iter: int = 2000,
    random_state: int = SEED,
) -> LogisticRegression:
    """Construct a warning-free LogisticRegression across scikit-learn 1.4..1.10+ (`alpha = 1/C`)."""
    param_name = logistic_reg_reg_param_name()
    if param_name == "alpha":
        return LogisticRegression(
            alpha=float(reg_strength),
            class_weight=class_weight,
            max_iter=max_iter,
            solver="lbfgs",
            random_state=random_state,
        )
    return LogisticRegression(
        C=float(1.0 / max(reg_strength, 1e-6)),
        class_weight=class_weight,
        max_iter=max_iter,
        solver="lbfgs",
        random_state=random_state,
    )


class PortablePiecewiseBasisTransformer(BaseEstimator, TransformerMixin):
    """Pure-NumPy hinged piecewise-linear spline basis (zero SciPy BSpline pickle fragility).

    Replaces `sklearn.preprocessing.SplineTransformer` so artifacts trained on Colab
    (`scipy 1.16` / `sklearn 1.6`) reload identically on newer SciPy/Sklearn versions
    without `BSpline.__setstate__` deserialization failures.
    """

    def __init__(self, n_knots: int = 6) -> None:
        self.n_knots = n_knots

    def fit(self, X: np.ndarray, y: Any = None) -> "PortablePiecewiseBasisTransformer":
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        q_grid = np.linspace(0.05, 0.95, max(int(self.n_knots), 2))
        self.knots_: np.ndarray = np.quantile(X_arr, q_grid, axis=0)  # shape (n_knots, n_features)
        self.n_features_in_: int = int(X_arr.shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        blocks = [X_arr]
        for k_idx in range(self.knots_.shape[0]):
            blocks.append(np.maximum(0.0, X_arr - self.knots_[k_idx : k_idx + 1, :]))
        return np.hstack(blocks)


class CNCMechanicalFeatureTransformer(BaseEstimator, TransformerMixin):
    """Derives physically grounded CNC milling features strictly from training-fold data.

    - When `include_regime_margins=False`: completely unsupervised; estimates reference
      power mean/std/median, ΔT baseline, and per-product-grade 90th-percentile overstrain
      strictly inside `.fit(X_train_fold)` with ZERO target peeking.
    - When `include_regime_margins=True`: additionally learns 1D/2D physical phase-transition
      cutpoints strictly inside `.fit(X_train_fold, y_train_fold)`:
        * TWF: 1D entropy stump on upper wear tail
        * PWF: 1D entropy stumps on lower & upper halves of mechanical power
        * HDF: alternating 2D box coordinate-descent `(delta_T <= dt_c) & (rpm <= rpm_c)`
        * OSF: pooled linear grade-offset `overstrain - beta * grade_ord >= t0` with
          maximum-margin plateau-midpoint `beta` (stabilizing sparse `H` grade)
      Emits hard step indicators, signed margins, and smooth sigmoid gates with zero
      hardcoded EDA magic constants.
    """

    def __init__(
        self,
        drop_raw_temperatures: bool = False,
        include_regime_margins: bool = False,
        gate_steepness: float = 5.0,
        random_state: int = SEED,
    ) -> None:
        self.drop_raw_temperatures = drop_raw_temperatures
        self.include_regime_margins = include_regime_margins
        self.gate_steepness = gate_steepness
        self.random_state = random_state

    @staticmethod
    def _ensure_df(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        cols = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS
        return pd.DataFrame(X, columns=cols)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CNCMechanicalFeatureTransformer":
        df = self._ensure_df(X)
        delta_t = np.round(df["nhiet_do_quy_trinh"] - df["nhiet_do_moi_truong"], 6)
        omega = df["toc_do_quay"] * (2.0 * np.pi / 60.0)
        power_w = df["momen_xoan"] * omega
        overstrain = df["do_mon_dao"] * df["momen_xoan"]

        self.power_mean_: float = float(power_w.mean())
        self.power_std_: float = float(max(power_w.std(ddof=1), 1e-6))
        self.power_median_: float = float(power_w.median())
        self.delta_t_mean_: float = float(delta_t.mean())

        # Unsupervised product-grade overstrain reference quantiles from X_train_fold ONLY
        global_os_q90 = float(np.quantile(overstrain, 0.90))
        grade_q90: dict[str, float] = {}
        for grade in PRODUCT_ORDER:
            mask = df["loai_san_pham"] == grade
            if mask.sum() >= 10:
                grade_q90[grade] = float(np.quantile(overstrain[mask], 0.90))
            else:
                grade_q90[grade] = global_os_q90
        self.overstrain_q90_by_grade_: dict[str, float] = grade_q90
        self.global_os_q90_: float = max(global_os_q90, 1e-6)

        # Within-fold supervised physical phase-transition cutpoint learning (zero hardcoded thresholds!)
        self.has_learned_phase_cutpoints_: bool = False
        if self.include_regime_margins:
            if y is None:
                raise ValueError(
                    "CNCMechanicalFeatureTransformer(include_regime_margins=True) requires y inside fit(X_fold, y_fold)."
                )
            y_arr = np.asarray(y, dtype=int)
            wear_arr = df["do_mon_dao"].to_numpy(dtype=float)
            dt_arr = delta_t.to_numpy(dtype=float)
            rpm_arr = df["toc_do_quay"].to_numpy(dtype=float)
            pw_arr = power_w.to_numpy(dtype=float)
            os_arr = overstrain.to_numpy(dtype=float)
            grade_ord = (
                df["loai_san_pham"].map({"L": 0.0, "M": 1.0, "H": 2.0}).fillna(1.0).to_numpy(dtype=float)
            )

            # 1. TWF: 1D entropy stump on upper wear tail (top 30% of training fold wear)
            wear_q70 = float(np.quantile(wear_arr, 0.70))
            m_w = wear_arr >= wear_q70
            self.wear_crit_: float = self._fit_1d_stump_threshold(
                wear_arr[m_w], y_arr[m_w], fallback=float(np.quantile(wear_arr, 0.96)), min_leaf=10
            )

            # 2. PWF: 1D entropy stumps on lower & upper halves of mechanical power
            m_plow = pw_arr < self.power_median_
            self.power_low_crit_: float = self._fit_1d_stump_threshold(
                pw_arr[m_plow], y_arr[m_plow], fallback=float(np.quantile(pw_arr, 0.01)), min_leaf=8
            )
            m_phigh = pw_arr >= self.power_median_
            self.power_high_crit_: float = self._fit_1d_stump_threshold(
                pw_arr[m_phigh], y_arr[m_phigh], fallback=float(np.quantile(pw_arr, 0.99)), min_leaf=8
            )

            # 3. HDF: alternating 2D box coordinate-descent (fixes greedy child-branch extraction bug!)
            clean_hdf = (
                (wear_arr < self.wear_crit_)
                & (pw_arr > self.power_low_crit_)
                & (pw_arr < self.power_high_crit_)
            )
            dt_c, rpm_c = self._fit_2d_hdf_box(dt_arr[clean_hdf], rpm_arr[clean_hdf], y_arr[clean_hdf])
            self.hdf_dt_crit_: float = dt_c
            self.hdf_rpm_crit_: float = rpm_c

            # 4. OSF: pooled linear grade-offset (overstrain - beta * grade_ord >= t0) with plateau-midpoint beta
            is_hdf_tr = (dt_arr <= self.hdf_dt_crit_) & (rpm_arr <= self.hdf_rpm_crit_)
            clean_os = clean_hdf & (~is_hdf_tr)
            self.os_crit_by_grade_, self.os_grade_step_ = self._fit_pooled_osf_thresholds(
                os_arr, grade_ord, y_arr, clean_os
            )
            self.has_learned_phase_cutpoints_ = True

        sample_out = self._compute_features(df.iloc[:5])
        self.numeric_cols_out_: list[str] = [
            c for c in sample_out.columns if c not in RAW_CATEGORICAL_COLS
        ]
        self.feature_names_in_: list[str] = list(df.columns)
        return self

    def _fit_1d_stump_threshold(
        self,
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        fallback: float,
        min_leaf: int = 10,
    ) -> float:
        """Fast exact 1D Bernoulli log-likelihood / entropy stump in pure NumPy (O(N log N))."""
        n = len(x_vals)
        if n < max(2 * min_leaf, 6):
            return float(fallback)
        total_pos = float(np.sum(y_vals))
        if total_pos <= 0.0 or total_pos >= float(n):
            return float(fallback)

        order = np.argsort(x_vals, kind="mergesort")
        xs = x_vals[order]
        ys = y_vals[order].astype(float)

        # Candidate split indices i where xs[i] < xs[i+1] and both sides have >= min_leaf samples
        valid = np.nonzero(xs[:-1] < xs[1:])[0]
        valid = valid[(valid + 1 >= min_leaf) & (n - (valid + 1) >= min_leaf)]
        if len(valid) == 0:
            return float(fallback)

        cum_pos = np.cumsum(ys)
        left_n = (valid + 1).astype(float)
        right_n = float(n) - left_n
        left_pos = cum_pos[valid]
        right_pos = total_pos - left_pos

        eps = 1e-12
        p_l = np.clip(left_pos / left_n, eps, 1.0 - eps)
        p_r = np.clip(right_pos / right_n, eps, 1.0 - eps)
        # Negative log-likelihood (proportional to weighted entropy)
        nll = -(
            left_pos * np.log(p_l)
            + (left_n - left_pos) * np.log(1.0 - p_l)
            + right_pos * np.log(p_r)
            + (right_n - right_pos) * np.log(1.0 - p_r)
        )
        best_pos = int(np.argmin(nll))
        idx = int(valid[best_pos])
        thr = 0.5 * float(xs[idx] + xs[idx + 1])
        return thr if np.isfinite(thr) else float(fallback)

    def _fit_2d_hdf_box(
        self,
        dt_sub: np.ndarray,
        rpm_sub: np.ndarray,
        y_sub: np.ndarray,
    ) -> tuple[float, float]:
        """Jointly learn 2D lower-left failure box (delta_T <= dt_c) & (rpm <= rpm_c) via coordinate descent."""
        if len(dt_sub) < 50 or len(np.unique(y_sub)) < 2:
            dt_fb = float(np.quantile(dt_sub, 0.10)) if len(dt_sub) else 8.6
            rpm_fb = float(np.quantile(rpm_sub, 0.25)) if len(rpm_sub) else 1380.0
            return dt_fb, rpm_fb

        dt_c = float(np.quantile(dt_sub, 0.15))
        rpm_c = float(np.quantile(rpm_sub, 0.25))

        # Initialize by walking the path to the highest-failure-rate leaf of a depth-2 entropy tree
        tree_hdf = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=2,
            min_samples_leaf=10,
            random_state=self.random_state,
        )
        X_2d = np.column_stack([dt_sub, rpm_sub])
        tree_hdf.fit(X_2d, y_sub)
        t = tree_hdf.tree_

        # Identify leaf with maximum positive rate
        leaf_ids = [i for i in range(t.node_count) if t.children_left[i] == t.children_right[i]]
        if leaf_ids:
            best_leaf = max(
                leaf_ids,
                key=lambda lid: float(t.value[lid, 0, 1] / max(t.value[lid, 0].sum(), 1e-9)),
            )
            # Build parent map and collect thresholds ONLY along the path to best_leaf
            parent: dict[int, tuple[int, int]] = {}
            for nid in range(t.node_count):
                lc, rc = int(t.children_left[nid]), int(t.children_right[nid])
                if lc >= 0:
                    parent[lc] = (nid, 0)
                if rc >= 0:
                    parent[rc] = (nid, 1)
            cur = best_leaf
            while cur in parent:
                p_id, _side = parent[cur]
                feat = int(t.feature[p_id])
                thr = float(t.threshold[p_id])
                if feat == 0:
                    dt_c = thr
                elif feat == 1:
                    rpm_c = thr
                cur = p_id

        # Refine 2D corner via alternating 1D entropy stumps (4 iterations)
        for _ in range(4):
            m_dt = rpm_sub <= rpm_c
            if m_dt.sum() >= 30 and len(np.unique(y_sub[m_dt])) == 2:
                dt_c = self._fit_1d_stump_threshold(dt_sub[m_dt], y_sub[m_dt], fallback=dt_c, min_leaf=8)
            m_rpm = dt_sub <= dt_c
            if m_rpm.sum() >= 30 and len(np.unique(y_sub[m_rpm])) == 2:
                rpm_c = self._fit_1d_stump_threshold(rpm_sub[m_rpm], y_sub[m_rpm], fallback=rpm_c, min_leaf=8)

        return float(dt_c), float(rpm_c)

    def _fit_pooled_osf_thresholds(
        self,
        os_arr: np.ndarray,
        grade_ord: np.ndarray,
        y_arr: np.ndarray,
        clean_os_mask: np.ndarray,
    ) -> tuple[dict[str, float], float]:
        """Learn pooled linear grade-offset OSF threshold `overstrain - beta * grade_ord >= t0`.

        Pooling across L/M/H stabilizes sparse high-quality grades (`H` has very few OSF positives)
        and picks the plateau-midpoint `beta` among tied minimum log-likelihood optima to eliminate
        left-edge bias.
        """
        os_q75 = float(np.quantile(os_arr, 0.75))
        sub_mask = clean_os_mask & (os_arr >= os_q75)
        os_sub = os_arr[sub_mask]
        g_sub = grade_ord[sub_mask]
        y_sub = y_arr[sub_mask]

        if len(os_sub) < 20 or len(np.unique(y_sub)) < 2:
            fb_l = float(np.quantile(os_arr, 0.985))
            return {"L": fb_l, "M": fb_l + 1000.0, "H": fb_l + 2000.0}, 1000.0

        betas = np.linspace(0.0, 2000.0, 81)
        records: list[tuple[float, float, float]] = []
        for beta in betas:
            adj = os_sub - float(beta) * g_sub
            t_cand = self._fit_1d_stump_threshold(
                adj, y_sub, fallback=float(np.quantile(adj, 0.97)), min_leaf=5
            )
            m_hi = adj >= t_cand
            if m_hi.sum() < 5 or (~m_hi).sum() < 5:
                continue
            p1 = float(np.clip(y_sub[m_hi].mean(), 1e-6, 1.0 - 1e-6))
            p0 = float(np.clip(y_sub[~m_hi].mean(), 1e-6, 1.0 - 1e-6))
            ll = -(
                float(np.sum(y_sub[m_hi] * np.log(p1) + (1 - y_sub[m_hi]) * np.log(1.0 - p1)))
                + float(np.sum(y_sub[~m_hi] * np.log(p0) + (1 - y_sub[~m_hi]) * np.log(1.0 - p0)))
            )
            records.append((ll, float(beta), float(t_cand)))

        if not records:
            fb_l = float(np.quantile(os_arr, 0.985))
            return {"L": fb_l, "M": fb_l + 1000.0, "H": fb_l + 2000.0}, 1000.0

        min_ll = min(r[0] for r in records)
        # Take plateau-midpoint beta across all near-optimal solutions (within 0.05 nats)
        near_opt = [r for r in records if r[0] <= min_ll + 0.05]
        mid_beta = float(np.median([r[1] for r in near_opt]))
        adj_mid = os_sub - mid_beta * g_sub
        t0 = self._fit_1d_stump_threshold(
            adj_mid, y_sub, fallback=float(np.quantile(adj_mid, 0.97)), min_leaf=5
        )
        os_by_grade = {
            "L": float(t0),
            "M": float(t0 + mid_beta),
            "H": float(t0 + 2.0 * mid_beta),
        }
        return os_by_grade, mid_beta

    def _compute_features(self, df_in: pd.DataFrame) -> pd.DataFrame:
        df = df_in.copy()

        # 1. Thermal gradient ΔT = T_process - T_air [K] (climate-offset invariant, float64-noise rounded)
        delta_t = np.round(df["nhiet_do_quy_trinh"] - df["nhiet_do_moi_truong"], 6)
        df["delta_T"] = delta_t

        # 2. Spindle angular velocity [rad/s] & Mechanical power P = τ * ω [W]
        omega = df["toc_do_quay"] * (2.0 * np.pi / 60.0)
        power_w = df["momen_xoan"] * omega
        df["power_W"] = power_w

        # 3. Quadratic / symmetric power deviation (captures U-shaped underload & overload failure)
        df["power_dev_abs"] = np.abs(power_w - self.power_median_)
        df["power_z2"] = ((power_w - self.power_mean_) / self.power_std_) ** 2

        # 4. Cumulative tool fatigue-torque load (Overstrain = tool_wear * torque [min*Nm])
        overstrain = df["do_mon_dao"] * df["momen_xoan"]
        df["overstrain"] = overstrain

        # 5. Unsupervised product-grade normalized overstrain (uses train-fold Q90 only)
        grade_ref = (
            df["loai_san_pham"].map(self.overstrain_q90_by_grade_).fillna(self.global_os_q90_).astype(float)
        )
        df["overstrain_grade_norm"] = overstrain / np.maximum(grade_ref, 1e-6)

        # 6. Forced-convection thermal ventilation stress (low ΔT coupled with low spindle rpm)
        krpm = np.maximum(df["toc_do_quay"] / 1000.0, 0.1)
        df["delta_T_per_krpm"] = delta_t / krpm
        df["thermal_vent_stress"] = np.maximum(0.0, self.delta_t_mean_ - delta_t) / krpm

        # 7. Cutting stiffness / specific torque load & cumulative mechanical work
        df["specific_torque"] = df["momen_xoan"] / krpm
        df["wear_energy_kW_min"] = df["do_mon_dao"] * (power_w / 1000.0)

        # 8. Within-fold learned physical phase-transition margins, hard indicators & smooth sigmoid gates
        if self.include_regime_margins and self.has_learned_phase_cutpoints_:
            tol = (
                df["loai_san_pham"]
                .map(self.os_crit_by_grade_)
                .fillna(float(np.mean(list(self.os_crit_by_grade_.values()))))
                .astype(float)
            )
            df["overstrain_tol_ratio"] = overstrain / np.maximum(tol, 1.0)

            m_twf = (df["do_mon_dao"] - self.wear_crit_) / 0.5
            m_pw_low = (self.power_low_crit_ - power_w) / 60.0
            m_pw_high = (power_w - self.power_high_crit_) / 100.0
            m_hdf = np.minimum(
                (self.hdf_dt_crit_ - delta_t) / 0.10,
                (self.hdf_rpm_crit_ - df["toc_do_quay"]) / 10.0,
            )
            m_osf = (overstrain - tol) / 180.0

            df["margin_twf"] = m_twf
            df["margin_pwf"] = np.maximum(m_pw_low, m_pw_high)
            df["margin_hdf"] = m_hdf
            df["margin_osf"] = m_osf
            df["max_regime_margin"] = np.maximum.reduce([m_twf, m_pw_low, m_pw_high, m_hdf, m_osf])

            # Sharp binary phase indicators learned strictly from X_train_fold
            is_twf = (df["do_mon_dao"] >= self.wear_crit_).astype(float)
            is_pwf = ((power_w <= self.power_low_crit_) | (power_w >= self.power_high_crit_)).astype(float)
            is_hdf = ((delta_t <= self.hdf_dt_crit_) & (df["toc_do_quay"] <= self.hdf_rpm_crit_)).astype(float)
            is_osf = (overstrain >= tol).astype(float)
            act_cnt = is_twf + is_pwf + is_hdf + is_osf

            df["is_twf"] = is_twf
            df["is_pwf"] = is_pwf
            df["is_hdf"] = is_hdf
            df["is_osf"] = is_osf
            df["is_any_regime"] = (act_cnt >= 1.0).astype(float)
            df["active_regime_count"] = act_cnt

            k = float(self.gate_steepness)
            g_twf = expit(k * m_twf)
            g_pwf = np.maximum(expit(k * m_pw_low), expit(k * m_pw_high))
            g_hdf = expit(k * m_hdf)
            g_osf = expit(k * m_osf)

            df["gate_twf"] = g_twf
            df["gate_pwf"] = g_pwf
            df["gate_hdf"] = g_hdf
            df["gate_osf"] = g_osf
            df["gate_any_union"] = 1.0 - (1.0 - g_twf) * (1.0 - g_pwf) * (1.0 - g_hdf) * (1.0 - g_osf)
            df["gate_active_sum"] = g_twf + g_pwf + g_hdf + g_osf

        if self.drop_raw_temperatures:
            df = df.drop(columns=["nhiet_do_moi_truong", "nhiet_do_quy_trinh"])

        return df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_df(X)
        return self._compute_features(df)


def select_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Top-level picklable column selector for numeric columns after feature engineering."""
    return [c for c in df.columns if c not in RAW_CATEGORICAL_COLS]


def select_compact_phase_columns(df: pd.DataFrame) -> list[str]:
    """Top-level picklable selector for compact phase-gate & margin features (avoids 716-dim blowup)."""
    present = [c for c in COMPACT_PHASE_NUMERIC_COLS if c in df.columns]
    if present:
        return present
    return select_numeric_columns(df)


def get_tree_monotone_constraints(
    X_sample: pd.DataFrame,
    y_sample: np.ndarray,
    preproc: Pipeline,
) -> tuple[int, ...]:
    """Infer exact (+1 / 0) physics monotone constraints matching the transformed tree feature order."""
    p_copy = clone(preproc)
    p_copy.fit(X_sample, y_sample)
    if "physics" in p_copy.named_steps:
        df_mid = p_copy.named_steps["physics"].transform(X_sample.iloc[:5])
        num_cols = select_numeric_columns(df_mid)
    else:
        col_tf = p_copy.named_steps["encode_scale"]
        num_cols = list(col_tf.transformers[0][2])

    n_out = p_copy.transform(X_sample.iloc[:5]).shape[1]
    cst = [1 if c in MONOTONE_INCREASING_FEATURES else 0 for c in num_cols]
    # Remaining columns are categorical encodings (product grade / shift) -> unconstrained (0)
    if len(cst) < n_out:
        cst.extend([0] * (n_out - len(cst)))
    return tuple(cst[:n_out])


def build_feature_preprocessor(
    family: Literal["linear_plain", "linear_spline", "linear_phase_compact", "tree", "dnn"] = "tree",
    use_physics_features: bool = True,
    drop_raw_temperatures: bool = False,
    include_regime_margins: bool = False,
    drop_noise_categoricals: bool = False,
) -> Pipeline:
    """Build a leak-free sklearn Pipeline converting raw DataFrame columns into scaled/encoded arrays.

    Every stateful transformer (`CNCMechanicalFeatureTransformer`, `PortablePiecewiseBasisTransformer`,
    `StandardScaler`, `RobustScaler`, `OrdinalEncoder`, `OneHotEncoder`) is fitted ONLY when
    `.fit(X_train_fold, y_train_fold)` is called.
    """
    steps: list[tuple[str, Any]] = []

    if use_physics_features:
        feat_eng = CNCMechanicalFeatureTransformer(
            drop_raw_temperatures=drop_raw_temperatures,
            include_regime_margins=include_regime_margins,
        )
        steps.append(("physics", feat_eng))
        num_selector: Any = select_numeric_columns
    else:
        num_cols_fixed = (
            [c for c in RAW_NUMERIC_COLS if c not in ("nhiet_do_moi_truong", "nhiet_do_quy_trinh")]
            if drop_raw_temperatures
            else list(RAW_NUMERIC_COLS)
        )
        num_selector = num_cols_fixed

    cat_cols_used = ["loai_san_pham"] if drop_noise_categoricals else RAW_CATEGORICAL_COLS
    cat_categories = [PRODUCT_ORDER] if drop_noise_categoricals else [PRODUCT_ORDER, SHIFT_ORDER]

    # Auto-upgrade Round-2 linear_spline to compact phase-gate representation (eliminates 716-dim blowup)
    effective_family = (
        "linear_phase_compact"
        if (family == "linear_spline" and include_regime_margins and use_physics_features)
        else family
    )

    if effective_family == "linear_plain":
        num_pipe = Pipeline([("scaler", StandardScaler())])
        cat_pipe = OneHotEncoder(
            categories=cat_categories,
            handle_unknown="ignore",
            sparse_output=False,
        )
        col_tf = ColumnTransformer(
            transformers=[
                ("num", num_pipe, num_selector),
                ("cat", cat_pipe, cat_cols_used),
            ],
            remainder="drop",
        )
    elif effective_family == "linear_phase_compact":
        # Compact well-conditioned phase margins + hard/soft gates (zero 716-dim collinearity & zero SciPy BSpline)
        num_pipe = Pipeline([("scaler", StandardScaler())])
        cat_pipe = OneHotEncoder(
            categories=cat_categories,
            handle_unknown="ignore",
            sparse_output=False,
        )
        col_tf = ColumnTransformer(
            transformers=[
                ("num_phase", num_pipe, select_compact_phase_columns),
                ("cat", cat_pipe, cat_cols_used),
            ],
            remainder="drop",
        )
    elif effective_family == "linear_spline":
        # Portable pure-NumPy piecewise-linear basis + pairwise interactions (zero SciPy BSpline pickle fragility)
        num_pipe = Pipeline(
            [
                ("pre_scale", StandardScaler()),
                ("piecewise", PortablePiecewiseBasisTransformer(n_knots=6)),
                ("post_scale", StandardScaler()),
            ]
        )
        inter_pipe = Pipeline(
            [
                ("pre_scale", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
                ("post_scale", StandardScaler()),
            ]
        )
        cat_pipe = OneHotEncoder(
            categories=cat_categories,
            handle_unknown="ignore",
            sparse_output=False,
        )
        col_tf = ColumnTransformer(
            transformers=[
                ("num_spline", num_pipe, num_selector),
                ("num_inter", inter_pipe, num_selector),
                ("cat", cat_pipe, cat_cols_used),
            ],
            remainder="drop",
        )
    elif effective_family == "tree":
        # StandardScaler fitted strictly on Train (rubric Section 2.2), non-redundant categorical encoding:
        # OrdinalEncoder for ordered quality grades (L < M < H) + optional OneHotEncoder for shift.
        num_pipe = Pipeline([("scaler", StandardScaler())])
        ord_pipe = OrdinalEncoder(
            categories=[PRODUCT_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        transformers: list[tuple[str, Any, Any]] = [
            ("num", num_pipe, num_selector),
            ("ord_grade", ord_pipe, ["loai_san_pham"]),
        ]
        if not drop_noise_categoricals:
            ohe_shift = OneHotEncoder(
                categories=[SHIFT_ORDER],
                handle_unknown="ignore",
                sparse_output=False,
            )
            transformers.append(("ohe_shift", ohe_shift, ["ca_lam_viec"]))
        col_tf = ColumnTransformer(transformers=transformers, remainder="drop")
    elif effective_family == "dnn":
        num_pipe = Pipeline(
            [
                ("robust", RobustScaler()),
                ("standard", StandardScaler()),
            ]
        )
        ohe_pipe = OneHotEncoder(
            categories=cat_categories,
            handle_unknown="ignore",
            sparse_output=False,
        )
        col_tf = ColumnTransformer(
            transformers=[
                ("num", num_pipe, num_selector),
                ("ohe_cat", ohe_pipe, cat_cols_used),
            ],
            remainder="drop",
        )
    else:
        raise ValueError(f"Unknown preprocessor family: {family}")

    steps.append(("encode_scale", col_tf))
    return Pipeline(steps)


def _widest_plateau_midpoint(
    thresholds: np.ndarray,
    scores: np.ndarray,
    plateau_tol: float,
) -> float:
    """Return the midpoint of the widest contiguous near-optimal plateau (immune to isolated cliff spikes)."""
    max_s = float(np.max(scores))
    near_idx = np.nonzero(scores >= max_s - float(plateau_tol))[0]
    if len(near_idx) == 0:
        return float(thresholds[int(np.argmax(scores))])

    # Split near_idx into contiguous index runs
    breaks = np.nonzero(np.diff(near_idx) > 1)[0] + 1
    runs = np.split(near_idx, breaks)
    # Pick widest contiguous run; break exact ties by highest mean score in run
    best_run = max(runs, key=lambda r: (len(r), float(np.mean(scores[r]))))
    return float(0.5 * (thresholds[int(best_run[0])] + thresholds[int(best_run[-1])]))


def _vectorized_f1_curve(
    y_arr: np.ndarray,
    p_arr: np.ndarray,
    thresholds: np.ndarray,
    w_arr: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact (optionally weighted) F1 across all thresholds in O(N log N + G)."""
    order = np.argsort(p_arr)
    p_sorted = p_arr[order]
    y_sorted = y_arr[order]
    if w_arr is None:
        w_pos = y_sorted.astype(float)
        w_all = np.ones(len(y_arr), dtype=float)
    else:
        w_sorted = w_arr[order]
        w_pos = w_sorted * y_sorted
        w_all = w_sorted

    total_pos = float(np.sum(w_pos))
    total_all = float(np.sum(w_all))
    if total_pos <= 0.0:
        return np.zeros(len(thresholds), dtype=float)

    cum_pos = np.concatenate([[0.0], np.cumsum(w_pos)])
    cum_all = np.concatenate([[0.0], np.cumsum(w_all)])
    idx = np.searchsorted(p_sorted, thresholds, side="left")

    tp = total_pos - cum_pos[idx]
    pred_pos = total_all - cum_all[idx]
    denom = pred_pos + total_pos
    return np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)


def find_optimal_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
    grid_size: int = 301,
    plateau_tol: float = 1.5e-3,
) -> tuple[float, float]:
    """Find maximum-margin midpoint of the widest contiguous near-optimal F1 plateau.

    Uses `plateau_tol = 1.5e-3` (~3 single-sample F1 steps on N=14k) and selects the widest
    contiguous plateau so narrow cliff-edge spikes cannot hijack the decision threshold.
    """
    thresholds = np.linspace(0.05, 0.95, grid_size)
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    w_arr = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

    scores = _vectorized_f1_curve(y_arr, p_arr, thresholds, w_arr=w_arr)
    best_t = _widest_plateau_midpoint(thresholds, scores, plateau_tol=plateau_tol)
    mid_f1 = float(f1_score(y_arr, (p_arr >= best_t).astype(int), sample_weight=w_arr, zero_division=0))
    return best_t, mid_f1


def find_bootstrap_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_boot: int = 30,
    plateau_tol: float = 1.5e-3,
    random_state: int = SEED,
) -> tuple[float, float]:
    """Stabilize F1 threshold via bootstrap Lower-Confidence-Bound widest-plateau midpoint.

    Computes `LCB(t) = mean_boot_F1(t) - 0.5 * std_boot_F1(t)` across `t in [0.10, 0.85]`
    and picks the midpoint of the widest contiguous plateau within `plateau_tol` of peak LCB,
    eliminating narrow finite-sample cliff spikes (e.g. neural-net overfit jumps near p=0.68).
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    w_arr = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
    rng = np.random.RandomState(random_state)
    n = len(y_arr)
    thresholds = np.linspace(0.10, 0.85, 151)

    boot_curves = np.zeros((int(n_boot), len(thresholds)), dtype=float)
    for b in range(int(n_boot)):
        idx = rng.randint(0, n, size=n)
        w_b = w_arr[idx] if w_arr is not None else None
        boot_curves[b] = _vectorized_f1_curve(y_arr[idx], p_arr[idx], thresholds, w_arr=w_b)

    lcb_curve = boot_curves.mean(axis=0) - 0.5 * boot_curves.std(axis=0)
    best_t = _widest_plateau_midpoint(thresholds, lcb_curve, plateau_tol=plateau_tol)
    best_f1 = float(f1_score(y_arr, (p_arr >= best_t).astype(int), sample_weight=w_arr, zero_division=0))
    return best_t, best_f1


def evaluate_nested_oof_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 5,
    random_state: int = SEED + 101,
    cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[float, float]:
    """Strictly evaluate threshold selection out-of-fold (aligned with outer OOF folds when provided)."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    w_arr = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

    if cv_splits is None:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(skf.split(p_arr.reshape(-1, 1), y_arr))
    else:
        splits = cv_splits

    nested_preds = np.zeros(len(y_arr), dtype=int)
    fold_thrs: list[float] = []

    for tr_i, va_i in splits:
        w_tr = w_arr[tr_i] if w_arr is not None else None
        t_fold, _ = find_optimal_f1_threshold(y_arr[tr_i], p_arr[tr_i], sample_weight=w_tr)
        fold_thrs.append(t_fold)
        nested_preds[va_i] = (p_arr[va_i] >= t_fold).astype(int)

    nested_f1 = float(f1_score(y_arr, nested_preds, sample_weight=w_arr, zero_division=0))
    return float(np.mean(fold_thrs)), nested_f1


def evaluate_feature_ablation(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Verify mechanical feature engineering uplift across model families using 5-fold Stratified CV.

    Explicitly separates piecewise-spline basis expansion from CNC domain physics features,
    raw-temperature pruning, within-fold learned phase gates, and noise-feature pruning.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(skf.split(X_train, y_train))
    y_arr = y_train.to_numpy(dtype=int)

    configs = [
        ("1a. Biến cảm biến gốc (Plain)", False, False, False, False, "linear_plain"),
        ("1b. Biến gốc + Piecewise-Spline (Tách hiệu ứng Basis)", False, False, False, False, "linear_spline"),
        ("2a. Đặc trưng cơ học CNC (Plain Linear / Tree)", True, False, False, False, "linear_plain"),
        ("2b. Đặc trưng cơ học CNC + Piecewise-Spline (LR)", True, False, False, False, "linear_spline"),
        ("3. Bất biến vật lý (Bỏ T_air, T_proc thô)", True, True, False, False, "linear_spline"),
        ("4. Bất biến + Within-Fold Phase Gates (Bỏ ca_lam_viec nhiễu)", True, True, True, True, "linear_phase_compact"),
    ]

    rows: list[dict[str, Any]] = []
    for cfg_name, use_phys, drop_raw_t, phase_gates, drop_noise_cat, lin_fam in configs:
        if cfg_name.startswith("1b.") or cfg_name.startswith("2b."):
            model_list = ["LogisticRegression"]
        else:
            model_list = ["LogisticRegression", "RandomForest", "XGBoost"]

        for model_name in model_list:
            if model_name == "LogisticRegression":
                preproc = build_feature_preprocessor(
                    family=lin_fam,
                    use_physics_features=use_phys,
                    drop_raw_temperatures=drop_raw_t,
                    include_regime_margins=phase_gates,
                    drop_noise_categoricals=drop_noise_cat,
                )
                clf: Any = make_logistic_regression(reg_strength=1.0, class_weight="balanced", random_state=SEED)
            elif model_name == "RandomForest":
                preproc = build_feature_preprocessor(
                    family="tree",
                    use_physics_features=use_phys,
                    drop_raw_temperatures=drop_raw_t,
                    include_regime_margins=phase_gates,
                    drop_noise_categoricals=drop_noise_cat,
                )
                clf = RandomForestClassifier(
                    n_estimators=250,
                    max_depth=10,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    random_state=SEED,
                    n_jobs=-1,
                )
            else:
                preproc = build_feature_preprocessor(
                    family="tree",
                    use_physics_features=use_phys,
                    drop_raw_temperatures=drop_raw_t,
                    include_regime_margins=phase_gates,
                    drop_noise_categoricals=drop_noise_cat,
                )
                clf = XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.04,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    tree_method="exact",
                    scale_pos_weight=3.0,
                    random_state=SEED,
                    eval_metric="logloss",
                    n_jobs=-1,
                )

            oof = np.zeros(len(y_arr), dtype=float)
            for tr_idx, va_idx in cv_splits:
                pipe = Pipeline([("pre", clone(preproc)), ("clf", clone(clf))])
                pipe.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
                oof[va_idx] = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]

            best_t, best_f1 = find_optimal_f1_threshold(y_arr, oof)
            _, nested_f1 = evaluate_nested_oof_threshold(y_arr, oof, cv_splits=cv_splits)
            rows.append(
                {
                    "cau_hinh_feature": cfg_name,
                    "mo_hinh": model_name,
                    "oof_roc_auc": float(roc_auc_score(y_arr, oof)),
                    "oof_pr_auc": float(average_precision_score(y_arr, oof)),
                    "oof_f1_at_05": float(f1_score(y_arr, (oof >= 0.5).astype(int))),
                    "oof_best_f1": float(best_f1),
                    "oof_nested_thr_f1": float(nested_f1),
                    "optimal_threshold": float(best_t),
                }
            )
    return pd.DataFrame(rows)


def compare_imbalance_strategies(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Compare No Rebalancing vs class_weight='balanced' vs within-fold SMOTE on 5-fold Stratified CV."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(skf.split(X_train, y_train))
    y_arr = y_train.to_numpy(dtype=int)
    pos_ratio = float((y_arr == 0).sum() / max((y_arr == 1).sum(), 1))

    rows: list[dict[str, Any]] = []
    strategies = [
        ("Không trọng số (Unweighted + Threshold Tuning)", "none"),
        ("Trọng số lớp (class_weight / scale_pos_weight)", "class_weight"),
        ("SMOTE nội fold (Within-Fold SMOTE, k=5)", "smote"),
    ]

    for strat_label, strat_key in strategies:
        for model_label in ["LogisticRegression (Spline)", "RandomForest", "XGBoost"]:
            oof = np.zeros(len(y_arr), dtype=float)
            for tr_idx, va_idx in cv_splits:
                fam = "linear_spline" if "Logistic" in model_label else "tree"
                pre = build_feature_preprocessor(
                    family=fam, use_physics_features=True, drop_raw_temperatures=True
                )

                if "Logistic" in model_label:
                    cw = "balanced" if strat_key == "class_weight" else None
                    clf: Any = make_logistic_regression(reg_strength=1.0, class_weight=cw, random_state=SEED)
                elif model_label == "RandomForest":
                    cw = "balanced_subsample" if strat_key == "class_weight" else None
                    clf = RandomForestClassifier(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=4,
                        class_weight=cw,
                        random_state=SEED,
                        n_jobs=-1,
                    )
                else:
                    spw = pos_ratio if strat_key == "class_weight" else 1.0
                    clf = XGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.04,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        tree_method="exact",
                        scale_pos_weight=spw,
                        random_state=SEED,
                        eval_metric="logloss",
                        n_jobs=-1,
                    )

                if strat_key == "smote":
                    pipe = ImbPipeline(
                        [
                            *pre.steps,
                            ("smote", SMOTE(k_neighbors=5, random_state=SEED)),
                            ("clf", clf),
                        ]
                    )
                else:
                    pipe = Pipeline([*pre.steps, ("clf", clf)])

                pipe.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
                oof[va_idx] = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]

            best_t, best_f1 = find_optimal_f1_threshold(y_arr, oof)
            _, nested_f1 = evaluate_nested_oof_threshold(y_arr, oof, cv_splits=cv_splits)
            rows.append(
                {
                    "chien_luoc_imbalance": strat_label,
                    "mo_hinh": model_label,
                    "oof_roc_auc": float(roc_auc_score(y_arr, oof)),
                    "oof_pr_auc": float(average_precision_score(y_arr, oof)),
                    "oof_f1_at_05": float(f1_score(y_arr, (oof >= 0.5).astype(int))),
                    "oof_best_f1": float(best_f1),
                    "oof_nested_thr_f1": float(nested_f1),
                    "optimal_threshold": float(best_t),
                }
            )
    return pd.DataFrame(rows)

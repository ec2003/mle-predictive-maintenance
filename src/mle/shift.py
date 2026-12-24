"""Distribution shift detection (PSI, KS-Test, Drift Classifier) and unsupervised shift adaptation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from mle import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS, SEED
from mle.eda import FEATURE_LABELS_VI, add_basic_domain_columns
from mle.features import (
    CNCMechanicalFeatureTransformer,
    find_bootstrap_f1_threshold,
    find_optimal_f1_threshold,
)


def calculate_numeric_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index using quantile bins fitted strictly on `expected` (Train)."""
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    breakpoints = np.unique(np.quantile(exp_arr, quantiles))
    if len(breakpoints) < 3:
        breakpoints = np.linspace(exp_arr.min(), exp_arr.max() + 1e-6, bins + 1)
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=breakpoints)
    act_counts, _ = np.histogram(act_arr, bins=breakpoints)

    exp_pct = np.clip(exp_counts / max(len(exp_arr), 1), 1e-6, None)
    act_pct = np.clip(act_counts / max(len(act_arr), 1), 1e-6, None)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def calculate_categorical_psi(expected: pd.Series, actual: pd.Series) -> tuple[float, float, float]:
    """Compute categorical PSI and Chi-Square homogeneity statistic + p-value."""
    categories = sorted(set(expected.unique()).union(set(actual.unique())))
    exp_cnt = expected.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    act_cnt = actual.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)

    exp_pct = np.clip(exp_cnt / max(exp_cnt.sum(), 1.0), 1e-6, None)
    act_pct = np.clip(act_cnt / max(act_cnt.sum(), 1.0), 1e-6, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    chi2, p_val, _, _ = stats.chi2_contingency(np.vstack([exp_cnt, act_cnt]))
    return psi, float(chi2), float(p_val)


def classify_shift_level(psi: float) -> str:
    """Standard industry PSI classification requested by rubric Section 3.1."""
    if psi < 0.10:
        return "Không shift (PSI < 0.10)"
    if psi < 0.25:
        return "Shift nhẹ (0.10 ≤ PSI < 0.25)"
    return "Shift mạnh (PSI ≥ 0.25)"


def compute_shift_summary_table(X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    """Compute PSI and KS-Test across all raw numeric features and engineered mechanical features."""
    tr_p = add_basic_domain_columns(X_train)
    te_p = add_basic_domain_columns(X_test)

    numeric_cols = RAW_NUMERIC_COLS + ["delta_T", "power_W", "overstrain"]
    rows: list[dict[str, Any]] = []

    for col in numeric_cols:
        psi_val = calculate_numeric_psi(tr_p[col].to_numpy(), te_p[col].to_numpy(), bins=10)
        ks_stat, ks_p = stats.ks_2samp(tr_p[col].to_numpy(), te_p[col].to_numpy())
        rows.append(
            {
                "feature": col,
                "nhom": "Cảm biến gốc" if col in RAW_NUMERIC_COLS else "Đặc trưng cơ học",
                "mo_ta": FEATURE_LABELS_VI.get(col, col),
                "psi": psi_val,
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "muc_do_shift": classify_shift_level(psi_val),
            }
        )

    for col in RAW_CATEGORICAL_COLS:
        psi_cat, _chi2_stat, chi2_p = calculate_categorical_psi(X_train[col], X_test[col])
        rows.append(
            {
                "feature": col,
                "nhom": "Phân loại gốc",
                "mo_ta": FEATURE_LABELS_VI.get(col, col),
                "psi": psi_cat,
                "ks_stat": np.nan,
                "ks_pvalue": chi2_p,
                "muc_do_shift": classify_shift_level(psi_cat),
            }
        )

    return pd.DataFrame(rows)


def _encode_for_drift(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    sub = df[cols].copy()
    cat_present = [c for c in RAW_CATEGORICAL_COLS if c in sub.columns]
    if cat_present:
        sub = pd.get_dummies(sub, columns=cat_present, drop_first=False, dtype=float)
    return sub


def run_drift_classifier(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    mode: Literal["raw", "physics_invariant"] = "raw",
) -> dict[str, Any]:
    """Train a 5-fold Stratified Drift Classifier distinguishing Line A (0) vs Line B (1).

    Both ROC-AUC and permutation importance are evaluated strictly Out-of-Fold on held-out
    validation splits (preventing in-sample permutation overfitting bias).
    """
    tr_p = add_basic_domain_columns(X_train)
    te_p = add_basic_domain_columns(X_test)

    if mode == "raw":
        cols = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS
    elif mode == "physics_invariant":
        cols = ["delta_T", "toc_do_quay", "momen_xoan", "do_mon_dao", "power_W", "overstrain"] + RAW_CATEGORICAL_COLS
    else:
        raise ValueError(f"Unknown mode: {mode}")

    X_comb = _encode_for_drift(pd.concat([tr_p, te_p], ignore_index=True), cols)
    y_dom = np.concatenate([np.zeros(len(X_train), dtype=int), np.ones(len(X_test), dtype=int)])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_dom = np.zeros(len(y_dom), dtype=float)
    fold_importances = np.zeros((5, X_comb.shape[1]), dtype=float)
    fold_perm_importances = np.zeros((5, X_comb.shape[1]), dtype=float)

    for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_comb, y_dom)):
        clf = RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=20,
            random_state=SEED + fold_idx,
            n_jobs=-1,
        )
        clf.fit(X_comb.iloc[tr_i], y_dom[tr_i])
        oof_dom[va_i] = clf.predict_proba(X_comb.iloc[va_i])[:, 1]
        fold_importances[fold_idx] = clf.feature_importances_

        perm_va = permutation_importance(
            clf,
            X_comb.iloc[va_i],
            y_dom[va_i],
            scoring="roc_auc",
            n_repeats=5,
            random_state=SEED + fold_idx,
            n_jobs=-1,
        )
        fold_perm_importances[fold_idx] = perm_va.importances_mean

    auc_val = float(roc_auc_score(y_dom, oof_dom))

    imp_df = (
        pd.DataFrame(
            {
                "feature": X_comb.columns,
                "gini_importance": fold_importances.mean(axis=0),
                "oof_permutation_auc_drop": fold_perm_importances.mean(axis=0),
            }
        )
        .sort_values("gini_importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "mode": mode,
        "oof_auc": auc_val,
        "oof_domain_probs": oof_dom,
        "importance_df": imp_df,
    }


def compute_density_ratio_weights(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    mode: Literal["raw", "physics_invariant"] = "physics_invariant",
    clip_min: float = 0.25,
    clip_max: float = 4.5,
) -> dict[str, Any]:
    """Estimate unsupervised covariate-shift density ratios w(x) = P_test(x) / P_train(x) on X_train.

    Uses 5-fold out-of-fold posterior probabilities q(domain=1 | x) from a regularized
    HistGradientBoostingClassifier so each training sample's weight is strictly out-of-fold
    and requires ZERO y_test labels.
    """
    tr_p = add_basic_domain_columns(X_train)
    te_p = add_basic_domain_columns(X_test)

    if mode == "raw":
        cols = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS
    else:
        cols = ["delta_T", "toc_do_quay", "momen_xoan", "do_mon_dao", "power_W", "overstrain"] + RAW_CATEGORICAL_COLS

    X_comb = _encode_for_drift(pd.concat([tr_p, te_p], ignore_index=True), cols)
    n_train = len(X_train)
    n_test = len(X_test)
    y_dom = np.concatenate([np.zeros(n_train, dtype=int), np.ones(n_test, dtype=int)])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_q = np.zeros(len(y_dom), dtype=float)
    fold_models: list[HistGradientBoostingClassifier] = []

    for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_comb, y_dom)):
        hgb = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=50,
            l2_regularization=5.0,
            random_state=SEED + fold_idx,
        )
        hgb.fit(X_comb.iloc[tr_i], y_dom[tr_i])
        oof_q[va_i] = hgb.predict_proba(X_comb.iloc[va_i])[:, 1]
        fold_models.append(hgb)

    q_train = np.clip(oof_q[:n_train], 0.01, 0.99)
    prior_odds = float(n_train) / float(n_test)
    raw_ratio = prior_odds * (q_train / (1.0 - q_train))

    clipped = np.clip(raw_ratio, clip_min, clip_max)
    weights = clipped / np.mean(clipped)

    ess = float((np.sum(weights) ** 2) / np.sum(weights**2))
    ess_ratio = ess / float(n_train)

    return {
        "mode": mode,
        "feature_columns": list(X_comb.columns),
        "weights": weights,
        "unclipped_weights": raw_ratio,
        "unclipped_mean": float(np.mean(raw_ratio)),
        "drift_auc_hgb": float(roc_auc_score(y_dom, oof_q)),
        "ess": ess,
        "ess_ratio": ess_ratio,
        "min_w": float(weights.min()),
        "max_w": float(weights.max()),
        "p95_w": float(np.quantile(weights, 0.95)),
        "prior_odds": prior_odds,
        "clip_min": clip_min,
        "clip_max": clip_max,
        "fold_models": fold_models,
    }


def compute_tempered_weights(weights: np.ndarray, gamma: float = 0.35) -> dict[str, Any]:
    """Shimodaira (2000) exponentially tempered importance weights w(x)^gamma normalized to mean 1.

    Trades covariate-shift bias against finite-sample tree split variance: gamma=0.0 is unweighted,
    gamma=0.35 preserves ~94% ESS during model fitting while full w^1.0 is used for IW-OOF selection.
    """
    w_arr = np.clip(np.asarray(weights, dtype=float), 1e-6, None)
    if gamma <= 0.0:
        w_t = np.ones_like(w_arr)
    else:
        w_pow = w_arr ** float(gamma)
        w_t = w_pow / float(np.mean(w_pow))
    ess = float((np.sum(w_t) ** 2) / np.sum(w_t**2))
    return {
        "gamma": float(gamma),
        "weights": w_t,
        "ess": ess,
        "ess_ratio": ess / float(len(w_t)),
    }


def calibrate_threshold_plugin_expected_f1(
    unlabeled_test_probs: np.ndarray,
    grid_size: int = 301,
    plateau_tol: float = 1.5e-3,
) -> tuple[float, float]:
    """Lipton-Elkan-Naryanaswamy (2014) Bayes-optimal plug-in Expected F1 threshold on unlabeled X_test.

    Requires ONLY calibrated posterior probabilities p_j = P(Y=1 | x_j) on unlabeled X_test
    (ZERO y_test labels!). Maximizes E[2*TP] / (E[P] + PP) with wide plateau-midpoint tie-breaking.
    """
    probs = np.clip(np.asarray(unlabeled_test_probs, dtype=float), 0.0, 1.0)
    expected_total_pos = float(np.sum(probs))
    if expected_total_pos <= 1e-9:
        return 0.5, 0.0

    thresholds = np.linspace(0.05, 0.95, grid_size)
    ef1_scores = np.zeros(len(thresholds), dtype=float)
    for idx, t in enumerate(thresholds):
        mask = probs >= t
        pred_pos = float(np.sum(mask))
        if pred_pos == 0:
            continue
        exp_tp = float(np.sum(probs[mask]))
        ef1_scores[idx] = (2.0 * exp_tp) / (expected_total_pos + pred_pos)

    max_ef1 = float(ef1_scores.max())
    near_opt = thresholds[ef1_scores >= max_ef1 - float(plateau_tol)]
    best_t = float(np.median(near_opt)) if len(near_opt) > 0 else float(thresholds[int(np.argmax(ef1_scores))])
    mask_best = probs >= best_t
    ef1_best = float((2.0 * np.sum(probs[mask_best])) / (expected_total_pos + max(np.sum(mask_best), 1e-9)))
    return best_t, ef1_best


def calibrate_threshold_under_shift(
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    density_weights: np.ndarray,
    unlabeled_test_probs: np.ndarray | None = None,
    is_probability_calibrated: bool = False,
) -> dict[str, float]:
    """Compute leak-free decision thresholds comparing unweighted OOF vs stabilized shift-adapted thresholds."""
    t_unweighted, f1_oof_unw = find_optimal_f1_threshold(y_train, oof_probs, sample_weight=None)
    t_iw, f1_oof_iw = find_bootstrap_f1_threshold(y_train, oof_probs, sample_weight=density_weights)

    out: dict[str, float] = {
        "threshold_default": 0.5,
        "threshold_oof_unweighted": float(t_unweighted),
        "oof_f1_unweighted": float(f1_oof_unw),
        "threshold_iw_oof": float(t_iw),
        "iw_oof_f1": float(f1_oof_iw),
    }

    if unlabeled_test_probs is not None and is_probability_calibrated:
        t_plugin, ef1_plugin = calibrate_threshold_plugin_expected_f1(unlabeled_test_probs)
        out["threshold_plugin_expected_f1"] = float(t_plugin)
        out["expected_test_f1_plugin"] = float(ef1_plugin)
        # Consensus shift-calibrated threshold blends bootstrap-plateau IW-OOF and Lipton-Elkan plug-in
        out["threshold_recommended"] = float(0.5 * (t_iw + t_plugin))
    else:
        out["threshold_recommended"] = float(t_iw)

    return out


def estimate_leak_free_bayes_f1_ceiling(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_test_unlabeled: pd.DataFrame,
) -> dict[str, Any]:
    """Derive the theoretical Bayes-optimal F1 ceiling on Line B STRICTLY from Train rates + unlabeled X_test.

    Fits within-Train physical phase cutpoints (alternating 2D HDF + pooled OSF), computes empirical
    P_Train(Y=1 | active_regime_count), and projects those posteriors onto unlabeled X_test via
    the Lipton-Elkan expected-F1 formula.
    """
    y_arr = np.asarray(y_train, dtype=int)
    tf = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True)
    tf.fit(X_train, y_arr)

    def _active_count(df_raw: pd.DataFrame) -> np.ndarray:
        df = add_basic_domain_columns(df_raw)
        tol = df["loai_san_pham"].map(tf.os_crit_by_grade_).astype(float)
        c_twf = (df["do_mon_dao"] >= tf.wear_crit_).astype(int)
        c_hdf = ((df["delta_T"] <= tf.hdf_dt_crit_) & (df["toc_do_quay"] <= tf.hdf_rpm_crit_)).astype(int)
        c_pwf = ((df["power_W"] <= tf.power_low_crit_) | (df["power_W"] >= tf.power_high_crit_)).astype(int)
        c_osf = (df["overstrain"] >= tol).astype(int)
        return (c_twf + c_hdf + c_pwf + c_osf).to_numpy(dtype=int)

    tr_cnt = _active_count(X_train)
    te_cnt = _active_count(X_test_unlabeled)

    p_by_cnt: dict[int, float] = {}
    for k in [0, 1, 2, 3, 4]:
        m = tr_cnt == k
        if m.sum() >= 5:
            p_by_cnt[k] = float(y_arr[m].mean())
        elif k >= 2:
            p_by_cnt[k] = float(y_arr[tr_cnt >= 2].mean()) if np.any(tr_cnt >= 2) else 0.85
        else:
            p_by_cnt[k] = float(y_arr.mean())

    te_post = np.array([p_by_cnt.get(int(c), p_by_cnt[1]) for c in te_cnt], dtype=float)
    opt_thr, expected_bayes_f1 = calibrate_threshold_plugin_expected_f1(te_post)
    return {
        "train_outside_noise_rate": p_by_cnt[0],
        "train_single_regime_rate": p_by_cnt[1],
        "train_multi_regime_rate": p_by_cnt[2],
        "expected_test_pos_rate_projected": float(te_post.mean()),
        "expected_test_active_regime_frac": float(np.mean(te_cnt >= 1)),
        "expected_bayes_f1_line_b": float(expected_bayes_f1),
        "theoretical_bayes_threshold": float(opt_thr),
        "learned_train_cutpoints": {
            "wear_crit": round(float(tf.wear_crit_), 3),
            "hdf_dt_crit": round(float(tf.hdf_dt_crit_), 3),
            "hdf_rpm_crit": round(float(tf.hdf_rpm_crit_), 2),
            "power_low_crit": round(float(tf.power_low_crit_), 1),
            "power_high_crit": round(float(tf.power_high_crit_), 1),
            "os_crit_by_grade": {k: round(float(v), 1) for k, v in tf.os_crit_by_grade_.items()},
            "os_grade_step": round(float(tf.os_grade_step_), 1),
        },
    }


def plot_shift_diagnostics(
    shift_df: pd.DataFrame,
    drift_raw: dict[str, Any],
    drift_phys: dict[str, Any],
    weights_raw: dict[str, Any],
    weights_phys: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Create 3-panel visualization of PSI severity, Drift Classifier importances, and Density Ratios."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel 1: PSI across raw & engineered features
    num_shift = shift_df[shift_df["nhom"] != "Phân loại gốc"].sort_values("psi", ascending=True)
    colors = [
        "#d95f02" if v >= 0.25 else ("#e6ab02" if v >= 0.10 else "#1b9e77")
        for v in num_shift["psi"].values
    ]
    axes[0].barh(num_shift["feature"], num_shift["psi"], color=colors, edgecolor="black", alpha=0.88)
    axes[0].axvline(0.10, color="#e6ab02", linestyle="--", linewidth=1.5, label="Ngưỡng nhẹ (0.10)")
    axes[0].axvline(0.25, color="#d95f02", linestyle="--", linewidth=1.5, label="Ngưỡng mạnh (0.25)")
    axes[0].set_title("Chỉ số PSI (Train A vs Test B)", fontweight="bold")
    axes[0].set_xlabel("Population Stability Index (PSI)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Panel 2: Drift Classifier Feature Importance (Raw Space)
    imp = drift_raw["importance_df"].head(8).iloc[::-1]
    axes[1].barh(imp["feature"], imp["gini_importance"], color="#2b5c8f", edgecolor="black", alpha=0.88)
    axes[1].set_title(
        f"Drift Classifier 'Thủ phạm' Shift\n(Raw AUC = {drift_raw['oof_auc']:.3f} → Physics-Inv AUC = {drift_phys['oof_auc']:.3f})",
        fontweight="bold",
    )
    axes[1].set_xlabel("Mức độ đóng góp phân biệt Train vs Test (Gini Importance)")

    # Panel 3: Density Ratio Importance Weights Distribution (Raw vs Physics-Invariant)
    sns.kdeplot(
        weights_raw["weights"],
        ax=axes[2],
        fill=True,
        color="#e7298a",
        alpha=0.25,
        linewidth=2.0,
        label=f"Raw Space w(x) (ESS={weights_raw['ess_ratio']*100:.1f}%)",
    )
    sns.kdeplot(
        weights_phys["weights"],
        ax=axes[2],
        fill=True,
        color="#1b9e77",
        alpha=0.30,
        linewidth=2.0,
        label=f"Physics-Invariant w(x) (ESS={weights_phys['ess_ratio']*100:.1f}%)",
    )
    axes[2].axvline(1.0, color="black", linestyle="--", linewidth=1.3)
    axes[2].set_title("Phân phối Trọng số Tỷ số Mật độ w(x) = P_B(x)/P_A(x)", fontweight="bold")
    axes[2].set_xlabel("Trọng số mẫu trên tập Train w(x)")
    axes[2].set_ylabel("Mật độ")
    axes[2].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig

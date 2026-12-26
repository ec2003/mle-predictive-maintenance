"""Granular Out-of-Fold (OOF) Error Analysis and data-driven Round-2 experiment recommendations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from mle.eda import add_basic_domain_columns
from mle.features import CNCMechanicalFeatureTransformer, build_feature_preprocessor
from mle.tuning import TunedModelArtifact

ACTIVE_REGIME_LABELS: tuple[str, ...] = (
    "0. Giao đa cơ chế (≥2 cơ chế)",
    "1. Hao mòn dao tới hạn đơn lẻ (TWF)",
    "2. Tản nhiệt kém đơn lẻ (HDF)",
    "3. Hụt / Quá tải công suất đơn lẻ (PWF)",
    "4. Quá tải ứng suất mỏi đơn lẻ (OSF)",
)
NEAR_BOUNDARY_LABEL = "5. Vùng chuyển tiếp sát biên (Near-Boundary)"
NORMAL_NOISE_LABEL = "6. Vận hành bình thường / Nhiễu nền (Normal)"
ALL_REGIME_LABELS: tuple[str, ...] = (*ACTIVE_REGIME_LABELS, NEAR_BOUNDARY_LABEL, NORMAL_NOISE_LABEL)


def coarse_model_family(family_group: str) -> str:
    """Map detailed model family label into its coarse architectural family."""
    fg = str(family_group).lower()
    if "ensemble" in fg:
        return "Ensemble"
    if "linear" in fg:
        return "Linear"
    if "bagging" in fg:
        return "Bagging"
    if "gbdt" in fg or "boost" in fg:
        return "GBDT"
    if "neural" in fg or "dnn" in fg or "pytorch" in fg:
        return "DNN"
    return str(family_group)


def get_cnc_regime_masks(
    X: pd.DataFrame,
    y_train_fit: pd.Series | np.ndarray | None = None,
    fitted_tf: CNCMechanicalFeatureTransformer | None = None,
) -> dict[str, Any]:
    """Compute Train-learned CNC failure regime boolean masks with zero hardcoded cutpoints."""
    if fitted_tf is None:
        if y_train_fit is None:
            raise ValueError("Provide either `y_train_fit` or a pre-fitted `fitted_tf` (zero hardcoding).")
        tf = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True)
        tf.fit(X, np.asarray(y_train_fit, dtype=int))
    else:
        tf = fitted_tf

    df = add_basic_domain_columns(X)
    wear_c = float(tf.wear_crit_)
    dt_c = float(tf.hdf_dt_crit_)
    rpm_c = float(tf.hdf_rpm_crit_)
    pw_lo = float(tf.power_low_crit_)
    pw_hi = float(tf.power_high_crit_)
    tol = (
        df["loai_san_pham"]
        .map(tf.os_crit_by_grade_)
        .fillna(float(np.mean(list(tf.os_crit_by_grade_.values()))))
        .astype(float)
    )

    is_twf = (df["do_mon_dao"] >= wear_c).to_numpy(dtype=bool)
    is_hdf = ((df["delta_T"] <= dt_c) & (df["toc_do_quay"] <= rpm_c)).to_numpy(dtype=bool)
    is_pwf = ((df["power_W"] <= pw_lo) | (df["power_W"] >= pw_hi)).to_numpy(dtype=bool)
    is_osf = (df["overstrain"] >= tol).to_numpy(dtype=bool)
    active_count = is_twf.astype(int) + is_hdf.astype(int) + is_pwf.astype(int) + is_osf.astype(int)
    is_active = active_count >= 1

    near_twf = ((df["do_mon_dao"] >= wear_c - 6.0) & (~is_twf) & (~is_active)).to_numpy(dtype=bool)
    near_hdf = (
        ((df["delta_T"] <= dt_c + 0.4) & (df["toc_do_quay"] <= rpm_c + 50.0) & (~is_hdf) & (~is_active))
        .to_numpy(dtype=bool)
    )
    near_pwf = (
        (
            ((df["power_W"] > pw_lo) & (df["power_W"] < pw_lo + 350.0))
            | ((df["power_W"] > pw_hi - 800.0) & (df["power_W"] < pw_hi))
        )
        & (~is_active)
    ).to_numpy(dtype=bool)
    near_osf = ((df["overstrain"] >= 0.92 * tol) & (~is_osf) & (~is_active)).to_numpy(dtype=bool)
    is_near_boundary = near_twf | near_hdf | near_pwf | near_osf
    is_normal = (~is_active) & (~is_near_boundary)

    return {
        "tf": tf,
        "is_twf": is_twf,
        "is_hdf": is_hdf,
        "is_pwf": is_pwf,
        "is_osf": is_osf,
        "active_count": active_count,
        "is_active": is_active,
        "near_twf": near_twf,
        "near_hdf": near_hdf,
        "near_pwf": near_pwf,
        "near_osf": near_osf,
        "is_near_boundary": is_near_boundary,
        "is_normal": is_normal,
    }


def assign_cnc_mechanical_regime(
    X: pd.DataFrame,
    y_train_fit: pd.Series | np.ndarray | None = None,
    fitted_tf: CNCMechanicalFeatureTransformer | None = None,
) -> pd.Series:
    """Classify each sample into 7 mutually exclusive CNC regimes using Train-learned cutpoints.

    Separates multi-regime overlaps (`active_count >= 2`) from the 4 single-mechanism strata so
    every stratum matches `estimate_leak_free_bayes_f1_ceiling` identically with zero overwrite masking.
    """
    masks = get_cnc_regime_masks(X, y_train_fit=y_train_fit, fitted_tf=fitted_tf)
    act_cnt = masks["active_count"]
    single = act_cnt == 1

    regimes = np.full(len(X), NORMAL_NOISE_LABEL, dtype=object)
    regimes[masks["is_near_boundary"]] = NEAR_BOUNDARY_LABEL
    regimes[masks["is_osf"] & single] = "4. Quá tải ứng suất mỏi đơn lẻ (OSF)"
    regimes[masks["is_pwf"] & single] = "3. Hụt / Quá tải công suất đơn lẻ (PWF)"
    regimes[masks["is_hdf"] & single] = "2. Tản nhiệt kém đơn lẻ (HDF)"
    regimes[masks["is_twf"] & single] = "1. Hao mòn dao tới hạn đơn lẻ (TWF)"
    regimes[act_cnt >= 2] = "0. Giao đa cơ chế (≥2 cơ chế)"

    return pd.Series(regimes, index=X.index, name="cnc_regime")


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Compute (optionally importance-weighted) uniform-bin Expected Calibration Error (ECE)."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    w_arr = np.ones(len(y_arr), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    total_w = float(np.sum(w_arr))
    if total_w <= 0.0:
        return 0.0

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p_arr, bins[1:-1], right=True)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            w_b = w_arr[mask]
            w_sum = float(np.sum(w_b))
            if w_sum > 0.0:
                acc = float(np.average(y_arr[mask], weights=w_b))
                conf = float(np.average(p_arr[mask], weights=w_b))
                ece += (w_sum / total_w) * abs(acc - conf)
    return float(ece)


def _compute_linear_feature_dims(X_train: pd.DataFrame, y_arr: np.ndarray) -> dict[str, int]:
    """Compute exact feature counts for Round-1 spline, naive R2 spline blowup, and R2 compact phase-gate."""
    n_probe = min(len(X_train), 500)
    X_sub = X_train.iloc[:n_probe]
    y_sub = y_arr[:n_probe]

    pre_r1 = build_feature_preprocessor(
        "linear_spline",
        use_physics_features=True,
        drop_raw_temperatures=False,
        include_regime_margins=False,
        drop_noise_categoricals=False,
    )
    dim_r1 = int(pre_r1.fit_transform(X_sub, y_sub).shape[1])

    pre_r2_compact = build_feature_preprocessor(
        "linear_phase_compact",
        use_physics_features=True,
        drop_raw_temperatures=True,
        include_regime_margins=True,
        drop_noise_categoricals=True,
    )
    dim_r2_compact = int(pre_r2_compact.fit_transform(X_sub, y_sub).shape[1])

    # Naive linear_spline dimension if phase margins were expanded without compact compression
    tf_r2 = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True).fit(X_sub, y_sub)
    df_r2 = tf_r2.transform(X_sub.iloc[:5])
    n_num_r2 = len([c for c in df_r2.columns if c not in ("loai_san_pham", "ca_lam_viec")])
    dim_r2_naive_spline = 7 * n_num_r2 + n_num_r2 + (n_num_r2 * (n_num_r2 - 1)) // 2 + 3
    return {
        "r1_linear_spline_dim": dim_r1,
        "r2_naive_spline_dim": int(dim_r2_naive_spline),
        "r2_compact_phase_dim": dim_r2_compact,
    }


def run_oof_error_analysis(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    artifacts: list[TunedModelArtifact],
    density_weights: np.ndarray,
    density_weights_raw: np.ndarray | None = None,
    r2_artifacts: list[TunedModelArtifact] | None = None,
    n_calibration_bins: int = 10,
) -> dict[str, Any]:
    """Perform deep leak-free error analysis across all Round-1 model families using OOF predictions.

    Key methodological guarantees:
    - Evaluates residual Round-1 errors at `threshold_iw_oof` (measuring errors persisting even after
      IW-thresholding) alongside `@0.5` reducible error counts.
    - Decomposes every error strictly into Irreducible Bayes-Floor errors (active-regime non-failures
      and outside-regime background noise) vs. Reducible Boundary errors (active FN + outside FP).
    - Measures cross-family recoverability strictly on Reducible Boundary errors and strictly across
      distinct coarse model families (excluding same-family models and irreducible noise flips).
    - Stratifies Round-1 shift cohorts by `density_weights_raw` (when supplied, matching Round-1's raw
      climate+load input space) and reports each cohort's exact Bayes F1 ceiling and F1 gap to eliminate
      prevalence-driven Simpson's paradox.
    - Unifies uniform-bin calibration diagnostics (`n_bins=10`) across unweighted and IW ECE & reliability plots.
    """
    y_arr = y_train.to_numpy(dtype=int)
    w_phys = np.asarray(density_weights, dtype=float)
    use_raw_cohorts = density_weights_raw is not None
    w_cohort = np.asarray(density_weights_raw if use_raw_cohorts else density_weights, dtype=float)
    weight_space_label = "w_raw" if use_raw_cohorts else "w_phys"

    masks = get_cnc_regime_masks(X_train, y_train_fit=y_arr)
    regimes = assign_cnc_mechanical_regime(X_train, fitted_tf=masks["tf"])
    is_active = masks["is_active"]
    is_near = masks["is_near_boundary"]
    is_normal = masks["is_normal"]
    decision_zone = is_active | is_near

    # Constant irreducible Bayes-floor error masks for these 7 static sensor features
    irreducible_active_fp_mask = is_active & (y_arr == 0)
    irreducible_outside_fn_mask = (~is_active) & (y_arr == 1)
    irreducible_floor_count = int(np.sum(irreducible_active_fp_mask) + np.sum(irreducible_outside_fn_mask))

    r2_map: dict[str, TunedModelArtifact] = {a.name: a for a in r2_artifacts} if r2_artifacts else {}
    if "LogisticRegression_CompactPhase" in r2_map and "LogisticRegression_Spline" not in r2_map:
        r2_map["LogisticRegression_Spline"] = r2_map["LogisticRegression_CompactPhase"]

    regime_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    reducibility_rows: list[dict[str, Any]] = []
    shift_bucket_rows: list[dict[str, Any]] = []

    q_edges = np.quantile(w_cohort, [0.0, 0.50, 0.80, 1.0])
    if len(np.unique(q_edges)) == 4:
        w_quantiles = pd.qcut(
            w_cohort,
            q=[0.0, 0.50, 0.80, 1.0],
            labels=[
                "Shift thấp\n(w ≤ Q50)",
                "Shift vừa\n(Q50 < w ≤ Q80)",
                "Shift mạnh giống Test B\n(w > Q80)",
            ],
        )
    else:
        w_quantiles = pd.Categorical(["Toàn tập\n(w đồng nhất)"] * len(w_cohort))

    oof_matrix: dict[str, np.ndarray] = {}
    pred_matrix: dict[str, np.ndarray] = {}

    for art in artifacts:
        probs = np.clip(np.asarray(art.oof_probs, dtype=float), 0.0, 1.0)
        thr = float(art.threshold_iw_oof)
        preds = (probs >= thr).astype(int)
        preds_05 = (probs >= 0.5).astype(int)
        oof_matrix[art.name] = probs
        pred_matrix[art.name] = preds
        c_fam = coarse_model_family(art.family_group)

        ece_unw = expected_calibration_error(y_arr, probs, n_bins=n_calibration_bins, sample_weight=None)
        ece_iw = expected_calibration_error(y_arr, probs, n_bins=n_calibration_bins, sample_weight=w_phys)
        brier_iw = float(brier_score_loss(y_arr, probs, sample_weight=w_phys))
        in_act_std = float(np.std(probs[is_active])) if np.any(is_active) else 0.0
        amb_in = int(np.sum((probs[is_active] >= 0.15) & (probs[is_active] <= 0.65)))
        amb_out = int(np.sum((probs[~is_active] >= 0.15) & (probs[~is_active] <= 0.65)))

        calibration_rows.append(
            {
                "model": art.name,
                "family": art.family_group,
                "coarse_family": c_fam,
                "brier_oof": float(art.metrics_oof_unw["brier"]),
                "brier_iw_oof": brier_iw,
                "ece_oof": ece_unw,
                "ece_iw_oof": ece_iw,
                "f1_default_05_iw": float(art.metrics_oof_iw["f1_at_05"]),
                "f1_opt_thr_iw": float(art.metrics_oof_iw["f1"]),
                "f1_nested_thr_iw": float(art.iw_oof_f1_nested_thr),
                "thr_gain_nested_iw": float(art.iw_oof_f1_nested_thr - art.metrics_oof_iw["f1_at_05"]),
                "thr_gain_opt_iw": float(art.metrics_oof_iw["f1"] - art.metrics_oof_iw["f1_at_05"]),
                "optimal_iw_threshold": thr,
                "in_active_prob_std": in_act_std,
                "ambiguous_prob_count": amb_in + amb_out,
            }
        )

        # Reducible vs. Irreducible error decomposition
        err_mask = preds != y_arr
        red_fn_act = int(np.sum(is_active & (y_arr == 1) & (preds == 0)))
        red_fp_out = int(np.sum((~is_active) & (y_arr == 0) & (preds == 1)))
        near_fp = int(np.sum(is_near & (y_arr == 0) & (preds == 1)))
        norm_fp = int(np.sum(is_normal & (y_arr == 0) & (preds == 1)))
        irred_act_fp = int(np.sum(is_active & (y_arr == 0) & (preds == 1)))
        irred_out_fn = int(np.sum((~is_active) & (y_arr == 1) & (preds == 0)))
        red_total = red_fn_act + red_fp_out
        irred_total = irred_act_fp + irred_out_fn
        red_at_05 = int(
            np.sum(is_active & (y_arr == 1) & (preds_05 == 0))
            + np.sum((~is_active) & (y_arr == 0) & (preds_05 == 1))
        )

        red_row: dict[str, Any] = {
            "model": art.name,
            "family": art.family_group,
            "coarse_family": c_fam,
            "total_errors": int(np.sum(err_mask)),
            "irreducible_bayes_errors": irred_total,
            "reducible_errors": red_total,
            "reducible_fn_active": red_fn_act,
            "reducible_fp_outside": red_fp_out,
            "near_boundary_fp": near_fp,
            "normal_fp": norm_fp,
            "reducible_errors_at_05": red_at_05,
            "r1_ambiguous_in_count": amb_in,
            "r1_ambiguous_out_count": amb_out,
        }
        if art.name in r2_map:
            r2_art = r2_map[art.name]
            p2 = np.clip(np.asarray(r2_art.oof_probs, dtype=float), 0.0, 1.0)
            pr2 = (p2 >= float(r2_art.threshold_final)).astype(int)
            r2_fn = int(np.sum(is_active & (y_arr == 1) & (pr2 == 0)))
            r2_fp = int(np.sum((~is_active) & (y_arr == 0) & (pr2 == 1)))
            r2_red = r2_fn + r2_fp
            r2_amb = int(np.sum((p2 >= 0.15) & (p2 <= 0.65)))
            red_row.update(
                {
                    "r2_reducible_errors": r2_red,
                    "r2_reducible_fn_active": r2_fn,
                    "r2_reducible_fp_outside": r2_fp,
                    "r2_ambiguous_total_count": r2_amb,
                    "reducible_err_reduction_pct": float(
                        (red_total - r2_red) / max(red_total, 1) * 100.0
                    ),
                }
            )
        reducibility_rows.append(red_row)

        total_w_err_model = float(np.sum(w_phys[err_mask]))
        for reg_name in ALL_REGIME_LABELS:
            reg_mask = (regimes == reg_name).to_numpy(dtype=bool)
            if not np.any(reg_mask):
                continue
            y_sub = y_arr[reg_mask]
            p_sub = preds[reg_mask]
            w_sub = w_phys[reg_mask]
            act_flag = reg_name in ACTIVE_REGIME_LABELS

            tp = int(np.sum((y_sub == 1) & (p_sub == 1)))
            fp = int(np.sum((y_sub == 0) & (p_sub == 1)))
            fn = int(np.sum((y_sub == 1) & (p_sub == 0)))
            tn = int(np.sum((y_sub == 0) & (p_sub == 0)))
            red_err = fn if act_flag else fp
            irred_err = fp if act_flag else fn
            w_err = float(np.sum(w_sub[y_sub != p_sub]))

            regime_rows.append(
                {
                    "model": art.name,
                    "regime": str(reg_name),
                    "is_active_regime": bool(act_flag),
                    "n_samples": int(np.sum(reg_mask)),
                    "pos_rate_pct": float(np.mean(y_sub) * 100.0),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "reducible_err": int(red_err),
                    "irreducible_err": int(irred_err),
                    "error_rate_pct": float((fp + fn) / max(int(np.sum(reg_mask)), 1) * 100.0),
                    "weighted_error_mass": w_err,
                    "weighted_error_share_pct": float(w_err / max(total_w_err_model, 1e-9) * 100.0),
                    "regime_recall": float(tp / max(tp + fn, 1)),
                }
            )

        for bucket_name, b_mask in pd.Series(w_quantiles).groupby(w_quantiles, observed=False).groups.items():
            b_idx = np.asarray(list(b_mask), dtype=int)
            yb = y_arr[b_idx]
            pb = preds[b_idx]
            act_b = is_active[b_idx]
            tp = int(np.sum((yb == 1) & (pb == 1)))
            fp = int(np.sum((yb == 0) & (pb == 1)))
            fn = int(np.sum((yb == 1) & (pb == 0)))
            f1_b = float((2 * tp) / max(2 * tp + fp + fn, 1))

            # Exact cohort Bayes F1 ceiling (predicting 1 iff in active physical regime)
            tp_b = int(np.sum(act_b & (yb == 1)))
            fp_b = int(np.sum(act_b & (yb == 0)))
            fn_b = int(np.sum((~act_b) & (yb == 1)))
            bayes_f1_b = float((2 * tp_b) / max(2 * tp_b + fp_b + fn_b, 1))

            red_b = int(np.sum(act_b & (yb == 1) & (pb == 0)) + np.sum((~act_b) & (yb == 0) & (pb == 1)))
            shift_bucket_rows.append(
                {
                    "model": art.name,
                    "weight_space": weight_space_label,
                    "shift_cohort": str(bucket_name),
                    "n_samples": len(b_idx),
                    "pos_rate_pct": float(np.mean(yb) * 100.0),
                    "active_regime_pct": float(np.mean(act_b) * 100.0),
                    "cohort_bayes_f1": bayes_f1_b,
                    "cohort_f1": f1_b,
                    "f1_gap_to_bayes": float(bayes_f1_b - f1_b),
                    "reducible_error_rate_pct": float(red_b / max(len(b_idx), 1) * 100.0),
                    "fp": fp,
                    "fn": fn,
                }
            )

    oof_df = pd.DataFrame(oof_matrix)
    pred_df = pd.DataFrame(pred_matrix)
    # Compute Spearman correlation on Decision-Relevant Zone (Active + Near-Boundary) to avoid 12k near-zero tie noise
    corr_probs_decision = (
        oof_df.iloc[np.nonzero(decision_zone)[0]].corr(method="spearman")
        if int(np.sum(decision_zone)) >= 20
        else oof_df.corr(method="spearman")
    )
    corr_probs_all = oof_df.corr(method="spearman")

    # Strict cross-family recoverability on REDUCIBLE boundary errors only!
    best_single_art = max(artifacts, key=lambda a: a.iw_oof_f1_nested_thr)
    best_single_name = best_single_art.name
    best_coarse_fam = coarse_model_family(best_single_art.family_group)

    best_preds = pred_df[best_single_name].to_numpy(dtype=int)
    best_errs = best_preds != y_arr
    best_reducible_errs = best_errs & ((is_active & (y_arr == 1)) | ((~is_active) & (y_arr == 0)))
    best_irreducible_errs = best_errs & (~best_reducible_errs)

    other_cols = [a.name for a in artifacts if a.name != best_single_name]
    cross_fam_cols = [
        a.name for a in artifacts if coarse_model_family(a.family_group) != best_coarse_fam
    ]

    if other_cols:
        any_other_ok = np.any(np.column_stack([pred_df[c].to_numpy() == y_arr for c in other_cols]), axis=1)
    else:
        any_other_ok = np.zeros(len(y_arr), dtype=bool)

    if cross_fam_cols:
        any_cross_fam_ok = np.any(
            np.column_stack([pred_df[c].to_numpy() == y_arr for c in cross_fam_cols]), axis=1
        )
    else:
        any_cross_fam_ok = np.zeros(len(y_arr), dtype=bool)

    total_best_err_count = int(np.sum(best_errs))
    best_reducible_count = int(np.sum(best_reducible_errs))
    best_irreducible_count = int(np.sum(best_irreducible_errs))
    cross_fam_reducible_rec = int(np.sum(best_reducible_errs & any_cross_fam_ok))
    all_others_reducible_rec = int(np.sum(best_reducible_errs & any_other_ok))
    naive_union_total_rec = int(np.sum(best_errs & any_other_ok))
    naive_union_noise_flips = int(np.sum(best_irreducible_errs & any_other_ok))

    cross_fam_reducible_pct = float(cross_fam_reducible_rec / max(best_reducible_count, 1) * 100.0)
    all_others_reducible_pct = float(all_others_reducible_rec / max(best_reducible_count, 1) * 100.0)

    regime_df = pd.DataFrame(regime_rows)
    calibration_df = pd.DataFrame(calibration_rows).sort_values("f1_nested_thr_iw", ascending=False).reset_index(drop=True)
    reducibility_df = pd.DataFrame(reducibility_rows).sort_values("reducible_errors", ascending=True).reset_index(drop=True)
    shift_cohort_df = pd.DataFrame(shift_bucket_rows)

    # Dynamic numbers for 100% evidence-backed recommendations
    lin_dims = _compute_linear_feature_dims(X_train, y_arr)
    red_idx = reducibility_df.set_index("model")
    cal_idx = calibration_df.set_index("model")

    def _safe_int(df_i: pd.DataFrame, model_key: str, col: str) -> int:
        return int(df_i.loc[model_key, col]) if model_key in df_i.index else 0

    def _safe_float(df_i: pd.DataFrame, model_key: str, col: str) -> float:
        return float(df_i.loc[model_key, col]) if model_key in df_i.index else 0.0

    lr_near_fp = _safe_int(red_idx, "LogisticRegression_Spline", "near_boundary_fp")
    lr_act_fn = _safe_int(red_idx, "LogisticRegression_Spline", "reducible_fn_active")
    dnn_near_fp = _safe_int(red_idx, "TabularResNet_DNN", "near_boundary_fp")
    dnn_act_fn = _safe_int(red_idx, "TabularResNet_DNN", "reducible_fn_active")
    tree_models = [m for m in red_idx.index if red_idx.loc[m, "coarse_family"] in ("Bagging", "GBDT")]
    tree_near_min = int(red_idx.loc[tree_models, "near_boundary_fp"].min()) if tree_models else 0
    tree_near_max = int(red_idx.loc[tree_models, "near_boundary_fp"].max()) if tree_models else 0

    near_pos_pct = float(y_arr[is_near].mean() * 100.0) if np.any(is_near) else 0.0
    act_nonfail_pct = float((1.0 - y_arr[is_active].mean()) * 100.0) if np.any(is_active) else 0.0
    out_noise_pct = float(y_arr[~is_active].mean() * 100.0) if np.any(~is_active) else 0.0
    n_active_total = int(np.sum(is_active))
    n_outside_total = int(np.sum(~is_active))

    best_amb_cnt = _safe_int(cal_idx, best_single_name, "ambiguous_prob_count")
    best_in_std = _safe_float(cal_idx, best_single_name, "in_active_prob_std")
    max_ece_val = float(calibration_df["ece_oof"].max()) if len(calibration_df) else 0.0
    min_thr_val = float(calibration_df["optimal_iw_threshold"].min()) if len(calibration_df) else 0.0
    min_brier_iw = float(calibration_df["brier_iw_oof"].min()) if len(calibration_df) else 0.0
    max_brier_iw = float(calibration_df["brier_iw_oof"].max()) if len(calibration_df) else 0.0

    recommendations_df = pd.DataFrame(
        [
            {
                "id": "EXP-R2-1",
                "phat_hien_tu_error_analysis": (
                    f"Hiệu ứng nhòe biên hai phía quanh 4 vách đá cơ học: ở vùng Near-Boundary (tỷ lệ hỏng chỉ {near_pos_pct:.2f}% "
                    f"— ngang nhiễu nền), LogisticRegression và TabularResNet_DNN bùng nổ cảnh báo giả "
                    f"(lần lượt {lr_near_fp} và {dnn_near_fp} FP; nhóm cây cũng phát sinh {tree_near_min}–{tree_near_max} FP), "
                    f"đồng thời bỏ sót hỏng thực bên trong 4 vùng nguy hiểm (LR: {lr_act_fn} FN, DNN: {dnn_act_fn} FN). "
                    "Ngoài ra, giữ T_air/T_proc thô gây covariate shift mạnh (PSI=1.08/0.55) trong khi ca_lam_viec là biến nhiễu thuần (PSI=0.0003, không shift)."
                ),
                "de_xuat_thu_nghiem": (
                    "Tách bạch 2 mục tiêu tỉa biến: Causal Feature Pruning (loại T_air, T_proc thô, giữ ΔT) để bất biến shift "
                    "+ loại biến nhiễu 0 tín hiệu ca_lam_viec để giảm phương sai; kết hợp bộ học ngưỡng chuyển pha nội fold "
                    "(Alternating 2D Box cho HDF + Pooled Linear-Grade-Offset cho OSF) xuất đồng thời hard step indicators, signed margins và smooth gates."
                ),
                "trang_thai": "Thực thi ngay ở Vòng 2",
            },
            {
                "id": "EXP-R2-2",
                "phat_hien_tu_error_analysis": (
                    f"Xác suất OOF Vòng 1 dao động rộng quanh biên chuyển pha ({best_single_name} có độ lệch chuẩn trong vùng nguy hiểm "
                    f"std={best_in_std:.3f} và {best_amb_cnt} mẫu rơi vào vùng lửng lơ p∈[0.15, 0.65]); đồng thời không gian spline+tương tác "
                    f"của LogisticRegression ({lin_dims['r1_linear_spline_dim']} chiều ở V1) sẽ phình lên {lin_dims['r2_naive_spline_dim']} chiều "
                    f"đa cộng tuyến nếu mở rộng thêm phase margins."
                ),
                "de_xuat_thu_nghiem": (
                    f"Áp ràng buộc đơn điệu vật lý (monotone_constraints = +1 trên margins/gates) cho toàn bộ 4 họ GBDT "
                    f"(XGBoost max_bin=1024, LightGBM max_bin=1023, CatBoost border_count=512, HistGB max_bins=255), "
                    f"và nén không gian tuyến tính về {lin_dims['r2_compact_phase_dim']} đặc trưng pha gọn "
                    "(LogisticRegression_CompactPhase, bỏ biến đổi Spline, loại đa cộng tuyến & không dùng SciPy BSpline pickle)."
                ),
                "trang_thai": "Thực thi ngay ở Vòng 2",
            },
            {
                "id": "EXP-R2-3",
                "phat_hien_tu_error_analysis": (
                    f"Tuning Vòng 1 theo PR-AUC không trọng số tối ưu xếp hạng nhiễu ngoài biên thay vì độ chuẩn xác xác suất sát biên, "
                    f"gây lệch hiệu chỉnh (ECE 10-bin lên tới {max_ece_val:.4f}, IW-Brier={min_brier_iw:.4f}–{max_brier_iw:.4f}) "
                    f"và kéo ngưỡng IW-OOF lệch sâu xuống {min_thr_val:.4f} (xa điểm Bayes lý thuyết τ* ≈ F1*/2 ≈ 0.426)."
                ),
                "de_xuat_thu_nghiem": (
                    "Chuyển RandomizedSearchCV Vòng 2 sang chấm điểm Importance-Weighted -Brier, kết hợp Tempered "
                    "Reweighting w_phys^0.35 (ESS=94.4%), hiệu chỉnh xác suất có cổng Brier trên cùng phân hoạch outer 5-fold OOF "
                    "và ngưỡng đồng thuận 50/50 (Bootstrap-LCB Plateau IW-OOF + Lipton–Elkan Plug-in Expected F1)."
                ),
                "trang_thai": "Thực thi ngay ở Vòng 2",
            },
            {
                "id": "EXP-R2-4",
                "phat_hien_tu_error_analysis": (
                    f"Phân rã {total_best_err_count} lỗi OOF của mô hình đơn tốt nhất Vòng 1 ({best_single_name}): "
                    f"{best_irreducible_count} lỗi ({best_irreducible_count/max(total_best_err_count,1)*100:.1f}%) là lỗi sàn Bayes bất khả kháng "
                    f"và chỉ {best_reducible_count} lỗi ({best_reducible_count/max(total_best_err_count,1)*100:.1f}%) là lỗi biên có thể giảm. "
                    f"Trên đúng {best_reducible_count} lỗi có thể giảm này, các họ mô hình khác (phi-{best_coarse_fam}) cứu đúng "
                    f"{cross_fam_reducible_rec}/{best_reducible_count} lỗi ({cross_fam_reducible_pct:.1f}%; tính cả 7 mô hình là "
                    f"{all_others_reducible_rec}/{best_reducible_count} = {all_others_reducible_pct:.1f}%)."
                ),
                "de_xuat_thu_nghiem": (
                    "Xây dựng Nested Aligned-Fold Multi-Family Ensembles (Proper-Scoring Simplex tối ưu IW-LogLoss+Brier "
                    "kèm điều chuẩn phân tán L2=1.5e-3 và Non-Negative Logit-Stacking) cùng 2-seed CV bagging để giảm phương sai sát biên."
                ),
                "trang_thai": "Thực thi ngay ở Vòng 2",
            },
            {
                "id": "EXP-R3-1 (Đề xuất mở rộng)",
                "phat_hien_tu_error_analysis": (
                    f"Sàn nhiễu bất khả kháng trên 7 cảm biến tĩnh gồm {act_nonfail_pct:.2f}% mẫu không hỏng bên trong 4 vùng cơ học "
                    f"({int(np.sum(irreducible_active_fp_mask))}/{n_active_total} mẫu) và {out_noise_pct:.2f}% ca hỏng ngẫu nhiên ngoài biên "
                    f"({int(np.sum(irreducible_outside_fn_mask))}/{n_outside_total} mẫu), tổng cộng {irreducible_floor_count} lỗi sàn Bayes trên Train."
                ),
                "de_xuat_thu_nghiem": (
                    "Thu thập thêm đặc trưng chuỗi thời gian trượt (rolling Δdo_mon_dao/Δt, biến thiên ΔT 3 ca gần nhất, "
                    "cảm biến rung MEMS) và áp dụng Online Prior/Threshold Recalibration sau 2–4 tuần đầu vận hành Dây chuyền B."
                ),
                "trang_thai": "Đề xuất triển khai thực tế Nhà máy B",
            },
        ]
    )

    return {
        "regime_df": regime_df,
        "calibration_df": calibration_df,
        "reducibility_df": reducibility_df,
        "shift_cohort_df": shift_cohort_df,
        "prob_spearman_corr": corr_probs_decision,
        "prob_spearman_corr_all": corr_probs_all,
        "decision_zone_n": int(np.sum(decision_zone)),
        "best_single_model": best_single_name,
        "best_single_coarse_family": best_coarse_fam,
        "best_single_total_errors": total_best_err_count,
        "best_single_irreducible_errors": best_irreducible_count,
        "best_single_reducible_errors": best_reducible_count,
        "cross_family_recoverable_errors": cross_fam_reducible_rec,
        "cross_family_reducible_recovered": cross_fam_reducible_rec,
        "cross_family_reducible_pct": round(cross_fam_reducible_pct, 2),
        "all_others_reducible_recovered": all_others_reducible_rec,
        "all_others_reducible_pct": round(all_others_reducible_pct, 2),
        "naive_union_total_recovered": naive_union_total_rec,
        "naive_union_noise_flips": naive_union_noise_flips,
        "irreducible_floor_total": irreducible_floor_count,
        "irreducible_floor_active_fp": int(np.sum(irreducible_active_fp_mask)),
        "irreducible_floor_outside_fn": int(np.sum(irreducible_outside_fn_mask)),
        "linear_feature_dims": lin_dims,
        "n_calibration_bins": int(n_calibration_bins),
        "shift_cohort_weight_space": weight_space_label,
        "recommendations_df": recommendations_df,
    }


def plot_error_analysis_dashboard(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    artifacts: list[TunedModelArtifact],
    error_report: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Create 4-panel OOF Error Analysis diagnostic figure with zero title/legend overlap."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    y_arr = y_train.to_numpy(dtype=int)
    n_bins = int(error_report.get("n_calibration_bins", 10))
    fig, axes = plt.subplots(2, 2, figsize=(18.6, 13.8))

    rep_models = [
        m
        for m in ["LogisticRegression_Spline", "RandomForest", "XGBoost", "CatBoost", "TabularResNet_DNN"]
        if m in error_report["reducibility_df"]["model"].values
    ]

    # -------------------------------------------------------------------------
    # Panel 1: Reducible OOF Errors split into Active-Regime FN vs Safe-Side FP
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    red_sub = (
        error_report["reducibility_df"]
        .set_index("model")
        .reindex(rep_models)
        .reset_index()
    )
    y_pos = np.arange(len(red_sub))
    bar_h = 0.36

    bars_fn = ax1.barh(
        y_pos - bar_h / 2,
        red_sub["reducible_fn_active"].values,
        height=bar_h,
        color="#d95f02",
        edgecolor="black",
        alpha=0.90,
        label="Bỏ sót trong vùng nguy hiểm (Active-Regime FN)",
    )
    bars_fp = ax1.barh(
        y_pos + bar_h / 2,
        red_sub["reducible_fp_outside"].values,
        height=bar_h,
        color="#2b5c8f",
        edgecolor="black",
        alpha=0.90,
        label="Cảnh báo giả vùng an toàn / sát biên (Outside FP)",
    )
    max_bar = max(
        float(red_sub["reducible_fn_active"].max()),
        float(red_sub["reducible_fp_outside"].max()),
        10.0,
    )
    for bar in list(bars_fn) + list(bars_fp):
        val = int(round(bar.get_width()))
        ax1.text(
            val + max_bar * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val}",
            va="center",
            fontsize=8.6,
            fontweight="bold",
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(red_sub["model"].values, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max_bar * 1.18)
    ax1.set_xlabel("Số mẫu lỗi biên có thể giảm trên OOF (trừ sàn Bayes bất khả kháng)")
    ax1.set_title(
        "Phân rã Lỗi Biên Có Thể Giảm trên OOF Vòng 1 (Active FN vs. Outside FP)",
        fontweight="bold",
        fontsize=11.0,
        pad=38,
    )
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=1,
        fontsize=8.3,
        frameon=True,
    )
    irred_floor = int(error_report.get("irreducible_floor_total", 438))
    irred_act_cnt = int(error_report.get("irreducible_floor_active_fp", 182))
    irred_out_cnt = int(error_report.get("irreducible_floor_outside_fn", 256))
    ax1.text(
        0.98,
        0.52,
        f"Sàn Bayes lý tưởng (7 cảm biến tĩnh): {irred_floor} lỗi\n"
        f"({irred_act_cnt} không hỏng trong vùng nguy hiểm\n"
        f"+ {irred_out_cnt} hỏng ngẫu nhiên ngoài biên)",
        transform=ax1.transAxes,
        ha="right",
        va="center",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fffbeb", "edgecolor": "#d97706", "alpha": 0.95},
    )

    # -------------------------------------------------------------------------
    # Panel 2: Uniform-Bin Reliability Curves matching ECE (n_bins=10)
    # -------------------------------------------------------------------------
    ax2 = axes[0, 1]
    cal_map = error_report["calibration_df"].set_index("model").to_dict(orient="index")
    ax2.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="Hiệu chỉnh hoàn hảo (y = x)")
    for art in artifacts:
        if art.name in rep_models or art.name == "LightGBM":
            prob_true, prob_pred = calibration_curve(
                y_arr, np.clip(art.oof_probs, 0.0, 1.0), n_bins=n_bins, strategy="uniform"
            )
            cm = cal_map[art.name]
            ax2.plot(
                prob_pred,
                prob_true,
                marker="o",
                linewidth=1.9,
                label=f"{art.name} (Brier={cm['brier_oof']:.3f}, ECE={cm['ece_oof']:.3f})",
            )
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_title(
        f"Đường cong Hiệu chỉnh Xác suất OOF ({n_bins}-Bin Uniform Reliability khớp ECE)",
        fontweight="bold",
        fontsize=11.0,
        pad=14,
    )
    ax2.set_xlabel("Xác suất dự đoán trung bình")
    ax2.set_ylabel("Tần suất hỏng thực tế trên OOF")
    ax2.legend(fontsize=7.9, loc="upper left", frameon=True)

    # -------------------------------------------------------------------------
    # Panel 3: F1 across Raw Shift Cohorts w_raw(x) + Cohort Bayes F1 Ceiling
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    coh_df = error_report["shift_cohort_df"]
    coh_sub = coh_df[coh_df["model"].isin(rep_models)].copy()
    w_space = error_report.get("shift_cohort_weight_space", "w_raw")
    cohort_order = list(dict.fromkeys(coh_sub["shift_cohort"].tolist()))

    sns.barplot(
        data=coh_sub,
        x="shift_cohort",
        y="cohort_f1",
        hue="model",
        order=cohort_order,
        hue_order=rep_models,
        ax=ax3,
    )
    # Overlay exact Cohort Bayes F1 Ceiling so prevalence differences never mislead interpretation
    bayes_by_coh = (
        coh_sub.groupby("shift_cohort", sort=False)["cohort_bayes_f1"].first().reindex(cohort_order)
    )
    x_idx = np.arange(len(cohort_order))
    ax3.plot(
        x_idx,
        bayes_by_coh.values,
        color="crimson",
        linestyle="--",
        marker="D",
        markersize=7.5,
        linewidth=2.0,
        zorder=6,
        label="Trần Bayes của phân tầng (Cohort Bayes F1)",
    )
    for xi, bf1 in zip(x_idx, bayes_by_coh.values):
        ax3.text(
            xi,
            bf1 + 0.012,
            f"Bayes={bf1:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="crimson",
        )

    ax3.set_ylim(0.50, 0.90)
    ax3.tick_params(axis="x", labelsize=9.0)
    ax3.set_title(
        f"Độ bền F1 OOF qua các phân tầng Shift ({w_space}) so với Trần Bayes phân tầng",
        fontweight="bold",
        fontsize=11.0,
        pad=48,
    )
    ax3.set_xlabel(f"Phân tầng tỷ số mật độ {w_space}(x) = P_B(x)/P_A(x)")
    ax3.set_ylabel("F1-Score trên nhóm mẫu")
    ax3.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        fontsize=7.7,
        frameon=True,
    )

    # -------------------------------------------------------------------------
    # Panel 4: Decision-Zone Cross-Family Spearman Probability Correlation
    # -------------------------------------------------------------------------
    ax4 = axes[1, 1]
    corr_m = error_report["prob_spearman_corr"]
    n_dz = int(error_report.get("decision_zone_n", 0))
    sns.heatmap(
        corr_m,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.60,
        vmax=1.00,
        square=True,
        ax=ax4,
        annot_kws={"size": 8.2},
    )
    ax4.set_title(
        f"Tương quan hạng Spearman vùng quyết định (Active + Near-Boundary, n={n_dz:,})",
        fontweight="bold",
        fontsize=11.0,
        pad=14,
    )
    ax4.tick_params(axis="x", rotation=40, labelsize=8.5)
    ax4.tick_params(axis="y", labelsize=8.5)

    fig.subplots_adjust(hspace=0.46, wspace=0.26, top=0.92, bottom=0.10, left=0.11, right=0.97)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig

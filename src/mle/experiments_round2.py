"""Round-2 F1-Maximization Experiments: Monotone GBDTs, Phase Gates, Aligned Calibration, & Clean Ensembling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from mle import SEED
from mle.features import (
    evaluate_nested_oof_threshold,
    find_bootstrap_f1_threshold,
    find_optimal_f1_threshold,
    make_logistic_regression,
)
from mle.shift import (
    calibrate_threshold_under_shift,
    compute_tempered_weights,
)
from mle.tuning import (
    TunedModelArtifact,
    compute_binary_metrics,
    make_aligned_oof_splits,
    tune_and_cross_validate_model,
)


@dataclass
class OOFProbabilityCalibrator:
    """Persistable 5-fold Platt (log-odds) + optional Isotonic monotonic probability calibrator."""

    platt_models: list[Any]
    iso_models: list[IsotonicRegression] | None = None
    platt_weight: float = 0.55
    eps: float = 1e-6

    def transform_probs(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply averaged 5-fold Platt (+ optional Isotonic) calibration to raw probabilities on unseen data."""
        p_clip = np.clip(np.asarray(raw_probs, dtype=float), self.eps, 1.0 - self.eps)
        p_logits = logit(p_clip).reshape(-1, 1)
        n_folds = len(self.platt_models)
        preds = np.zeros((n_folds, len(p_clip)), dtype=float)
        w_p = float(self.platt_weight)
        w_i = 1.0 - w_p

        if self.iso_models is None or w_i <= 1e-9:
            for idx, platt in enumerate(self.platt_models):
                preds[idx] = platt.predict_proba(p_logits)[:, 1]
        else:
            for idx, (platt, iso) in enumerate(zip(self.platt_models, self.iso_models)):
                preds[idx] = w_p * platt.predict_proba(p_logits)[:, 1] + w_i * iso.predict(p_clip)
        return np.clip(preds.mean(axis=0), self.eps, 1.0 - self.eps)


@dataclass
class SimplexEnsemblePredictor:
    """Persistable convex-combination probability blender across multiple model families."""

    model_names: list[str]
    weights: np.ndarray

    def predict_from_base_probs(self, base_probs_map: dict[str, np.ndarray]) -> np.ndarray:
        mat = np.column_stack([base_probs_map[m] for m in self.model_names])
        w = np.asarray(self.weights, dtype=float)
        w = w / max(float(np.sum(w)), 1e-9)
        return np.clip(mat @ w, 1e-6, 1.0 - 1e-6)


@dataclass
class LogitStackEnsemblePredictor:
    """Persistable 5-fold non-negative log-odds meta-stacker across multiple model families."""

    model_names: list[str]
    fold_coefs: np.ndarray  # shape (n_folds, n_models)
    fold_biases: np.ndarray  # shape (n_folds,)
    eps: float = 1e-6

    def predict_from_base_probs(self, base_probs_map: dict[str, np.ndarray]) -> np.ndarray:
        mat = np.column_stack([base_probs_map[m] for m in self.model_names])
        L = logit(np.clip(mat, self.eps, 1.0 - self.eps))
        fold_preds = np.zeros((len(self.fold_biases), len(L)), dtype=float)
        for idx in range(len(self.fold_biases)):
            fold_preds[idx] = expit(L @ self.fold_coefs[idx] + self.fold_biases[idx])
        return np.clip(fold_preds.mean(axis=0), self.eps, 1.0 - self.eps)


def calibrate_oof_and_test_probabilities(
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    test_probs_unlabeled: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 5,
    platt_weight: float = 0.55,
    cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    return_calibrator: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, OOFProbabilityCalibrator]:
    """Perform leak-free aligned-fold Platt (log-odds) + optional Isotonic probability calibration."""
    y_arr = np.asarray(y_train, dtype=int)
    eps = 1e-6
    oof_clip = np.clip(oof_probs, eps, 1.0 - eps)
    test_clip = np.clip(test_probs_unlabeled, eps, 1.0 - eps)

    oof_logits = logit(oof_clip).reshape(-1, 1)
    test_logits = logit(test_clip).reshape(-1, 1)

    splits = (
        cv_splits
        if cv_splits is not None
        else make_aligned_oof_splits(pd.DataFrame({"p": oof_clip}), y_arr, n_splits=n_splits, random_state=SEED + 101)
    )
    cal_oof = np.zeros(len(y_arr), dtype=float)
    cal_test_folds = np.zeros((len(splits), len(test_clip)), dtype=float)
    platt_models: list[Any] = []
    iso_models: list[IsotonicRegression] = []

    w_p = float(platt_weight)
    w_i = 1.0 - w_p

    for fold_idx, (tr_i, va_i) in enumerate(splits):
        w_tr = sample_weight[tr_i] if sample_weight is not None else None

        platt = make_logistic_regression(reg_strength=1.0, max_iter=1000, random_state=SEED + fold_idx)
        platt.fit(oof_logits[tr_i], y_arr[tr_i], sample_weight=w_tr)
        p_va_platt = platt.predict_proba(oof_logits[va_i])[:, 1]
        p_te_platt = platt.predict_proba(test_logits)[:, 1]
        platt_models.append(platt)

        if w_i > 1e-9:
            iso = IsotonicRegression(y_min=eps, y_max=1.0 - eps, out_of_bounds="clip")
            iso.fit(oof_clip[tr_i], y_arr[tr_i], sample_weight=w_tr)
            p_va_iso = iso.predict(oof_clip[va_i])
            p_te_iso = iso.predict(test_clip)
            iso_models.append(iso)
            cal_oof[va_i] = w_p * p_va_platt + w_i * p_va_iso
            cal_test_folds[fold_idx] = w_p * p_te_platt + w_i * p_te_iso
        else:
            cal_oof[va_i] = p_va_platt
            cal_test_folds[fold_idx] = p_te_platt

    cal_test = cal_test_folds.mean(axis=0)
    if return_calibrator:
        calibrator = OOFProbabilityCalibrator(
            platt_models=platt_models,
            iso_models=iso_models if w_i > 1e-9 else None,
            platt_weight=w_p,
            eps=eps,
        )
        return cal_oof, cal_test, calibrator
    return cal_oof, cal_test


def select_best_calibrated_probabilities(
    y_train: np.ndarray,
    raw_oof: np.ndarray,
    raw_test: np.ndarray,
    iw_weights: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, OOFProbabilityCalibrator | None, str]:
    """Choose among Raw, Aligned Platt-only, and Aligned Platt+Isotonic strictly by IW-OOF Brier score.

    Prevents step-function Isotonic distortion on already well-calibrated monotone GBDTs while
    fixing probability inflation on class-weighted models (RF, ExtraTrees, weighted LR/DNN).
    """
    y_arr = np.asarray(y_train, dtype=int)
    raw_oof_c = np.clip(raw_oof, 1e-6, 1.0 - 1e-6)
    raw_test_c = np.clip(raw_test, 1e-6, 1.0 - 1e-6)

    brier_raw = float(brier_score_loss(y_arr, raw_oof_c, sample_weight=iw_weights))

    platt_oof, platt_test, platt_cal = calibrate_oof_and_test_probabilities(
        y_arr, raw_oof_c, raw_test_c, sample_weight=iw_weights, platt_weight=1.0, cv_splits=cv_splits, return_calibrator=True
    )
    brier_platt = float(brier_score_loss(y_arr, platt_oof, sample_weight=iw_weights))

    blend_oof, blend_test, blend_cal = calibrate_oof_and_test_probabilities(
        y_arr, raw_oof_c, raw_test_c, sample_weight=iw_weights, platt_weight=0.55, cv_splits=cv_splits, return_calibrator=True
    )
    brier_blend = float(brier_score_loss(y_arr, blend_oof, sample_weight=iw_weights))

    # Prefer raw unless calibration meaningfully improves IW-Brier (by >= 1e-4)
    best_name = "raw"
    best_brier = brier_raw
    best_oof, best_test, best_cal = raw_oof_c, raw_test_c, None

    if brier_platt < best_brier - 1e-4:
        best_name, best_brier, best_oof, best_test, best_cal = "platt", brier_platt, platt_oof, platt_test, platt_cal
    if brier_blend < best_brier - 1e-4:
        best_name, best_brier, best_oof, best_test, best_cal = "platt_isotonic", brier_blend, blend_oof, blend_test, blend_cal

    return best_oof, best_test, best_cal, best_name


def run_shift_adaptation_ablation(
    specs_by_name: dict[str, dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_unlabeled: pd.DataFrame,
    w_raw: np.ndarray,
    w_phys: np.ndarray,
    fast_mode: bool = False,
    r1_artifacts_by_name: dict[str, TunedModelArtifact] | None = None,
    r2_artifacts_by_name: dict[str, TunedModelArtifact] | None = None,
    oof_cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run controlled Before-vs-After Shift Adaptation ablation across representative model families.

    Reuses exact Round-1 artifacts for Configs 0 & 1 and exact Round-2 artifacts for Config 4
    when supplied so every metric in the ablation table matches the main Round-1/Round-2 tables
    with 100% consistency (zero hyperparameter-budget discrepancy).
    """
    y_arr = y_train.to_numpy(dtype=int)
    splits = oof_cv_splits or make_aligned_oof_splits(X_train, y_arr, n_splits=5, random_state=SEED + 101)
    w_tempered = compute_tempered_weights(w_phys, gamma=0.35)["weights"]
    focus_models = ["LogisticRegression_Spline", "XGBoost", "TabularResNet_DNN"]

    ablation_configs = [
        {
            "key": "cfg0",
            "config_name": "0. Trước xử lý Shift (Raw+Phys, w=1, ngưỡng 0.5)",
            "drop_raw_t": False,
            "regime_margins": False,
            "train_w": None,
            "thr_mode": "default_05",
            "calibrate_prob": False,
        },
        {
            "key": "cfg1",
            "config_name": "1. Chỉ Threshold Calibration trên Train OOF",
            "drop_raw_t": False,
            "regime_margins": False,
            "train_w": None,
            "thr_mode": "unweighted_oof",
            "calibrate_prob": False,
        },
        {
            "key": "cfg2",
            "config_name": "2. Raw-Space Reweighting (w_raw, ESS=41.8%) + IW Thr",
            "drop_raw_t": False,
            "regime_margins": False,
            "train_w": w_raw,
            "thr_mode": "iw_oof",
            "calibrate_prob": True,
        },
        {
            "key": "cfg3",
            "config_name": "3. Bất biến Vật lý (Bỏ T_air/T_proc) + IW Thr",
            "drop_raw_t": True,
            "regime_margins": False,
            "train_w": None,
            "thr_mode": "iw_oof",
            "calibrate_prob": True,
        },
        {
            "key": "cfg4",
            "config_name": "4. Đầy đủ Vòng 2 (Bất biến + w_phys^0.35 + Phase Gates + Monotone + Cal Thr)",
            "drop_raw_t": True,
            "regime_margins": True,
            "train_w": w_tempered,
            "thr_mode": "calibrated_consensus",
            "calibrate_prob": True,
        },
    ]

    rows: list[dict[str, Any]] = []
    locked_payloads: list[dict[str, Any]] = []
    n_iter_cap = 3 if fast_mode else 6

    for m_name in focus_models:
        spec = specs_by_name[m_name]
        r2_name = spec.get("r2_name", m_name)
        display_name = (
            "LogisticRegression (Spline → CompactPhase)"
            if m_name == "LogisticRegression_Spline"
            else m_name
        )
        for cfg in ablation_configs:
            key = cfg["key"]
            reused_art: TunedModelArtifact | None = None
            if key in ("cfg0", "cfg1") and r1_artifacts_by_name and m_name in r1_artifacts_by_name:
                reused_art = r1_artifacts_by_name[m_name]
            elif key == "cfg4" and r2_artifacts_by_name:
                reused_art = r2_artifacts_by_name.get(r2_name) or r2_artifacts_by_name.get(m_name)

            if reused_art is not None:
                oof_p = reused_art.oof_probs
                test_p = reused_art.test_probs_unlabeled
                if key == "cfg0":
                    chosen_thr = 0.5
                elif key == "cfg1":
                    chosen_thr = reused_art.threshold_oof_unw
                else:
                    chosen_thr = reused_art.threshold_final
            else:
                art = tune_and_cross_validate_model(
                    spec=spec,
                    X_train=X_train,
                    y_train=y_train,
                    X_test_unlabeled=X_test_unlabeled,
                    iw_eval_weights=w_phys,
                    train_sample_weights=cfg["train_w"],
                    use_physics_features=True,
                    drop_raw_temperatures=cfg["drop_raw_t"],
                    include_regime_margins=cfg["regime_margins"],
                    drop_noise_categoricals=(key == "cfg4"),
                    enforce_monotone=(key == "cfg4"),
                    tuning_scoring="iw_neg_brier" if key == "cfg4" else "average_precision",
                    oof_cv_splits=splits,
                    stage=cfg["config_name"],
                    n_iter_override=min(int(spec["n_iter"]), n_iter_cap),
                )
                oof_p = art.oof_probs
                test_p = art.test_probs_unlabeled
                if cfg["calibrate_prob"]:
                    oof_p, test_p, _, _ = select_best_calibrated_probabilities(
                        y_arr, oof_p, test_p, iw_weights=w_phys, cv_splits=splits
                    )
                if cfg["thr_mode"] == "default_05":
                    chosen_thr = 0.5
                elif cfg["thr_mode"] == "unweighted_oof":
                    chosen_thr, _ = find_optimal_f1_threshold(y_arr, oof_p, sample_weight=None)
                elif cfg["thr_mode"] == "iw_oof":
                    chosen_thr, _ = find_bootstrap_f1_threshold(y_arr, oof_p, sample_weight=w_phys)
                else:
                    thr_info = calibrate_threshold_under_shift(
                        y_arr, oof_p, w_phys, unlabeled_test_probs=test_p, is_probability_calibrated=True
                    )
                    chosen_thr = thr_info["threshold_recommended"]

            iw_metrics = compute_binary_metrics(y_arr, oof_p, threshold=chosen_thr, sample_weight=w_phys)
            _, iw_nested = evaluate_nested_oof_threshold(y_arr, oof_p, sample_weight=w_phys, cv_splits=splits)
            rows.append(
                {
                    "model": display_name,
                    "shift_config": cfg["config_name"],
                    "chosen_threshold": chosen_thr,
                    "iw_oof_roc_auc": iw_metrics["roc_auc"],
                    "iw_oof_pr_auc": iw_metrics["pr_auc"],
                    "iw_oof_f1": iw_metrics["f1"],
                    "iw_oof_f1_nested_thr": iw_nested,
                    "iw_oof_precision": iw_metrics["precision"],
                    "iw_oof_recall": iw_metrics["recall"],
                }
            )
            locked_payloads.append(
                {
                    "model": display_name,
                    "shift_config": cfg["config_name"],
                    "threshold": chosen_thr,
                    "test_probs_unlabeled": test_p,
                    "iw_oof_f1": iw_metrics["f1"],
                }
            )

    return pd.DataFrame(rows), locked_payloads


def run_round2_models_and_ensemble(
    specs: list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_unlabeled: pd.DataFrame,
    w_phys: np.ndarray,
    reweight_gamma: float = 0.35,
    fast_mode: bool = False,
    oof_cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Execute full Round-2 Physics-Invariant + Monotone + Tempered-Reweighted + Brier-Calibrated models & Ensembles."""
    y_arr = y_train.to_numpy(dtype=int)
    splits = oof_cv_splits or make_aligned_oof_splits(X_train, y_arr, n_splits=5, random_state=SEED + 101)
    w_train_tempered = compute_tempered_weights(w_phys, gamma=reweight_gamma)["weights"]
    n_bag_seeds = 1 if fast_mode else 2

    r2_artifacts: list[TunedModelArtifact] = []
    cal_oof_dict: dict[str, np.ndarray] = {}
    cal_test_dict: dict[str, np.ndarray] = {}

    for spec in specs:
        r2_model_name = spec.get("r2_name", spec["name"])
        print(f"      -> [Round 2] Tuning {r2_model_name} ({spec['family_group']})...")
        art = tune_and_cross_validate_model(
            spec=spec,
            X_train=X_train,
            y_train=y_train,
            X_test_unlabeled=X_test_unlabeled,
            iw_eval_weights=w_phys,
            train_sample_weights=w_train_tempered,
            use_physics_features=True,
            drop_raw_temperatures=True,
            include_regime_margins=True,
            drop_noise_categoricals=True,
            enforce_monotone=True,
            tuning_scoring="iw_neg_brier",
            n_bag_seeds=n_bag_seeds,
            oof_cv_splits=splits,
            stage="Round2_ShiftAdapted",
        )
        art.name = r2_model_name
        cal_oof, cal_test, calibrator, cal_mode = select_best_calibrated_probabilities(
            y_arr,
            art.oof_probs,
            art.test_probs_unlabeled,
            iw_weights=w_phys,
            cv_splits=splits,
        )
        thr_info = calibrate_threshold_under_shift(
            y_arr,
            cal_oof,
            w_phys,
            unlabeled_test_probs=cal_test,
            is_probability_calibrated=True,
        )
        _, oof_f1_nested = evaluate_nested_oof_threshold(y_arr, cal_oof, sample_weight=None, cv_splits=splits)
        _, iw_oof_f1_nested = evaluate_nested_oof_threshold(y_arr, cal_oof, sample_weight=w_phys, cv_splits=splits)

        art.oof_probs = cal_oof
        art.test_probs_unlabeled = cal_test
        art.calibrator = calibrator
        art.threshold_oof_unw = thr_info["threshold_oof_unweighted"]
        art.threshold_iw_oof = thr_info["threshold_iw_oof"]
        art.threshold_plugin_test = thr_info["threshold_plugin_expected_f1"]
        art.threshold_final = thr_info["threshold_recommended"]
        art.oof_f1_nested_thr = oof_f1_nested
        art.iw_oof_f1_nested_thr = iw_oof_f1_nested
        art.metrics_oof_unw = compute_binary_metrics(
            y_arr, cal_oof, threshold=art.threshold_oof_unw, sample_weight=None
        )
        art.metrics_oof_iw = compute_binary_metrics(
            y_arr, cal_oof, threshold=art.threshold_iw_oof, sample_weight=w_phys
        )
        art.extra_metadata["reweight_gamma"] = float(reweight_gamma)
        art.extra_metadata["calibration_selected"] = cal_mode
        print(
            f"         cal={cal_mode:14s} | IW-Brier={art.metrics_oof_iw['brier']:.5f} | "
            f"Nested IW-OOF F1={art.iw_oof_f1_nested_thr:.4f} | thr_final={art.threshold_final:.4f} ({art.fit_seconds:.1f}s)"
        )

        r2_artifacts.append(art)
        cal_oof_dict[art.name] = cal_oof
        cal_test_dict[art.name] = cal_test

    model_names = list(cal_oof_dict.keys())
    P_oof = np.column_stack([cal_oof_dict[m] for m in model_names])
    n_models = len(model_names)

    # 1. Nested Out-of-Fold Proper-Scoring Simplex Ensemble (IW-LogLoss + IW-Brier, NO hardcoded 0.40 or uniform bias!)
    nested_ens_oof = np.zeros(len(y_arr), dtype=float)
    fold_weights = np.zeros((len(splits), n_models), dtype=float)

    def _proper_simplex_loss(raw_u: np.ndarray, P_sub: np.ndarray, y_sub: np.ndarray, w_sub: np.ndarray) -> float:
        ex = np.exp(raw_u - np.max(raw_u))
        alpha = ex / np.sum(ex)
        p_blend = np.clip(P_sub @ alpha , 1e-6, 1.0 - 1e-6)
        w_bce = -float(np.average(y_sub * np.log(p_blend) + (1.0 - y_sub) * np.log(1.0 - p_blend), weights=w_sub))
        w_brier = float(np.average((y_sub - p_blend) ** 2, weights=w_sub))
        # Mild L2 dispersion regularizer prevents single-model collapse when IW-Brier ties within ~1e-4
        tie_reg = 1.5e-3 * float(np.sum((alpha - 1.0 / len(alpha)) ** 2))
        return 0.5 * w_bce + 2.5 * w_brier + tie_reg

    for f_idx, (tr_i, va_i) in enumerate(splits):
        res = minimize(
            _proper_simplex_loss,
            x0=np.zeros(n_models),
            args=(P_oof[tr_i], y_arr[tr_i], w_phys[tr_i]),
            method="BFGS",
            options={"maxiter": 150},
        )
        ex = np.exp(res.x - np.max(res.x))
        alpha_fold = ex / np.sum(ex)
        fold_weights[f_idx] = alpha_fold
        nested_ens_oof[va_i] = P_oof[va_i] @ alpha_fold

    mean_alpha = fold_weights.mean(axis=0)
    mean_alpha = mean_alpha / np.sum(mean_alpha)
    simplex_predictor = SimplexEnsemblePredictor(model_names=model_names, weights=mean_alpha)
    ens_test_probs = simplex_predictor.predict_from_base_probs(cal_test_dict)

    # 2. Nested Out-of-Fold Non-Negative Log-Odds Meta-Stacker (on aligned outer splits)
    nested_stack_oof = np.zeros(len(y_arr), dtype=float)
    L_oof = logit(np.clip(P_oof, 1e-6, 1.0 - 1e-6))
    stack_fold_coefs = np.zeros((len(splits), n_models), dtype=float)
    stack_fold_biases = np.zeros(len(splits), dtype=float)

    def _nonneg_logit_stack_loss(params: np.ndarray, X_l: np.ndarray, y_s: np.ndarray, w_s: np.ndarray) -> float:
        coefs = params[:-1]
        bias = params[-1]
        z = X_l @ coefs + bias
        p = np.clip(expit(z), 1e-6, 1.0 - 1e-6)
        bce = -float(np.average(y_s * np.log(p) + (1.0 - y_s) * np.log(1.0 - p), weights=w_s))
        l2 = 0.005 * float(np.sum(coefs**2))
        return float(bce + l2)

    bounds_stack = [(0.0, 5.0)] * n_models + [(-10.0, 10.0)]
    x0_stack = np.append(np.full(n_models, 1.0 / n_models), 0.0)

    for f_idx, (tr_i, va_i) in enumerate(splits):
        res_st = minimize(
            _nonneg_logit_stack_loss,
            x0=x0_stack,
            args=(L_oof[tr_i], y_arr[tr_i], w_phys[tr_i]),
            method="L-BFGS-B",
            bounds=bounds_stack,
        )
        c_hat, b_hat = res_st.x[:-1], float(res_st.x[-1])
        stack_fold_coefs[f_idx] = c_hat
        stack_fold_biases[f_idx] = b_hat
        nested_stack_oof[va_i] = expit(L_oof[va_i] @ c_hat + b_hat)

    logit_stack_predictor = LogitStackEnsemblePredictor(
        model_names=model_names,
        fold_coefs=stack_fold_coefs,
        fold_biases=stack_fold_biases,
    )
    stack_test_probs = logit_stack_predictor.predict_from_base_probs(cal_test_dict)
    mean_stack_coefs = stack_fold_coefs.mean(axis=0)
    mean_stack_bias = float(stack_fold_biases.mean())

    ensemble_specs = [
        (
            "MultiFamily_Simplex_Ensemble",
            nested_ens_oof,
            ens_test_probs,
            {m: round(float(w), 4) for m, w in zip(model_names, mean_alpha)},
            simplex_predictor,
        ),
        (
            "MultiFamily_LogitStack_Ensemble",
            nested_stack_oof,
            stack_test_probs,
            {
                **{f"coef_{m}": round(float(c), 4) for m, c in zip(model_names, mean_stack_coefs)},
                "intercept": round(mean_stack_bias, 4),
            },
            logit_stack_predictor,
        ),
    ]

    for ens_name, ens_oof, ens_test, ens_params, ens_meta in ensemble_specs:
        thr_info = calibrate_threshold_under_shift(
            y_arr, ens_oof, w_phys, unlabeled_test_probs=ens_test, is_probability_calibrated=True
        )
        _, oof_f1_nested = evaluate_nested_oof_threshold(y_arr, ens_oof, sample_weight=None, cv_splits=splits)
        _, iw_oof_f1_nested = evaluate_nested_oof_threshold(y_arr, ens_oof, sample_weight=w_phys, cv_splits=splits)
        m_unw = compute_binary_metrics(y_arr, ens_oof, threshold=thr_info["threshold_oof_unweighted"], sample_weight=None)
        m_iw = compute_binary_metrics(y_arr, ens_oof, threshold=thr_info["threshold_iw_oof"], sample_weight=w_phys)

        r2_artifacts.append(
            TunedModelArtifact(
                name=ens_name,
                family_group="Cross-Family Ensemble (Linear + Bagging + Monotone GBDT + PyTorch DNN)",
                stage="Round2_Ensemble",
                best_params=ens_params,
                cv_best_pr_auc=float(m_iw["pr_auc"]),
                oof_probs=ens_oof,
                test_probs_unlabeled=ens_test,
                threshold_default=0.5,
                threshold_oof_unw=thr_info["threshold_oof_unweighted"],
                threshold_iw_oof=thr_info["threshold_iw_oof"],
                threshold_plugin_test=thr_info["threshold_plugin_expected_f1"],
                threshold_final=thr_info["threshold_recommended"],
                oof_f1_nested_thr=oof_f1_nested,
                iw_oof_f1_nested_thr=iw_oof_f1_nested,
                metrics_oof_unw=m_unw,
                metrics_oof_iw=m_iw,
                fit_seconds=0.5,
                fold_pipelines=[],
                calibrator=None,
                ensemble_meta=ens_meta,
            )
        )

    weights_df = pd.DataFrame(
        {
            "model": model_names,
            "simplex_weight": mean_alpha,
            "logit_stack_coef": mean_stack_coefs,
        }
    ).sort_values("simplex_weight", ascending=False)

    return {
        "round2_artifacts": r2_artifacts,
        "ensemble_weights_df": weights_df,
    }

"""Hyperparameter tuning (RandomizedSearchCV + StratifiedKFold) and OOF/Test probability extraction."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from mle import SEED
from mle.features import (
    build_feature_preprocessor,
    evaluate_nested_oof_threshold,
    find_bootstrap_f1_threshold,
    find_optimal_f1_threshold,
    get_tree_monotone_constraints,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")


@dataclass
class TunedModelArtifact:
    name: str
    family_group: str
    stage: str
    best_params: dict[str, Any]
    cv_best_pr_auc: float
    oof_probs: np.ndarray
    test_probs_unlabeled: np.ndarray
    threshold_default: float
    threshold_oof_unw: float
    threshold_iw_oof: float
    metrics_oof_unw: dict[str, float]
    metrics_oof_iw: dict[str, float]
    fit_seconds: float
    fold_pipelines: list[Pipeline]
    threshold_plugin_test: float | None = None
    threshold_final: float = 0.5
    iw_oof_f1_nested_thr: float = 0.0
    oof_f1_nested_thr: float = 0.0
    calibrator: Any = None
    ensemble_meta: Any = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute comprehensive threshold-independent and threshold-specific classification metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    preds = (p_arr >= float(threshold)).astype(int)

    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_arr, p_arr, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(y_arr, p_arr, sample_weight=sample_weight)),
        "f1": float(f1_score(y_arr, preds, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(y_arr, preds, sample_weight=sample_weight, zero_division=0)),
        "recall": float(recall_score(y_arr, preds, sample_weight=sample_weight, zero_division=0)),
        "f1_at_05": float(
            f1_score(y_arr, (p_arr >= 0.5).astype(int), sample_weight=sample_weight, zero_division=0)
        ),
        "brier": float(brier_score_loss(y_arr, np.clip(p_arr, 0.0, 1.0), sample_weight=sample_weight)),
    }


def make_aligned_oof_splits(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_splits: int = 5,
    random_state: int = SEED + 101,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic outer OOF StratifiedKFold partition shared across models, calibrators, and ensembles."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(X_train, np.asarray(y_train, dtype=int)))


def _make_iw_neg_brier_scorer(X_train: pd.DataFrame, iw_eval_weights: np.ndarray) -> Any:
    """Importance-weighted negative Brier scorer compatible across scikit-learn 1.4..1.10+ without routing hacks."""
    iw_series = pd.Series(np.asarray(iw_eval_weights, dtype=float), index=X_train.index)

    def _scorer(estimator: Any, X_va: pd.DataFrame, y_va: np.ndarray) -> float:
        probs = np.clip(estimator.predict_proba(X_va)[:, 1], 0.0, 1.0)
        w_va = iw_series.loc[X_va.index].to_numpy(dtype=float)
        return -float(brier_score_loss(y_va, probs, sample_weight=w_va))

    return _scorer


def tune_and_cross_validate_model(
    spec: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test_unlabeled: pd.DataFrame,
    iw_eval_weights: np.ndarray,
    train_sample_weights: np.ndarray | None = None,
    use_physics_features: bool = True,
    drop_raw_temperatures: bool = False,
    include_regime_margins: bool = False,
    drop_noise_categoricals: bool = False,
    enforce_monotone: bool = False,
    tuning_scoring: Literal["average_precision", "iw_neg_brier"] = "average_precision",
    n_bag_seeds: int = 1,
    oof_cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    stage: str = "Round1_Baseline",
    n_splits: int = 5,
    n_iter_override: int | None = None,
) -> TunedModelArtifact:
    """Tune model via RandomizedSearchCV + StratifiedKFold, then collect clean aligned OOF & Test probs.

    - Uses a distinct fold partition (`SEED + 101`) for OOF evaluation vs `RandomizedSearchCV` (`SEED`)
      to eliminate hyperparameter-selection split reuse bias.
    - Supports physics-monotone constraints (`+1` on phase margins/gates) for all GBDT families.
    - Supports importance-weighted `-Brier` scoring in `RandomizedSearchCV` for Round 2 so hyperparameter
      selection optimizes Line B boundary probability accuracy instead of outside-regime noise ranking.
    - Supports multi-seed bagging (`n_bag_seeds >= 2`) inside aligned outer folds to reduce boundary variance.
    """
    t0 = time.perf_counter()
    y_arr = y_train.to_numpy(dtype=int)

    preproc = build_feature_preprocessor(
        family=spec["preproc_family"],
        use_physics_features=use_physics_features,
        drop_raw_temperatures=drop_raw_temperatures,
        include_regime_margins=include_regime_margins,
        drop_noise_categoricals=drop_noise_categoricals,
    )
    est = clone(spec["estimator"])

    monotone_applied = False
    mono_param = spec.get("monotone_param")
    if enforce_monotone and include_regime_margins and mono_param is not None:
        mono_cst = get_tree_monotone_constraints(X_train, y_arr, preproc)
        fmt = spec.get("monotone_format", "list")
        if fmt == "tuple":
            cst_val: Any = tuple(mono_cst)
        elif fmt == "str":
            cst_val = "(" + ",".join(str(v) for v in mono_cst) + ")"
        else:
            cst_val = list(mono_cst)
        est.set_params(**{mono_param: cst_val})
        monotone_applied = True

    base_pipe = Pipeline([("pre", preproc), ("clf", est)])

    skf_tune = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    n_iter = n_iter_override if n_iter_override is not None else int(spec["n_iter"])
    scorer: Any = (
        _make_iw_neg_brier_scorer(X_train, iw_eval_weights)
        if tuning_scoring == "iw_neg_brier"
        else "average_precision"
    )

    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=spec["param_distributions"],
        n_iter=n_iter,
        scoring=scorer,
        cv=skf_tune,
        random_state=SEED,
        n_jobs=int(spec.get("n_jobs_search", 1)),
        refit=False,
        error_score="raise",
    )

    fit_kwargs: dict[str, Any] = {}
    if train_sample_weights is not None:
        fit_kwargs["clf__sample_weight"] = np.asarray(train_sample_weights, dtype=float)

    search.fit(X_train, y_arr, **fit_kwargs)
    best_params: dict[str, Any] = dict(search.best_params_)
    best_cv_score = float(search.best_score_)

    # Collect clean aligned outer OOF probabilities and CV-bagged Test probabilities
    splits = (
        oof_cv_splits
        if oof_cv_splits is not None
        else make_aligned_oof_splits(X_train, y_arr, n_splits=n_splits, random_state=SEED + 101)
    )
    n_seeds = max(int(n_bag_seeds), 1)
    oof_probs = np.zeros(len(y_arr), dtype=float)
    test_probs_folds = np.zeros((len(splits) * n_seeds, len(X_test_unlabeled)), dtype=float)
    fold_pipelines: list[Pipeline] = []

    pipe_idx = 0
    for fold_idx, (tr_i, va_i) in enumerate(splits):
        va_seed_preds = np.zeros((n_seeds, len(va_i)), dtype=float)
        for seed_i in range(n_seeds):
            fold_pipe = clone(base_pipe)
            fold_pipe.set_params(**best_params)
            seed_val = SEED + seed_i * 100 + fold_idx
            if hasattr(fold_pipe.named_steps["clf"], "random_state"):
                fold_pipe.named_steps["clf"].set_params(random_state=seed_val)
            elif hasattr(fold_pipe.named_steps["clf"], "random_seed"):
                fold_pipe.named_steps["clf"].set_params(random_seed=seed_val)

            if train_sample_weights is not None:
                fold_pipe.fit(
                    X_train.iloc[tr_i],
                    y_arr[tr_i],
                    clf__sample_weight=np.asarray(train_sample_weights[tr_i], dtype=float),
                )
            else:
                fold_pipe.fit(X_train.iloc[tr_i], y_arr[tr_i])

            va_seed_preds[seed_i] = fold_pipe.predict_proba(X_train.iloc[va_i])[:, 1]
            test_probs_folds[pipe_idx] = fold_pipe.predict_proba(X_test_unlabeled)[:, 1]
            fold_pipelines.append(fold_pipe)
            pipe_idx += 1

        oof_probs[va_i] = va_seed_preds.mean(axis=0)

    test_probs_mean = test_probs_folds.mean(axis=0)

    t_unw, _ = find_optimal_f1_threshold(y_arr, oof_probs, sample_weight=None)
    t_iw, _ = find_bootstrap_f1_threshold(y_arr, oof_probs, sample_weight=iw_eval_weights)
    _, oof_f1_nested = evaluate_nested_oof_threshold(y_arr, oof_probs, sample_weight=None, cv_splits=splits)
    _, iw_oof_f1_nested = evaluate_nested_oof_threshold(
        y_arr, oof_probs, sample_weight=iw_eval_weights, cv_splits=splits
    )

    metrics_unw = compute_binary_metrics(y_arr, oof_probs, threshold=t_unw, sample_weight=None)
    metrics_iw = compute_binary_metrics(y_arr, oof_probs, threshold=t_iw, sample_weight=iw_eval_weights)

    elapsed = time.perf_counter() - t0
    return TunedModelArtifact(
        name=spec["name"],
        family_group=spec["family_group"],
        stage=stage,
        best_params=best_params,
        cv_best_pr_auc=best_cv_score,
        oof_probs=oof_probs,
        test_probs_unlabeled=test_probs_mean,
        threshold_default=0.5,
        threshold_oof_unw=t_unw,
        threshold_iw_oof=t_iw,
        threshold_plugin_test=None,
        threshold_final=t_iw,
        metrics_oof_unw=metrics_unw,
        metrics_oof_iw=metrics_iw,
        oof_f1_nested_thr=oof_f1_nested,
        iw_oof_f1_nested_thr=iw_oof_f1_nested,
        fit_seconds=elapsed,
        fold_pipelines=fold_pipelines,
        extra_metadata={
            "use_physics_features": use_physics_features,
            "drop_raw_temperatures": drop_raw_temperatures,
            "include_regime_margins": include_regime_margins,
            "drop_noise_categoricals": drop_noise_categoricals,
            "monotone_applied": monotone_applied,
            "tuning_scoring": tuning_scoring,
            "n_bag_seeds": n_seeds,
            "used_train_sample_weights": train_sample_weights is not None,
        },
    )


def summarize_artifacts_oof(artifacts: list[TunedModelArtifact]) -> pd.DataFrame:
    """Build a clean OOF & Importance-Weighted OOF comparison table across tuned models."""
    rows: list[dict[str, Any]] = []
    for art in artifacts:
        rows.append(
            {
                "stage": art.stage,
                "model": art.name,
                "family": art.family_group,
                "oof_roc_auc": art.metrics_oof_unw["roc_auc"],
                "oof_pr_auc": art.metrics_oof_unw["pr_auc"],
                "oof_f1_at_05": art.metrics_oof_unw["f1_at_05"],
                "oof_f1_opt": art.metrics_oof_unw["f1"],
                "oof_f1_nested_thr": art.oof_f1_nested_thr,
                "thr_oof": art.threshold_oof_unw,
                "iw_oof_roc_auc": art.metrics_oof_iw["roc_auc"],
                "iw_oof_pr_auc": art.metrics_oof_iw["pr_auc"],
                "iw_oof_f1_at_05": art.metrics_oof_iw["f1_at_05"],
                "iw_oof_f1_opt": art.metrics_oof_iw["f1"],
                "iw_oof_f1_nested_thr": art.iw_oof_f1_nested_thr,
                "thr_iw_oof": art.threshold_iw_oof,
                "thr_plugin_test": art.threshold_plugin_test if art.threshold_plugin_test is not None else np.nan,
                "thr_final": art.threshold_final,
                "brier_oof": art.metrics_oof_unw["brier"],
                "brier_iw_oof": art.metrics_oof_iw["brier"],
                "fit_sec": round(art.fit_seconds, 1),
            }
        )
    return pd.DataFrame(rows).sort_values("iw_oof_f1_nested_thr", ascending=False).reset_index(drop=True)

"""End-to-end deterministic execution pipeline enforcing strict blind holdout evaluation & artifact persistence."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from mle import SEED, set_global_seed
from mle.artifacts import pack_artifacts_bundle, save_all_model_artifacts
from mle.data import load_datasets
from mle.eda import (
    compute_categorical_comparison,
    compute_descriptive_comparison,
    compute_feature_target_associations,
    plot_cnc_failure_mechanisms,
    plot_correlation_and_mi,
    plot_target_and_categoricals,
    plot_train_vs_test_distributions,
)
from mle.error_analysis import plot_error_analysis_dashboard, run_oof_error_analysis
from mle.experiments_round2 import run_round2_models_and_ensemble, run_shift_adaptation_ablation
from mle.features import compare_imbalance_strategies, evaluate_feature_ablation
from mle.models import get_model_specs
from mle.report_generator import generate_summary_report
from mle.reporting_plots import (
    plot_pipeline_architecture,
    plot_precision_recall_curves_and_leaderboard,
    plot_shift_ablation_comparison,
)
from mle.shift import (
    compute_density_ratio_weights,
    compute_shift_summary_table,
    compute_tempered_weights,
    estimate_leak_free_bayes_f1_ceiling,
    plot_shift_diagnostics,
    run_drift_classifier,
)
from mle.tuning import make_aligned_oof_splits, summarize_artifacts_oof, tune_and_cross_validate_model


def run_all(
    project_root: str | Path = ".",
    fast_mode: bool = False,
    reweight_gamma: float = 0.35,
    save_artifacts: bool = True,
    update_report: bool = True,
    build_notebook: bool = False,
    pack_zip: str | None = None,
) -> dict[str, Any]:
    """Execute Stages 1-7 with zero y_test leakage, save portable model artifacts, and unlock vault once."""
    t_start = time.perf_counter()
    set_global_seed(SEED)
    root = Path(project_root).resolve()
    out_dir = root / "outputs"
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    models_dir = out_dir / "models"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    accel_str = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
    mode_str = "FAST" if fast_mode else "FULL"
    print(f"[1/7] Starting CNC Pipeline (mode={mode_str}, accelerator={accel_str}) & locking HoldoutVault...")
    bundle = load_datasets(root / "dataset")
    assert bundle.vault.is_locked and bundle.vault.access_log == []

    # Shared deterministic outer OOF partition aligned across R1, R2, Calibration, Thresholding, and Ensembles
    oof_splits = make_aligned_oof_splits(bundle.X_train, bundle.y_train, n_splits=5, random_state=SEED + 101)

    # -------------------------------------------------------------------------
    # STAGE 1: CNC Domain Exploration & EDA
    # -------------------------------------------------------------------------
    print("[2/7] Running CNC Domain Exploration & Leak-Free EDA...")
    desc_df = compute_descriptive_comparison(bundle.X_train, bundle.X_test)
    cat_df = compute_categorical_comparison(bundle.X_train, bundle.y_train, bundle.X_test)
    assoc_df = compute_feature_target_associations(bundle.X_train, bundle.y_train)

    desc_df.to_csv(tbl_dir / "01_descriptive_train_vs_test.csv", index=False)
    cat_df.to_csv(tbl_dir / "01_categorical_train_vs_test.csv", index=False)
    assoc_df.to_csv(tbl_dir / "01_feature_target_associations.csv", index=False)

    plt.close(plot_target_and_categoricals(bundle.X_train, bundle.y_train, bundle.X_test, fig_dir / "01_target_and_categoricals.png"))
    plt.close(plot_train_vs_test_distributions(bundle.X_train, bundle.X_test, fig_dir / "02_train_vs_test_distributions.png"))
    plt.close(plot_correlation_and_mi(bundle.X_train, bundle.y_train, fig_dir / "03_correlation_and_mi.png"))
    plt.close(plot_cnc_failure_mechanisms(bundle.X_train, bundle.y_train, bundle.X_test, fig_dir / "04_cnc_failure_mechanisms.png"))

    # -------------------------------------------------------------------------
    # STAGE 2: Leak-Free Preprocessing, Feature Ablation & SMOTE vs class_weight
    # -------------------------------------------------------------------------
    print("[3/7] Evaluating Feature Engineering Ablation & Imbalance Strategies (5-Fold CV)...")
    feat_ablation_df = evaluate_feature_ablation(bundle.X_train, bundle.y_train)
    imb_comparison_df = compare_imbalance_strategies(bundle.X_train, bundle.y_train)
    feat_ablation_df.to_csv(tbl_dir / "02_feature_ablation_cv.csv", index=False)
    imb_comparison_df.to_csv(tbl_dir / "02_imbalance_strategies_cv.csv", index=False)

    # -------------------------------------------------------------------------
    # STAGE 3: Distribution Shift Quantification & Density-Ratio Estimation
    # -------------------------------------------------------------------------
    print("[4/7] Running PSI, KS-Test, OOF Drift Classifier & Density-Ratio Estimation...")
    shift_df = compute_shift_summary_table(bundle.X_train, bundle.X_test)
    drift_raw = run_drift_classifier(bundle.X_train, bundle.X_test, mode="raw")
    drift_phys = run_drift_classifier(bundle.X_train, bundle.X_test, mode="physics_invariant")
    weights_raw = compute_density_ratio_weights(bundle.X_train, bundle.X_test, mode="raw")
    weights_phys = compute_density_ratio_weights(bundle.X_train, bundle.X_test, mode="physics_invariant")
    tempered_info = compute_tempered_weights(weights_phys["weights"], gamma=reweight_gamma)
    bayes_ceiling_info = estimate_leak_free_bayes_f1_ceiling(bundle.X_train, bundle.y_train, bundle.X_test)

    shift_df.to_csv(tbl_dir / "03_psi_ks_shift_table.csv", index=False)
    drift_raw["importance_df"].to_csv(tbl_dir / "03_drift_importance_raw.csv", index=False)
    drift_phys["importance_df"].to_csv(tbl_dir / "03_drift_importance_physics_inv.csv", index=False)
    plt.close(
        plot_shift_diagnostics(
            shift_df, drift_raw, drift_phys, weights_raw, weights_phys, fig_dir / "05_shift_diagnostics.png"
        )
    )

    # -------------------------------------------------------------------------
    # STAGE 4: Round-1 Multi-Family Model Training & RandomizedSearchCV (Before Shift Handling)
    # -------------------------------------------------------------------------
    print("[5/7] Tuning Round-1 Diverse ML Models (8 models across Linear, Bagging, GBDTs, PyTorch DNN)...")
    specs = get_model_specs(fast_mode=fast_mode)
    specs_by_name = {s["name"]: s for s in specs}

    r1_artifacts = []
    for spec in specs:
        print(f"      -> [Round 1] Tuning {spec['name']} ({spec['family_group']})...")
        art = tune_and_cross_validate_model(
            spec=spec,
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_test_unlabeled=bundle.X_test,
            iw_eval_weights=weights_phys["weights"],
            train_sample_weights=None,
            use_physics_features=True,
            drop_raw_temperatures=False,
            include_regime_margins=False,
            drop_noise_categoricals=False,
            enforce_monotone=False,
            tuning_scoring="average_precision",
            n_bag_seeds=1,
            oof_cv_splits=oof_splits,
            stage="Round1_BeforeShift",
        )
        r1_artifacts.append(art)
        print(
            f"         OOF PR-AUC={art.metrics_oof_unw['pr_auc']:.4f} | "
            f"OOF F1={art.metrics_oof_unw['f1']:.4f} | Nested IW-OOF F1={art.iw_oof_f1_nested_thr:.4f} ({art.fit_seconds:.1f}s)"
        )

    r1_oof_df = summarize_artifacts_oof(r1_artifacts)
    r1_oof_df.to_csv(tbl_dir / "04_round1_oof_summary.csv", index=False)
    r1_by_name = {a.name: a for a in r1_artifacts}

    # -------------------------------------------------------------------------
    # STAGE 5: Deep Out-of-Fold Error Analysis & Experiment Recommendations
    # -------------------------------------------------------------------------
    print("[6/7] Extracting Round-1 OOF Error Analysis & Executing Round-2 F1-Maximization Experiments...")
    err_report = run_oof_error_analysis(
        bundle.X_train,
        bundle.y_train,
        r1_artifacts,
        weights_phys["weights"],
        density_weights_raw=weights_raw["weights"],
    )
    err_report["regime_df"].to_csv(tbl_dir / "05_error_analysis_by_regime.csv", index=False)
    err_report["calibration_df"].to_csv(tbl_dir / "05_error_analysis_calibration.csv", index=False)
    err_report["reducibility_df"].to_csv(tbl_dir / "05_error_analysis_reducibility.csv", index=False)
    err_report["shift_cohort_df"].to_csv(tbl_dir / "05_error_analysis_shift_cohorts.csv", index=False)
    err_report["recommendations_df"].to_csv(tbl_dir / "05_experiment_recommendations.csv", index=False)
    plt.close(
        plot_error_analysis_dashboard(
            bundle.X_train, bundle.y_train, r1_artifacts, err_report, fig_dir / "06_error_analysis_dashboard.png"
        )
    )

    # -------------------------------------------------------------------------
    # STAGE 6: Round-2 Full Retraining, Ensembling & Consistent Shift-Adaptation Ablation
    # -------------------------------------------------------------------------
    print(
        f"      -> Running Round-2 Physics-Invariant + Monotone GBDTs + Tempered Reweighting "
        f"(gamma={reweight_gamma}, ESS={tempered_info['ess_ratio']*100:.1f}%) + Phase Gates & Ensembles..."
    )
    r2_res = run_round2_models_and_ensemble(
        specs=specs,
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_test_unlabeled=bundle.X_test,
        w_phys=weights_phys["weights"],
        reweight_gamma=reweight_gamma,
        fast_mode=fast_mode,
        oof_cv_splits=oof_splits,
    )
    r2_artifacts = r2_res["round2_artifacts"]
    r2_oof_df = summarize_artifacts_oof(r2_artifacts)
    r2_oof_df.to_csv(tbl_dir / "06_round2_oof_summary.csv", index=False)
    r2_res["ensemble_weights_df"].to_csv(tbl_dir / "06_ensemble_simplex_weights.csv", index=False)
    r2_by_name = {a.name: a for a in r2_artifacts}

    # Strictly OOF Round-1 -> Round-2 reducible error verification (still zero y_test access!)
    err_report_with_r2 = run_oof_error_analysis(
        bundle.X_train,
        bundle.y_train,
        r1_artifacts,
        weights_phys["weights"],
        density_weights_raw=weights_raw["weights"],
        r2_artifacts=r2_artifacts,
    )
    err_report_with_r2["reducibility_df"].to_csv(tbl_dir / "05_error_analysis_reducibility.csv", index=False)

    print("      -> Running Controlled Shift-Adaptation Ablation Matrix (reusing exact R1/R2 endpoints)...")
    ablation_oof_df, ablation_locked_payloads = run_shift_adaptation_ablation(
        specs_by_name=specs_by_name,
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_test_unlabeled=bundle.X_test,
        w_raw=weights_raw["weights"],
        w_phys=weights_phys["weights"],
        fast_mode=fast_mode,
        r1_artifacts_by_name=r1_by_name,
        r2_artifacts_by_name=r2_by_name,
        oof_cv_splits=oof_splits,
    )
    ablation_oof_df.to_csv(tbl_dir / "06_shift_ablation_iw_oof.csv", index=False)

    # Persist ALL trained models, calibrators, ensembles & shift weights BEFORE unlocking HoldoutVault!
    manifest_info: dict[str, Any] | None = None
    if save_artifacts:
        print(f"      -> Saving portable cross-machine model artifacts to {models_dir}...")
        manifest_info = save_all_model_artifacts(
            artifacts_dir=models_dir,
            round1_artifacts=r1_artifacts,
            round2_artifacts=r2_artifacts,
            weights_raw=weights_raw,
            weights_phys=weights_phys,
            project_root=root,
        )

    # PROVE ZERO LEAKAGE PRIOR TO FINAL HOLDOUT UNLOCKING!
    assert bundle.vault.is_locked, "HoldoutVault must still be locked before Stage 7!"
    assert bundle.vault.access_log == [], f"Unexpected vault access detected: {bundle.vault.access_log}"

    # -------------------------------------------------------------------------
    # STAGE 7: Final Blind Holdout Evaluation (Unlocking HoldoutVault Once)
    # -------------------------------------------------------------------------
    print("[7/7] Unlocking HoldoutVault for Final Blind Test Reporting...")
    bundle.vault.unlock_for_final_reporting()

    # 7.1 Evaluate Shift Adaptation Ablation on Test
    ablation_test_rows = []
    for item in ablation_locked_payloads:
        ev = bundle.vault.evaluate_final(
            item["test_probs_unlabeled"],
            threshold=item["threshold"],
            tag=f"Ablation::{item['model']}::{item['shift_config']}",
        )
        ablation_test_rows.append(
            {
                "model": item["model"],
                "shift_config": item["shift_config"],
                "threshold": item["threshold"],
                "iw_oof_f1": item["iw_oof_f1"],
                "test_f1": ev["f1"],
                "test_pr_auc": ev["pr_auc"],
                "test_roc_auc": ev["roc_auc"],
                "test_precision": ev["precision"],
                "test_recall": ev["recall"],
            }
        )
    ablation_test_df = pd.DataFrame(ablation_test_rows)
    ablation_test_df.to_csv(tbl_dir / "07_shift_ablation_final_test.csv", index=False)
    plt.close(plot_shift_ablation_comparison(ablation_test_df, fig_dir / "07_shift_ablation_test.png"))

    # 7.2 Evaluate Round-1 (Before Shift Handling) on Test
    r1_test_rows = []
    for art in r1_artifacts:
        ev_unw_thr = bundle.vault.evaluate_final(
            art.test_probs_unlabeled,
            threshold=art.threshold_oof_unw,
            tag=f"R1::{art.name}",
        )
        ev_unw_thr["base_name"] = art.name
        ev_unw_thr["family"] = art.family_group
        ev_unw_thr["stage"] = "Round1_BeforeShift"
        ev_unw_thr["iw_oof_f1"] = art.metrics_oof_iw["f1"]
        ev_unw_thr["iw_oof_f1_nested_thr"] = art.iw_oof_f1_nested_thr
        ev_unw_thr["roc_pr_auc"] = ev_unw_thr["pr_auc"]
        r1_test_rows.append(ev_unw_thr)
    r1_test_df = pd.DataFrame(r1_test_rows).sort_values("f1", ascending=False).reset_index(drop=True)
    r1_test_df.to_csv(tbl_dir / "07_round1_final_test.csv", index=False)

    # 7.3 Evaluate Round-2 (After Full Shift Adaptation + Ensembling) on Test
    r2_test_rows = []
    for art in r2_artifacts:
        ev = bundle.vault.evaluate_final(
            art.test_probs_unlabeled,
            threshold=art.threshold_final,
            tag=f"R2::{art.name}",
        )
        ev["base_name"] = art.name
        ev["family"] = art.family_group
        ev["stage"] = art.stage
        ev["iw_oof_f1"] = art.metrics_oof_iw["f1"]
        ev["iw_oof_f1_nested_thr"] = art.iw_oof_f1_nested_thr
        ev["roc_pr_auc"] = ev["pr_auc"]
        r2_test_rows.append(ev)
    r2_test_df = pd.DataFrame(r2_test_rows).sort_values("f1", ascending=False).reset_index(drop=True)
    r2_test_df.to_csv(tbl_dir / "07_round2_final_test_leaderboard.csv", index=False)

    plt.close(
        plot_precision_recall_curves_and_leaderboard(
            r1_test_df,
            r2_test_df,
            r2_artifacts,
            bundle.vault,
            fig_dir / "08_final_pr_curves_and_leaderboard.png",
            bayes_ceiling_f1=bayes_ceiling_info["expected_bayes_f1_line_b"],
        )
    )

    champion_by_iw_oof = max(r2_artifacts, key=lambda a: a.iw_oof_f1_nested_thr)
    champion_test_row = r2_test_df[r2_test_df["base_name"] == champion_by_iw_oof.name].iloc[0].to_dict()
    best_overall_test_row = r2_test_df.iloc[0].to_dict()

    total_sec = time.perf_counter() - t_start
    summary_payload = {
        "pipeline_mode": mode_str,
        "accelerator": accel_str,
        "reweight_gamma": float(reweight_gamma),
        "total_runtime_sec": round(total_sec, 2),
        "train_shape": list(bundle.X_train.shape),
        "test_shape": list(bundle.X_test.shape),
        "train_pos_rate": float(bundle.y_train.mean()),
        "drift_auc_raw": drift_raw["oof_auc"],
        "drift_auc_physics_invariant": drift_phys["oof_auc"],
        "ess_ratio_raw": weights_raw["ess_ratio"],
        "ess_ratio_physics_invariant": weights_phys["ess_ratio"],
        "ess_ratio_tempered_train": tempered_info["ess_ratio"],
        "unclipped_density_ratio_mean_phys": weights_phys["unclipped_mean"],
        "leak_free_bayes_ceiling_line_b": bayes_ceiling_info,
        "error_analysis_best_single_r1": err_report["best_single_model"],
        "error_analysis_irreducible_floor_total": err_report["irreducible_floor_total"],
        "error_analysis_irreducible_floor_active_fp": err_report["irreducible_floor_active_fp"],
        "error_analysis_irreducible_floor_outside_fn": err_report["irreducible_floor_outside_fn"],
        "error_analysis_best_single_total_errors": err_report["best_single_total_errors"],
        "error_analysis_best_single_irreducible_errors": err_report["best_single_irreducible_errors"],
        "error_analysis_best_single_reducible_errors": err_report["best_single_reducible_errors"],
        "error_analysis_cross_family_reducible_recovered": err_report["cross_family_reducible_recovered"],
        "error_analysis_cross_family_reducible_pct": err_report["cross_family_reducible_pct"],
        "error_analysis_all_others_reducible_recovered": err_report["all_others_reducible_recovered"],
        "error_analysis_all_others_reducible_pct": err_report["all_others_reducible_pct"],
        "error_analysis_recoverable_pct": err_report["cross_family_reducible_pct"],
        "error_analysis_r1_vs_r2_reducible_summary": {
            row["model"]: {
                "r1_reducible": int(row["reducible_errors"]),
                "r2_reducible": int(row["r2_reducible_errors"]),
                "reduction_pct": round(float(row["reducible_err_reduction_pct"]), 2),
            }
            for _, row in err_report_with_r2["reducibility_df"].iterrows()
            if "r2_reducible_errors" in row and pd.notna(row["r2_reducible_errors"])
        },
        "selected_champion_by_iw_oof": {
            "name": champion_by_iw_oof.name,
            "iw_oof_f1_nested_thr": champion_by_iw_oof.iw_oof_f1_nested_thr,
            "iw_oof_f1_opt": champion_by_iw_oof.metrics_oof_iw["f1"],
            "test_f1": champion_test_row["f1"],
            "test_pr_auc": champion_test_row["pr_auc"],
            "test_roc_auc": champion_test_row["roc_auc"],
            "threshold": champion_test_row["threshold"],
        },
        "highest_test_leaderboard_entry": best_overall_test_row,
        "r1_best_params": {a.name: a.best_params for a in r1_artifacts},
        "r2_best_params": {a.name: a.best_params for a in r2_artifacts},
        "r2_calibration_modes": {
            a.name: a.extra_metadata.get("calibration_selected", "none") for a in r2_artifacts
        },
        "saved_artifacts_manifest": str((models_dir / "manifest.json").relative_to(root)) if manifest_info else None,
    }

    with open(out_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    plt.close(plot_pipeline_architecture(summary_payload, fig_dir / "00_pipeline_architecture.png"))

    if update_report:
        rep_path = generate_summary_report(root)
        print(f"      -> Synchronized summary report: {rep_path}")

    if build_notebook:
        from mle.build_notebook import create_submission_notebook

        nb_out = create_submission_notebook(root)
        print(f"      -> Built and executed submission notebook: {nb_out}")

    if pack_zip:
        z_out = pack_artifacts_bundle(root, zip_path=pack_zip)
        print(f"      -> Packed portable zip bundle: {z_out} ({z_out.stat().st_size / (1024*1024):.2f} MB)")

    print("\n=== FINAL ROUND-2 LEADERBOARD (LINE B - TEST) ===")
    print(
        r2_test_df[
            ["base_name", "family", "iw_oof_f1_nested_thr", "f1", "pr_auc", "roc_auc", "precision", "recall", "threshold"]
        ].to_string(index=False)
    )
    print(f"\nCompleted {mode_str} pipeline in {total_sec:.1f}s.")
    return summary_payload


def cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run leak-free CNC Predictive Maintenance pipeline with portable model artifact saving."
    )
    parser.add_argument("--mode", choices=["full", "fast"], default="full", help="full (Colab/prod) or fast (local quick run).")
    parser.add_argument("--reweight-gamma", type=float, default=0.35, help="Tempered importance weighting exponent gamma in [0, 1].")
    parser.add_argument(
        "--save-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist all trained model artifacts (.joblib + SHA-256 manifest) into outputs/models/.",
    )
    parser.add_argument(
        "--update-report",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Regenerate bao_cao_tom_tat.md synchronized with outputs/.",
    )
    parser.add_argument(
        "--build-notebook",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rebuild and execute bai_tap_cuoi_khoa_Nhom01.ipynb.",
    )
    parser.add_argument("--pack-zip", type=str, default=None, help="Optional zip path to bundle outputs & saved models.")
    args = parser.parse_args()

    run_all(
        project_root=".",
        fast_mode=(args.mode == "fast"),
        reweight_gamma=args.reweight_gamma,
        save_artifacts=args.save_artifacts,
        update_report=args.update_report,
        build_notebook=args.build_notebook,
        pack_zip=args.pack_zip,
    )


if __name__ == "__main__":
    cli_main()

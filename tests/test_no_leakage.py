"""Automated zero-leakage, phase-learning, monotonicity, portability, and report-sync tests."""

from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from mle.artifacts import (
    load_all_model_artifacts,
    pack_artifacts_bundle,
    predict_with_artifact,
    save_all_model_artifacts,
    unpack_artifacts_bundle,
)
from mle.data import HoldoutVault, load_datasets
from mle.error_analysis import (
    ALL_REGIME_LABELS,
    assign_cnc_mechanical_regime,
    coarse_model_family,
    expected_calibration_error,
    run_oof_error_analysis,
)
from mle.experiments_round2 import (
    LogitStackEnsemblePredictor,
    SimplexEnsemblePredictor,
    calibrate_oof_and_test_probabilities,
)
from mle.features import (
    CNCMechanicalFeatureTransformer,
    build_feature_preprocessor,
    find_bootstrap_f1_threshold,
    find_optimal_f1_threshold,
    get_tree_monotone_constraints,
    make_logistic_regression,
)
from mle.models import TabularResNetClassifier, get_model_specs
from mle.shift import calibrate_threshold_plugin_expected_f1, compute_density_ratio_weights
from mle.tuning import TunedModelArtifact, compute_binary_metrics


class TestZeroDataLeakageAndPortability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[1]
        cls.root = root
        cls.bundle = load_datasets(root / "dataset")

    def test_holdout_vault_blocks_access_when_locked(self) -> None:
        """HoldoutVault must raise RuntimeError if accessed before final reporting unlock."""
        vault = HoldoutVault(np.array([0, 1, 0, 1]))
        self.assertTrue(vault.is_locked)
        with self.assertRaises(RuntimeError):
            vault.evaluate_final(np.array([0.1, 0.9, 0.2, 0.8]), threshold=0.5, tag="illegal_peek")
        with self.assertRaises(RuntimeError):
            vault.get_pr_curve(np.array([0.1, 0.9, 0.2, 0.8]), tag="illegal_pr")
        self.assertEqual(vault.access_log, [])

        vault.unlock_for_final_reporting()
        res = vault.evaluate_final(np.array([0.1, 0.9, 0.2, 0.8]), threshold=0.5, tag="legal_final")
        self.assertAlmostEqual(res["f1"], 1.0)
        self.assertEqual(len(vault.access_log), 1)

    def test_preprocessor_strictly_fit_on_train_never_test(self) -> None:
        """Perturbing X_test by +1000 K must have ZERO effect on fitted scalers or X_train outputs."""
        X_tr = self.bundle.X_train.iloc[:600].copy()
        y_tr = self.bundle.y_train.iloc[:600].copy()
        X_te_normal = self.bundle.X_test.iloc[:200].copy()
        X_te_poisoned = X_te_normal.copy()
        X_te_poisoned["nhiet_do_moi_truong"] += 1000.0
        X_te_poisoned["toc_do_quay"] *= 50.0

        for fam in ["linear_plain", "linear_spline", "linear_phase_compact", "tree", "dnn"]:
            pipe1 = build_feature_preprocessor(
                family=fam,
                use_physics_features=True,
                drop_raw_temperatures=True,
                include_regime_margins=True,
                drop_noise_categoricals=True,
            )
            pipe2 = build_feature_preprocessor(
                family=fam,
                use_physics_features=True,
                drop_raw_temperatures=True,
                include_regime_margins=True,
                drop_noise_categoricals=True,
            )

            out_tr_1 = pipe1.fit_transform(X_tr, y_tr)
            _ = pipe1.transform(X_te_normal)

            out_tr_2 = pipe2.fit_transform(X_tr, y_tr)
            _ = pipe2.transform(X_te_poisoned)

            np.testing.assert_allclose(out_tr_1, out_tr_2, rtol=0.0, atol=0.0)

    def test_within_fold_phase_transformer_learns_cutpoints_not_hardcoded(self) -> None:
        """Phase cutpoints must change dynamically when fitted on different synthetic target thresholds."""
        X_sub = self.bundle.X_train.iloc[:1000].copy()
        y_synth_a = (X_sub["do_mon_dao"] >= 200.0).astype(int)
        y_synth_b = (X_sub["do_mon_dao"] >= 230.0).astype(int)

        tf_a = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True).fit(X_sub, y_synth_a)
        tf_b = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True).fit(X_sub, y_synth_b)

        self.assertLess(abs(tf_a.wear_crit_ - 200.0), 2.5)
        self.assertLess(abs(tf_b.wear_crit_ - 230.0), 2.5)
        self.assertGreater(tf_b.wear_crit_ - tf_a.wear_crit_, 20.0)

    def test_hdf_2d_box_and_pooled_osf_learned_accurately(self) -> None:
        """Alternating 2D HDF box & pooled linear-grade-offset OSF must recover true Train regimes cleanly."""
        tf = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True)
        tf.fit(self.bundle.X_train, self.bundle.y_train.to_numpy(dtype=int))

        self.assertAlmostEqual(tf.wear_crit_, 244.0, delta=0.5)
        self.assertAlmostEqual(tf.hdf_dt_crit_, 8.6, delta=0.1)
        self.assertAlmostEqual(tf.hdf_rpm_crit_, 1380.0, delta=10.0)
        self.assertAlmostEqual(tf.power_low_crit_, 2600.0, delta=60.0)
        self.assertAlmostEqual(tf.power_high_crit_, 11500.0, delta=120.0)
        # Pooled linear grade offset must strictly preserve L < M < H even with sparse H positives
        self.assertLess(tf.os_crit_by_grade_["L"], tf.os_crit_by_grade_["M"])
        self.assertLess(tf.os_crit_by_grade_["M"], tf.os_crit_by_grade_["H"])
        self.assertAlmostEqual(tf.os_crit_by_grade_["L"], 12800.0, delta=250.0)
        self.assertAlmostEqual(tf.os_crit_by_grade_["H"], 14800.0, delta=500.0)

    def test_portable_piecewise_basis_has_no_scipy_bspline_state(self) -> None:
        """Serialized linear pipelines must contain zero SciPy BSpline references (prevents cross-version crash)."""
        X_tr = self.bundle.X_train.iloc[:500].copy()
        y_tr = self.bundle.y_train.iloc[:500].to_numpy(dtype=int)

        for include_margins in (False, True):
            pipe = Pipeline(
                [
                    (
                        "pre",
                        build_feature_preprocessor(
                            family="linear_spline",
                            use_physics_features=True,
                            drop_raw_temperatures=include_margins,
                            include_regime_margins=include_margins,
                            drop_noise_categoricals=include_margins,
                        ),
                    ),
                    ("clf", make_logistic_regression(reg_strength=1.0)),
                ]
            ).fit(X_tr, y_tr)
            raw_bytes = pickle.dumps(pipe)
            self.assertNotIn(b"_bsplines", raw_bytes)
            self.assertNotIn(b"BSpline", raw_bytes)
            reloaded = pickle.loads(raw_bytes)
            np.testing.assert_allclose(
                pipe.predict_proba(X_tr[:50]), reloaded.predict_proba(X_tr[:50]), rtol=1e-7, atol=1e-7
            )

    def test_monotone_constraints_respected_by_gbdt(self) -> None:
        """Monotone-constrained GBDT must assign non-decreasing failure probability as wear crosses threshold."""
        X_tr = self.bundle.X_train.iloc[:4000].copy()
        y_tr = self.bundle.y_train.iloc[:4000].to_numpy(dtype=int)
        pre = build_feature_preprocessor(
            family="tree",
            use_physics_features=True,
            drop_raw_temperatures=True,
            include_regime_margins=True,
            drop_noise_categoricals=True,
        )
        mono = get_tree_monotone_constraints(X_tr, y_tr, pre)
        self.assertTrue(any(v == 1 for v in mono))

        # Verify every monotone-capable model spec clones, fits, and predicts cleanly
        from sklearn.base import clone
        from mle.models import get_model_specs

        Z_small = clone(pre).fit_transform(X_tr[:200], y_tr[:200])
        y_small = y_tr[:200]
        for spec in get_model_specs(fast_mode=True):
            mp = spec.get("monotone_param")
            if mp is not None:
                est = clone(spec["estimator"])
                fmt = spec.get("monotone_format", "list")
                if fmt == "tuple":
                    val = tuple(mono)
                elif fmt == "str":
                    val = "(" + ",".join(str(v) for v in mono) + ")"
                else:
                    val = list(mono)
                est.set_params(**{mp: val})
                if hasattr(est, "n_estimators"):
                    est.set_params(n_estimators=10)
                elif hasattr(est, "iterations"):
                    est.set_params(iterations=10)
                elif hasattr(est, "max_iter"):
                    est.set_params(max_iter=10)
                est_cloned = clone(est)
                est_cloned.fit(Z_small, y_small)
                p_check = est_cloned.predict_proba(Z_small[:5])[:, 1]
                self.assertEqual(len(p_check), 5)

        clf = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=4,
            min_samples_leaf=10,
            early_stopping=False,
            monotonic_cst=list(mono),
            random_state=42,
        )
        pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X_tr, y_tr)

        # Build a controlled probe row sweeping wear from 100 -> 252 min at safe torque/rpm/delta_T
        probe = pd.DataFrame(
            [
                {
                    "nhiet_do_moi_truong": 300.0,
                    "nhiet_do_quy_trinh": 310.5,
                    "toc_do_quay": 1550.0,
                    "momen_xoan": 35.0,
                    "do_mon_dao": w,
                    "loai_san_pham": "M",
                    "ca_lam_viec": "Sáng",
                }
                for w in [100.0, 200.0, 240.0, 246.0, 252.0]
            ]
        )
        probs = pipe.predict_proba(probe)[:, 1]
        self.assertLess(probs[0], 0.15)
        self.assertGreater(probs[-1], 0.55)
        self.assertGreaterEqual(probs[-1], probs[2])

    def test_raw_temperature_invariance_under_uniform_climate_shift(self) -> None:
        """When drop_raw_temperatures=True, adding +5 K to BOTH T_air and T_proc produces identical features."""
        X_sub = self.bundle.X_train.iloc[:400].copy()
        y_sub = self.bundle.y_train.iloc[:400].copy()
        X_hotter_climate = X_sub.copy()
        X_hotter_climate["nhiet_do_moi_truong"] += 5.0
        X_hotter_climate["nhiet_do_quy_trinh"] += 5.0

        tf = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True)
        tf.fit(X_sub, y_sub)
        f1 = tf.transform(X_sub)
        f2 = tf.transform(X_hotter_climate)

        self.assertNotIn("nhiet_do_moi_truong", f1.columns)
        self.assertNotIn("nhiet_do_quy_trinh", f1.columns)
        pd.testing.assert_frame_equal(f1, f2, check_exact=False, rtol=1e-12, atol=1e-12)

    def test_plateau_midpoint_threshold_avoids_left_edge_bias(self) -> None:
        """On a bimodal posterior with a wide optimal plateau [0.10, 0.80], threshold must sit near midpoint ~0.45."""
        y_true = np.array([0] * 90 + [1] * 10)
        y_prob = np.array([0.05] * 90 + [0.85] * 10)
        thr, best_f1 = find_optimal_f1_threshold(y_true, y_prob)
        self.assertAlmostEqual(best_f1, 1.0, places=5)
        self.assertTrue(0.35 <= thr <= 0.55, f"Expected midpoint near 0.45, got {thr}")

    def test_bootstrap_lcb_threshold_ignores_narrow_cliff_spike_and_delta_t_is_float_clean(self) -> None:
        """Bootstrap LCB widest-plateau threshold must reject a tiny cliff spike near p=0.69, and delta_T must have zero float64 noise."""
        # Realistic N~14k bimodal posterior mirroring CNC Train OOF:
        # 13,000 out-of-gate (250 i.i.d. noise FNs), 10 cliff rows at p=0.685 (7 FPs, 3 TPs creating
        # a narrow +0.0009 F1 spike at t=0.69), and 950 in-gate rows distributed across p in [0.70, 0.85].
        rng = np.random.RandomState(42)
        y_out = np.array([1] * 250 + [0] * 12750)
        p_out = rng.uniform(0.01, 0.04, size=len(y_out))
        y_cliff = np.array([0] * 7 + [1] * 3)
        p_cliff = np.full(10, 0.685)
        y_in = np.array([1] * 760 + [0] * 190)
        rng.shuffle(y_in)
        p_in = np.linspace(0.70, 0.85, len(y_in))

        y_true = np.concatenate([y_out, y_cliff, y_in])
        y_prob = np.concatenate([p_out, p_cliff, p_in])
        thr_boot, _ = find_bootstrap_f1_threshold(y_true, y_prob, n_boot=30, plateau_tol=1.5e-3, random_state=42)
        self.assertTrue(
            0.25 <= thr_boot <= 0.55,
            f"Expected stable valley threshold in [0.25, 0.55], got cliff-hijacked {thr_boot:.4f}",
        )

        # Verify delta_T eliminates IEEE 754 subtraction noise (315.35 - 306.75 == 8.6 exactly)
        probe = pd.DataFrame(
            [
                {
                    "nhiet_do_moi_truong": 306.75,
                    "nhiet_do_quy_trinh": 315.35,
                    "toc_do_quay": 1372.9,
                    "momen_xoan": 23.35,
                    "do_mon_dao": 69.6,
                    "loai_san_pham": "L",
                    "ca_lam_viec": "Đêm",
                }
            ]
        )
        tf = CNCMechanicalFeatureTransformer(include_regime_margins=False).fit(self.bundle.X_train.iloc[:200])
        out = tf.transform(probe)
        self.assertEqual(float(out["delta_T"].iloc[0]), 8.6)

        # Verify XGBoost spec enforces portable CPU hist (no CUDA pickle stream corruption)
        specs = {s["name"]: s for s in get_model_specs(fast_mode=False)}
        self.assertEqual(specs["XGBoost"]["estimator"].get_params()["device"], "cpu")

    def test_unsupervised_density_ratio_and_calibration_require_zero_y_test(self) -> None:
        """Density ratio and OOF/plug-in calibration operate strictly without test labels."""
        X_tr = self.bundle.X_train.iloc[:800].copy()
        y_tr = self.bundle.y_train.iloc[:800].to_numpy()
        X_te = self.bundle.X_test.iloc[:400].copy()

        w_info = compute_density_ratio_weights(X_tr, X_te, mode="physics_invariant")
        w = w_info["weights"]
        self.assertEqual(len(w), len(X_tr))
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=5)
        self.assertTrue(np.all(w > 0))

        rng = np.random.RandomState(42)
        fake_oof = np.clip(0.1 + 0.7 * y_tr + rng.normal(0, 0.08, size=len(y_tr)), 0.01, 0.99)
        fake_test = np.clip(rng.beta(1.2, 10.0, size=len(X_te)), 0.01, 0.99)
        cal_oof, cal_test, calibrator = calibrate_oof_and_test_probabilities(
            y_tr, fake_oof, fake_test, sample_weight=w, return_calibrator=True
        )
        t_plug, ef1 = calibrate_threshold_plugin_expected_f1(cal_test)

        self.assertEqual(len(cal_oof), len(y_tr))
        self.assertEqual(len(cal_test), len(X_te))
        np.testing.assert_allclose(calibrator.transform_probs(fake_test), cal_test, rtol=1e-6, atol=1e-6)
        self.assertTrue(0.05 <= t_plug <= 0.95)
        self.assertTrue(0.0 <= ef1 <= 1.0)
        self.assertEqual(self.bundle.vault.access_log, [])

    def test_cross_machine_model_artifact_save_reload_and_live_inference(self) -> None:
        """Saved Sklearn, PyTorch ResNet, Calibrator & Ensemble artifacts must reload and reproduce exact probs."""
        X_tr = self.bundle.X_train.iloc[:400].copy()
        y_tr = self.bundle.y_train.iloc[:400].to_numpy()
        X_te = self.bundle.X_test.iloc[:120].copy()

        p_lr = Pipeline(
            [
                (
                    "pre",
                    build_feature_preprocessor(
                        "linear_spline",
                        use_physics_features=True,
                        drop_raw_temperatures=True,
                        include_regime_margins=True,
                        drop_noise_categoricals=True,
                    ),
                ),
                ("clf", make_logistic_regression(reg_strength=1.0)),
            ]
        ).fit(X_tr, y_tr)
        p_dnn = Pipeline(
            [
                (
                    "pre",
                    build_feature_preprocessor(
                        "dnn",
                        use_physics_features=True,
                        drop_raw_temperatures=True,
                        include_regime_margins=True,
                        drop_noise_categoricals=True,
                    ),
                ),
                ("clf", TabularResNetClassifier(hidden_dim=32, n_blocks=1, max_epochs=5, patience=3, random_state=42)),
            ]
        ).fit(X_tr, y_tr)

        lr_oof_raw = p_lr.predict_proba(X_tr)[:, 1]
        lr_te_raw = p_lr.predict_proba(X_te)[:, 1]
        lr_oof_cal, lr_te_cal, lr_cal = calibrate_oof_and_test_probabilities(y_tr, lr_oof_raw, lr_te_raw, return_calibrator=True)

        dnn_oof_raw = p_dnn.predict_proba(X_tr)[:, 1]
        dnn_te_raw = p_dnn.predict_proba(X_te)[:, 1]
        dnn_oof_cal, dnn_te_cal, dnn_cal = calibrate_oof_and_test_probabilities(y_tr, dnn_oof_raw, dnn_te_raw, return_calibrator=True)

        m_lr = compute_binary_metrics(y_tr, lr_oof_cal, 0.4)
        m_dnn = compute_binary_metrics(y_tr, dnn_oof_cal, 0.4)

        art_lr = TunedModelArtifact(
            name="LR_Test", family_group="Linear", stage="Round2", best_params={}, cv_best_pr_auc=m_lr["pr_auc"],
            oof_probs=lr_oof_cal, test_probs_unlabeled=lr_te_cal, threshold_default=0.5, threshold_oof_unw=0.4,
            threshold_iw_oof=0.4, threshold_final=0.4, metrics_oof_unw=m_lr, metrics_oof_iw=m_lr,
            iw_oof_f1_nested_thr=m_lr["f1"], fit_seconds=0.1, fold_pipelines=[p_lr], calibrator=lr_cal,
        )
        art_dnn = TunedModelArtifact(
            name="DNN_Test", family_group="DNN", stage="Round2", best_params={}, cv_best_pr_auc=m_dnn["pr_auc"],
            oof_probs=dnn_oof_cal, test_probs_unlabeled=dnn_te_cal, threshold_default=0.5, threshold_oof_unw=0.4,
            threshold_iw_oof=0.4, threshold_final=0.4, metrics_oof_unw=m_dnn, metrics_oof_iw=m_dnn,
            iw_oof_f1_nested_thr=m_dnn["f1"], fit_seconds=0.2, fold_pipelines=[p_dnn], calibrator=dnn_cal,
        )

        simplex_meta = SimplexEnsemblePredictor(["LR_Test", "DNN_Test"], np.array([0.6, 0.4]))
        ens_te = simplex_meta.predict_from_base_probs({"LR_Test": lr_te_cal, "DNN_Test": dnn_te_cal})
        art_ens = TunedModelArtifact(
            name="Simplex_Test", family_group="Ensemble", stage="Round2_Ensemble", best_params={"LR_Test": 0.6, "DNN_Test": 0.4},
            cv_best_pr_auc=0.5, oof_probs=0.6 * lr_oof_cal + 0.4 * dnn_oof_cal, test_probs_unlabeled=ens_te,
            threshold_default=0.5, threshold_oof_unw=0.4, threshold_iw_oof=0.4, threshold_final=0.4,
            metrics_oof_unw=m_lr, metrics_oof_iw=m_lr, iw_oof_f1_nested_thr=m_lr["f1"], fit_seconds=0.0,
            fold_pipelines=[], ensemble_meta=simplex_meta,
        )

        logit_meta = LogitStackEnsemblePredictor(["LR_Test", "DNN_Test"], np.array([[0.7, 0.3], [0.5, 0.5]]), np.array([0.0, -0.1]))
        stack_te = logit_meta.predict_from_base_probs({"LR_Test": lr_te_cal, "DNN_Test": dnn_te_cal})
        art_stack = TunedModelArtifact(
            name="LogitStack_Test", family_group="Ensemble", stage="Round2_Ensemble", best_params={"coef_LR_Test": 0.6},
            cv_best_pr_auc=0.5, oof_probs=0.5 * lr_oof_cal + 0.5 * dnn_oof_cal, test_probs_unlabeled=stack_te,
            threshold_default=0.5, threshold_oof_unw=0.4, threshold_iw_oof=0.4, threshold_final=0.4,
            metrics_oof_unw=m_lr, metrics_oof_iw=m_lr, iw_oof_f1_nested_thr=m_lr["f1"], fit_seconds=0.0,
            fold_pipelines=[], ensemble_meta=logit_meta,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            models_dir = tmp_root / "outputs" / "models"
            manifest = save_all_model_artifacts(
                models_dir, round1_artifacts=[art_lr], round2_artifacts=[art_lr, art_dnn, art_ens, art_stack], project_root=tmp_root
            )
            self.assertEqual(manifest["schema_version"], "2.0")

            zip_file = pack_artifacts_bundle(tmp_root, zip_path=tmp_root / "bundle.zip", include_notebook_and_report=False)
            machine2_root = tmp_root / "machine2"
            machine2_root.mkdir()
            unpack_artifacts_bundle(zip_file, project_root=machine2_root)

            reloaded = load_all_model_artifacts(machine2_root / "outputs" / "models", stage="round2", verify_checksums=True)
            base_reloaded = {k: v for k, v in reloaded.items() if v.ensemble_meta is None}

            for name, expected_probs in [
                ("LR_Test", lr_te_cal),
                ("DNN_Test", dnn_te_cal),
                ("Simplex_Test", ens_te),
                ("LogitStack_Test", stack_te),
            ]:
                live_probs, live_preds = predict_with_artifact(
                    reloaded[name], X_te, base_artifacts=base_reloaded, return_binary=True
                )
                np.testing.assert_allclose(live_probs, expected_probs, rtol=1e-5, atol=1e-5)
                self.assertTrue(set(np.unique(live_preds)).issubset({0, 1}))

    def test_report_and_summary_synchronized(self) -> None:
        """bao_cao_tom_tat.md must match pipeline_summary.json and 07_round2_final_test_leaderboard.csv."""
        summary_path = self.root / "outputs" / "pipeline_summary.json"
        report_path = self.root / "bao_cao_tom_tat.md"
        lb_path = self.root / "outputs" / "tables" / "07_round2_final_test_leaderboard.csv"
        if not (summary_path.exists() and report_path.exists() and lb_path.exists()):
            return

        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        report_txt = report_path.read_text(encoding="utf-8")
        lb_df = pd.read_csv(lb_path)

        top_model = str(lb_df.iloc[0]["base_name"])
        top_f1_str = f"{float(lb_df.iloc[0]['f1']):.4f}"
        champ_name = str(summary["selected_champion_by_iw_oof"]["name"])
        champ_f1_str = f"{float(summary['selected_champion_by_iw_oof']['test_f1']):.4f}"
        bayes_str = f"{float(summary['leak_free_bayes_ceiling_line_b']['expected_bayes_f1_line_b']):.4f}"

        self.assertIn(top_model, report_txt)
        self.assertIn(top_f1_str, report_txt)
        self.assertIn(champ_name, report_txt)
        self.assertIn(champ_f1_str, report_txt)
        self.assertIn(bayes_str, report_txt)
        self.assertIn("06_error_analysis_dashboard.png", report_txt)
        # Ensure Round-2 linear model is named LogisticRegression_CompactPhase (never stale Spline in R2 leaderboard)
        self.assertIn("LogisticRegression_CompactPhase", set(lb_df["base_name"]))
        self.assertNotIn("LogisticRegression_Spline", set(lb_df["base_name"]))
        self.assertEqual(champ_name, "LogisticRegression_CompactPhase")
        # Ensure zero stale/debunked OOF Error Analysis claims remain in the report
        self.assertNotIn("450 chiều", report_txt)
        self.assertNotIn("3e-4", report_txt)
        self.assertNotIn("14.80%", report_txt)

        rec_path = self.root / "outputs" / "tables" / "05_experiment_recommendations.csv"
        if rec_path.exists():
            rec_txt = rec_path.read_text(encoding="utf-8")
            self.assertNotIn("450 biến", rec_txt)
            self.assertNotIn("3e-4", rec_txt)
            self.assertNotIn("mất Recall mạnh ở vùng chuyển tiếp sát biên", rec_txt)

    def test_oof_error_analysis_mathematical_invariants(self) -> None:
        """Verify 7-stratum partition, reducible/irreducible identity, strict cross-family recovery, and 10-bin ECE."""
        X_sub = self.bundle.X_train.iloc[:2500].copy()
        y_sub = self.bundle.y_train.iloc[:2500].copy()
        y_arr = y_sub.to_numpy(dtype=int)

        regimes = assign_cnc_mechanical_regime(X_sub, y_train_fit=y_arr)
        self.assertEqual(len(regimes), len(X_sub))
        self.assertTrue(set(regimes.unique()).issubset(set(ALL_REGIME_LABELS)))

        # Build 3 synthetic OOF artifacts across 3 distinct coarse families (Linear, Bagging, GBDT)
        rng = np.random.RandomState(7)
        w_phys = np.ones(len(y_arr), dtype=float)
        w_raw = rng.uniform(0.5, 2.0, size=len(y_arr))
        w_raw = w_raw / w_raw.mean()

        is_act = regimes.isin(ALL_REGIME_LABELS[:5]).to_numpy(dtype=bool)
        p_gbdt = np.clip(np.where(is_act, 0.80, 0.02) + rng.normal(0.0, 0.12, size=len(y_arr)), 0.01, 0.99)
        p_bag = np.clip(np.where(is_act, 0.78, 0.03) + rng.normal(0.0, 0.15, size=len(y_arr)), 0.01, 0.99)
        p_lin = np.clip(np.where(is_act, 0.68, 0.06) + rng.normal(0.0, 0.20, size=len(y_arr)), 0.01, 0.99)

        def _make_art(name: str, fam: str, probs: np.ndarray, thr: float) -> TunedModelArtifact:
            m_unw = compute_binary_metrics(y_arr, probs, threshold=thr, sample_weight=None)
            m_iw = compute_binary_metrics(y_arr, probs, threshold=thr, sample_weight=w_phys)
            return TunedModelArtifact(
                name=name,
                family_group=fam,
                stage="Round1_BeforeShift",
                best_params={},
                cv_best_pr_auc=m_unw["pr_auc"],
                oof_probs=probs,
                test_probs_unlabeled=np.full(10, 0.1),
                threshold_default=0.5,
                threshold_oof_unw=thr,
                threshold_iw_oof=thr,
                threshold_final=thr,
                metrics_oof_unw=m_unw,
                metrics_oof_iw=m_iw,
                oof_f1_nested_thr=m_unw["f1"],
                iw_oof_f1_nested_thr=m_iw["f1"],
                fit_seconds=0.1,
                fold_pipelines=[],
            )

        arts = [
            _make_art("XGBoost", "Tree (GBDT)", p_gbdt, 0.35),
            _make_art("RandomForest", "Tree (Bagging)", p_bag, 0.38),
            _make_art("LogisticRegression_Spline", "Linear Model", p_lin, 0.32),
        ]
        rep = run_oof_error_analysis(X_sub, y_sub, arts, w_phys, density_weights_raw=w_raw)

        # 1. Exact 7-stratum sample sum & reducible + irreducible identity
        reg_df = rep["regime_df"]
        for m_name in ["XGBoost", "RandomForest", "LogisticRegression_Spline"]:
            sub = reg_df[reg_df["model"] == m_name]
            self.assertEqual(int(sub["n_samples"].sum()), len(X_sub))
            self.assertTrue(((sub["reducible_err"] + sub["irreducible_err"]) == (sub["fp"] + sub["fn"])).all())

        # 2. Exact total_errors == irreducible_bayes_errors + reducible_errors
        red_df = rep["reducibility_df"]
        self.assertTrue(
            ((red_df["irreducible_bayes_errors"] + red_df["reducible_errors"]) == red_df["total_errors"]).all()
        )

        # 3. Strict cross-family recoverability bounded by reducible errors (never inflated by noise flips)
        self.assertLessEqual(rep["cross_family_reducible_recovered"], rep["all_others_reducible_recovered"])
        self.assertLessEqual(rep["all_others_reducible_recovered"], rep["best_single_reducible_errors"])
        self.assertEqual(coarse_model_family("Tree (Symmetric GBDT)"), "GBDT")
        self.assertEqual(coarse_model_family("Tree (Randomized Bagging)"), "Bagging")

        # 4. Unified 10-bin ECE & honest nested threshold gain
        self.assertEqual(rep["n_calibration_bins"], 10)
        cal_df = rep["calibration_df"]
        np.testing.assert_allclose(
            cal_df["thr_gain_nested_iw"].to_numpy(),
            (cal_df["f1_nested_thr_iw"] - cal_df["f1_default_05_iw"]).to_numpy(),
            atol=1e-12,
        )
        xgb_ece = expected_calibration_error(y_arr, p_gbdt, n_bins=10)
        self.assertAlmostEqual(
            float(cal_df.loc[cal_df["model"] == "XGBoost", "ece_oof"].iloc[0]), xgb_ece, places=10
        )

        # 5. Shift cohorts use w_raw and satisfy f1_gap_to_bayes == cohort_bayes_f1 - cohort_f1
        coh_df = rep["shift_cohort_df"]
        self.assertTrue((coh_df["weight_space"] == "w_raw").all())
        np.testing.assert_allclose(
            coh_df["f1_gap_to_bayes"].to_numpy(),
            (coh_df["cohort_bayes_f1"] - coh_df["cohort_f1"]).to_numpy(),
            atol=1e-12,
        )

    def test_oof_error_analysis_excludes_same_family_and_noise_flips(self) -> None:
        """Cross-family recoverability must ignore same-family models and irreducible Bayes-noise flips."""
        X_sub = self.bundle.X_train.iloc[:1500].copy()
        y_sub = self.bundle.y_train.iloc[:1500].copy()
        y_arr = y_sub.to_numpy(dtype=int)
        regimes = assign_cnc_mechanical_regime(X_sub, y_train_fit=y_arr)
        is_act = regimes.isin(ALL_REGIME_LABELS[:5]).to_numpy(dtype=bool)
        w = np.ones(len(y_arr), dtype=float)

        # Ideal Bayes probabilities
        p_best = np.where(is_act, 0.85, 0.02).astype(float)
        # Inject 2 reducible errors into best GBDT: 1 active FN and 1 outside FP
        act_pos_idx = np.nonzero(is_act & (y_arr == 1))[0]
        out_neg_idx = np.nonzero((~is_act) & (y_arr == 0))[0]
        act_neg_idx = np.nonzero(is_act & (y_arr == 0))[0]
        self.assertGreaterEqual(len(act_pos_idx), 1)
        self.assertGreaterEqual(len(out_neg_idx), 1)
        self.assertGreaterEqual(len(act_neg_idx), 1)

        p_best[act_pos_idx[0]] = 0.10  # reducible FN
        p_best[out_neg_idx[0]] = 0.90  # reducible FP

        # Same-family GBDT rescues BOTH reducible errors, should NOT count as cross-family
        p_same_gbdt = np.where(is_act, 0.84, 0.03).astype(float)
        p_same_gbdt[out_neg_idx[1]] = 0.90  # slightly worse overall so p_best stays best_single
        p_same_gbdt[out_neg_idx[2]] = 0.90
        p_same_gbdt[out_neg_idx[3]] = 0.90

        # Weak DNN rescues ONLY an irreducible inside-active non-failure (noise flip) + 1 reducible error
        p_weak_dnn = np.where(is_act, 0.82, 0.04).astype(float)
        p_weak_dnn[act_pos_idx[0]] = 0.10  # still misses reducible FN
        p_weak_dnn[out_neg_idx[0]] = 0.05  # rescues the 1 reducible FP!
        p_weak_dnn[act_neg_idx[0]] = 0.10  # noise flip on irreducible active FP (must NOT be counted!)
        p_weak_dnn[out_neg_idx[4:14]] = 0.90  # worse overall

        def _art(name: str, fam: str, probs: np.ndarray) -> TunedModelArtifact:
            m = compute_binary_metrics(y_arr, probs, threshold=0.5, sample_weight=w)
            return TunedModelArtifact(
                name=name, family_group=fam, stage="R1", best_params={}, cv_best_pr_auc=m["pr_auc"],
                oof_probs=probs, test_probs_unlabeled=np.full(5, 0.1), threshold_default=0.5,
                threshold_oof_unw=0.5, threshold_iw_oof=0.5, threshold_final=0.5,
                metrics_oof_unw=m, metrics_oof_iw=m, oof_f1_nested_thr=m["f1"],
                iw_oof_f1_nested_thr=m["f1"], fit_seconds=0.1, fold_pipelines=[],
            )

        rep = run_oof_error_analysis(
            X_sub, y_sub,
            [_art("XGBoost", "Tree (GBDT)", p_best), _art("LightGBM", "Tree (GBDT)", p_same_gbdt), _art("TabularResNet_DNN", "Deep Neural Network (PyTorch)", p_weak_dnn)],
            w, density_weights_raw=w,
        )
        self.assertEqual(rep["best_single_model"], "XGBoost")
        self.assertEqual(rep["best_single_reducible_errors"], 2)
        self.assertEqual(rep["all_others_reducible_recovered"], 2)
        self.assertEqual(rep["cross_family_reducible_recovered"], 1)
        self.assertEqual(rep["naive_union_noise_flips"], 1)

    def test_submission_notebook_executed_cleanly_when_present(self) -> None:
        """Verify a single unified submission notebook exists (no colab_runner.ipynb) and executed cleanly."""
        import nbformat

        root_nbs = sorted(p.name for p in self.root.glob("*.ipynb"))
        self.assertNotIn("colab_runner.ipynb", root_nbs, "Duplicate colab_runner.ipynb must remain merged into the single submission notebook.")

        nb_path = self.root / "bai_tap_cuoi_khoa_Nhom02.ipynb"
        if not nb_path.exists():
            return
        self.assertEqual(root_nbs, ["bai_tap_cuoi_khoa_Nhom02.ipynb"])
        nb = nbformat.read(nb_path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        self.assertGreaterEqual(len(code_cells), 10)
        full_code = "\n".join(c.source for c in code_cells)
        self.assertIn('"google.colab" in sys.modules', full_code)
        self.assertIn("PIPELINE_RUN_MODE", full_code)
        for idx, cell in enumerate(code_cells):
            self.assertIsNotNone(cell.get("execution_count"), f"Code cell {idx} was not executed!")
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error", f"Code cell {idx} raised an error: {out}")


if __name__ == "__main__":
    unittest.main()

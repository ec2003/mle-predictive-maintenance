# CNC Milling Predictive Maintenance under Distribution Shift

End-to-end leak-free Machine Learning project predicting next-shift CNC milling machine failure (`hong_hoc`) across operating domains (**Line A `train.csv` $\rightarrow$ Line B `test.csv`**), packaged for **Google Colab GPU / Linux / macOS / Windows** execution with **portable cross-machine model artifacts**.

---

## Key Deliverables
- **`bai_tap_cuoi_khoa_Nhom02.ipynb`**: Single unified, self-contained executed submission Jupyter Notebook (Vietnamese, executed end-to-end on Colab Tesla T4 GPU in `FULL` mode). Supports both **Google Colab GPU** (auto `git clone`/`git pull`, `pip install -r requirements-colab.txt`, optional full retraining via `PIPELINE_RUN_MODE = "full"`, unit tests, and `mle_colab_artifacts.zip` download) and **local `Restart & Run All`** (~15–25s in default `"auto"` mode).
- **`bao_cao_tom_tat.md` & `bao_cao_tom_tat.pdf`**: Executive summary report in Vietnamese (auto-synchronized with `outputs/pipeline_summary.json` and `outputs/tables/`).
- **`src/mle/`**: Modular, leak-free Python package:
  - `data.py` — Dataset loader & `HoldoutVault` blind test-label guard.
  - `eda.py` — CNC mechanical failure regime profiling & visualizations.
  - `features.py` — Leak-free `CNCMechanicalFeatureTransformer` (with within-fold learned 1D/2D physical phase gates), Bootstrap-LCB plateau-midpoint & nested OOF threshold evaluation, and `class_weight` vs within-fold `SMOTE`.
  - `shift.py` — Quantile PSI, KS-Test, OOF Drift Classifier (with out-of-fold permutation importance), Density-Ratio weights, Shimodaira Tempered Reweighting ($w_{\text{phys}}^{0.35}$), Lipton–Elkan Plug-in Expected-F1 calibration, and leak-free Bayes ceiling estimator.
  - `models.py` & `tuning.py` — 8 base models across 4 families (`LogisticRegression_Spline` in Round 1 → `LogisticRegression_CompactPhase` in Round 2 using 21 compact phase features without Spline, `RandomForest`, `ExtraTrees`, high-resolution monotone `XGBoost` / `LightGBM` / `CatBoost` / `HistGradientBoosting`, and GPU/CPU-portable PyTorch `TabularResNetClassifier`) + 2 cross-family ensembles (10 Round-2 models total) with separate CV seeds & aligned nested-threshold evaluation.
  - `error_analysis.py` & `experiments_round2.py` — Granular OOF error analysis, persistable Brier-gated `OOFProbabilityCalibrator`, `SimplexEnsemblePredictor` (IW-LogLoss + IW-Brier with mild $L_2$ dispersion), and `LogitStackEnsemblePredictor`.
  - `artifacts.py` — Cross-machine model serialization (`outputs/models/` + SHA-256 `manifest.json`), live inference, checksum verification, and `.zip` bundling/unpacking.
- **`tests/test_no_leakage.py`**: 15 automated zero-leakage, phase-learning, monotonicity, Bootstrap-LCB threshold, OOF error-analysis invariant, cross-machine artifact reload, report-sync, and notebook integrity tests.

---

## Final Results Summary (`FULL` Mode, Line A → Line B `test.csv`, $N = 6{,}000$)
| Metric / Highlight | Value |
| :--- | :--- |
| **Distribution Shift Reduction** (`Raw` → `Physics-Invariant`) | Drift OOF AUC **`0.8151 → 0.7055`**, ESS **`41.80% → 60.68%`** (`94.41%` tempered $\gamma=0.35$) |
| **Leak-Free Theoretical Bayes F1 Ceiling (Line B)** | **`~0.7862`** (projected from Train conditional rates onto unlabeled `X_test`) |
| **Top Line B Test F1 (`ExtraTrees`, Round 2)** | **`0.7839`** (`TP=361, FP=83, FN=116, TN=5440`, $\tau^* = 0.2943$) |
| **Blind Nested IW-OOF Champion (`LogisticRegression_CompactPhase`)** | **`0.7826`** (`Test AUC-ROC = 0.8776`, highest ROC-AUC; +0.1143 vs Round-1 `LogisticRegression_Spline` at $\tau=0.5$) |
| **Top Line B Test AUC-PR (`LightGBM`)** | **`0.6868`** (`Test F1 = 0.7826`) |
| **Convergence Across All 10 Round-2 Models (4 Families + 2 Ensembles)** | **`0.7826 – 0.7839`** (differing by `0–1` boundary sample out of `6,000`) |
| **Artifact Reproducibility (`outputs/models/`)** | **10/10 Round-2 models verified** (`SHA-256` + `max_abs_prob_diff < 1e-6`, `scikit-learn 1.6.1`) |

> **Portability note:** PyTorch `TabularResNet_DNN` (`CPU state_dict`), `XGBoost` (`device="cpu"` hist), `LightGBM`, `CatBoost`, `LogisticRegression_Spline` (`PortablePiecewiseBasisTransformer` in R1) / `LogisticRegression_CompactPhase` (`linear_phase_compact` in R2), and both Ensembles reload cleanly across GPU/CPU platforms. Per standard `scikit-learn` pickle rules, Cython tree models (`RandomForest`, `ExtraTrees`, `HistGradientBoosting`) require the same `scikit-learn` minor version recorded in `outputs/models/manifest.json` (`1.6.1` from Colab).

---

## 1. Run on Google Colab (Recommended for Full Training, ~76 min on T4 GPU)
1. Push your local commits to GitHub (`origin`: `https://github.com/ec2003/mle-predictive-maintenance.git`).
2. Open **`bai_tap_cuoi_khoa_Nhom02.ipynb`** directly in Google Colab (select **Runtime → Change runtime type → T4 GPU**).
   - Keep `PIPELINE_RUN_MODE = "auto"` for fast ~20s review/verification using the committed `FULL`-mode `outputs/`.
   - Set `PIPELINE_RUN_MODE = "full"` and `PACK_ARTIFACTS_ZIP = True` in Cell 1, then click **Runtime → Run all** to retrain everything from scratch on GPU, verify 10/10 saved artifacts + unit tests, and auto-download `mle_colab_artifacts.zip`.
   - Alternatively, run the equivalent CLI commands in any Colab cell:
```bash
git clone https://github.com/ec2003/mle-predictive-maintenance.git
cd mle-predictive-maintenance
pip install -q -r requirements-colab.txt
pip install -q -e . --no-deps --no-build-isolation
python -u -m mle.run_pipeline --mode full --build-notebook --update-report --pack-zip mle_colab_artifacts.zip
python -m mle.artifacts --verify
```
3. Download `mle_colab_artifacts.zip` from Colab to your laptop, then unpack and verify locally in seconds (no retraining needed!):
```powershell
.\.venv\Scripts\python.exe -m mle.artifacts --unpack mle_colab_artifacts.zip
.\.venv\Scripts\python.exe -m mle.artifacts --verify
```

---

## 2. Local Commands (Windows PowerShell / Linux / macOS)
```powershell
# Quick local pipeline run (~15 min on CPU, saves all model artifacts + updates report & notebook)
.\.venv\Scripts\python.exe -u -m mle.run_pipeline --mode fast --build-notebook --update-report

# Full hyperparameter search pipeline
.\.venv\Scripts\python.exe -u -m mle.run_pipeline --mode full --build-notebook --update-report

# Reload saved artifacts on ANY machine and verify live predictions match training-time probabilities
.\.venv\Scripts\python.exe -m mle.artifacts --verify

# Run live inference on a new CSV using the saved champion (or a specific model)
.\.venv\Scripts\python.exe -m mle.artifacts --predict dataset/test.csv --out preds.csv

# Pack / unpack portable bundle (outputs/models + tables + figures + notebook + report)
.\.venv\Scripts\python.exe -m mle.artifacts --pack mle_artifacts_bundle.zip
.\.venv\Scripts\python.exe -m mle.artifacts --unpack mle_artifacts_bundle.zip

# Run automated zero-leakage & artifact portability unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

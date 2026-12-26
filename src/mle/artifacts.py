"""Cross-platform model artifact serialization, checksum verification, live inference, and zip bundling."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from mle import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS
from mle.data import load_datasets
from mle.tuning import TunedModelArtifact

ARTIFACT_SCHEMA_VERSION = "2.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _safe_git_commit(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _artifact_filename(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in name)
    return f"{safe}.joblib"


def save_all_model_artifacts(
    artifacts_dir: str | Path,
    round1_artifacts: list[TunedModelArtifact],
    round2_artifacts: list[TunedModelArtifact],
    weights_raw: dict[str, Any] | None = None,
    weights_phys: dict[str, Any] | None = None,
    project_root: str | Path = ".",
    compress: int = 3,
) -> dict[str, Any]:
    """Persist all Round-1, Round-2, Ensemble, Calibrator, and Shift artifacts with SHA-256 manifest.

    PyTorch TabularResNet models are automatically serialized with CPU state dicts (via `__getstate__`),
    so models trained on a Google Colab CUDA GPU reload seamlessly on any CPU-only machine.
    """
    base = Path(artifacts_dir).resolve()
    r1_dir = base / "round1"
    r2_dir = base / "round2"
    r1_dir.mkdir(parents=True, exist_ok=True)
    r2_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: dict[str, dict[str, Any]] = {"round1": {}, "round2": {}}

    for stage_key, target_dir, art_list in [
        ("round1", r1_dir, round1_artifacts),
        ("round2", r2_dir, round2_artifacts),
    ]:
        for art in art_list:
            fname = _artifact_filename(art.name)
            fpath = target_dir / fname
            joblib.dump(art, fpath, compress=compress)
            manifest_entries[stage_key][art.name] = {
                "file": f"{stage_key}/{fname}",
                "family": art.family_group,
                "stage": art.stage,
                "is_ensemble": art.ensemble_meta is not None,
                "has_calibrator": art.calibrator is not None,
                "n_fold_pipelines": len(art.fold_pipelines),
                "threshold_oof_unw": float(art.threshold_oof_unw),
                "threshold_iw_oof": float(art.threshold_iw_oof),
                "threshold_plugin_test": (
                    float(art.threshold_plugin_test) if art.threshold_plugin_test is not None else None
                ),
                "threshold_final": float(art.threshold_final),
                "iw_oof_f1_opt": float(art.metrics_oof_iw["f1"]),
                "iw_oof_f1_nested_thr": float(art.iw_oof_f1_nested_thr),
                "size_kb": round(fpath.stat().st_size / 1024.0, 2),
                "sha256": _sha256_file(fpath),
            }

    shift_meta: dict[str, Any] | None = None
    if weights_raw is not None or weights_phys is not None:
        shift_path = base / "shift_density_estimator.joblib"
        joblib.dump({"weights_raw": weights_raw, "weights_phys": weights_phys}, shift_path, compress=compress)
        shift_meta = {
            "file": "shift_density_estimator.joblib",
            "size_kb": round(shift_path.stat().st_size / 1024.0, 2),
            "sha256": _sha256_file(shift_path),
        }

    champion = (
        max(round2_artifacts, key=lambda a: a.iw_oof_f1_nested_thr).name
        if round2_artifacts
        else (round1_artifacts[0].name if round1_artifacts else None)
    )

    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _safe_git_commit(Path(project_root).resolve()),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "package_versions": {
            pkg: _safe_pkg_version(pkg)
            for pkg in [
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "xgboost",
                "lightgbm",
                "catboost",
                "torch",
                "joblib",
            ]
        },
        "raw_feature_columns": RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS,
        "champion_model_by_iw_oof_nested": champion,
        "shift_artifact": shift_meta,
        "models": manifest_entries,
    }

    manifest_path = base / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def load_manifest(artifacts_dir: str | Path) -> dict[str, Any]:
    """Read manifest.json from a saved model artifacts directory."""
    manifest_path = Path(artifacts_dir).resolve() / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model artifact manifest not found at: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_artifact(
    artifact_path: str | Path,
    expected_sha256: str | None = None,
) -> TunedModelArtifact:
    """Load a single persisted TunedModelArtifact with optional SHA-256 integrity verification."""
    fpath = Path(artifact_path).resolve()
    if not fpath.exists():
        raise FileNotFoundError(f"Saved model artifact not found: {fpath}")
    if expected_sha256 is not None:
        actual = _sha256_file(fpath)
        if actual != expected_sha256:
            raise ValueError(f"Checksum mismatch for {fpath.name}: expected {expected_sha256}, got {actual}")
    return joblib.load(fpath)


def load_all_model_artifacts(
    artifacts_dir: str | Path,
    stage: str = "round2",
    verify_checksums: bool = True,
) -> dict[str, TunedModelArtifact]:
    """Load all persisted model artifacts for a stage ('round1' or 'round2') as a name->artifact dict."""
    base = Path(artifacts_dir).resolve()
    manifest = load_manifest(base)
    stage_entries = manifest.get("models", {}).get(stage, {})
    loaded: dict[str, TunedModelArtifact] = {}
    for model_name, info in stage_entries.items():
        fpath = base / info["file"]
        expected = info.get("sha256") if verify_checksums else None
        loaded[model_name] = load_model_artifact(fpath, expected_sha256=expected)
    return loaded


def predict_with_artifact(
    artifact: TunedModelArtifact,
    X_df: pd.DataFrame,
    base_artifacts: dict[str, TunedModelArtifact] | None = None,
    threshold: float | None = None,
    return_binary: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run live end-to-end inference from raw DataFrame `X_df` using a saved model artifact.

    Handles:
    - Single models: 5-fold CV-bagged `fold_pipelines` averaging -> optional `OOFProbabilityCalibrator`.
    - Cross-family ensembles: runs live inference over all base models in `base_artifacts` ->
      `SimplexEnsemblePredictor` or `LogitStackEnsemblePredictor`.
    """
    required_cols = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS
    missing = [c for c in required_cols if c not in X_df.columns]
    if missing:
        raise ValueError(f"Input DataFrame missing required raw feature columns: {missing}")
    X_clean = X_df[required_cols].copy()

    if artifact.ensemble_meta is not None:
        if base_artifacts is None:
            raise ValueError(
                f"Ensemble artifact '{artifact.name}' requires `base_artifacts` dict for live inference."
            )
        base_probs_map: dict[str, np.ndarray] = {}
        legacy_aliases = {"LogisticRegression_Spline": "LogisticRegression_CompactPhase"}
        for m_name in artifact.ensemble_meta.model_names:
            resolved = m_name if m_name in base_artifacts else legacy_aliases.get(m_name, m_name)
            if resolved not in base_artifacts:
                raise KeyError(f"Missing required base artifact '{m_name}' for ensemble '{artifact.name}'.")
            base_probs_map[m_name] = predict_with_artifact(base_artifacts[resolved], X_clean, return_binary=False)
        probs = artifact.ensemble_meta.predict_from_base_probs(base_probs_map)
    else:
        if not artifact.fold_pipelines:
            raise ValueError(f"Artifact '{artifact.name}' contains no fitted fold_pipelines.")
        fold_preds = np.zeros((len(artifact.fold_pipelines), len(X_clean)), dtype=float)
        for idx, pipe in enumerate(artifact.fold_pipelines):
            fold_preds[idx] = pipe.predict_proba(X_clean)[:, 1]
        raw_mean = fold_preds.mean(axis=0)
        if artifact.calibrator is not None:
            probs = artifact.calibrator.transform_probs(raw_mean)
        else:
            probs = np.clip(raw_mean, 1e-6, 1.0 - 1e-6)

    if return_binary:
        thr = float(artifact.threshold_final if threshold is None else threshold)
        return probs, (probs >= thr).astype(int)
    return probs


def verify_saved_artifacts(
    artifacts_dir: str | Path = "outputs/models",
    dataset_dir: str | Path = "dataset",
    stage: str = "round2",
    evaluate_holdout: bool = True,
) -> pd.DataFrame:
    """Reload all saved artifacts from disk and verify live inference reproduces training-time probabilities."""
    bundle = load_datasets(dataset_dir)
    loaded = load_all_model_artifacts(artifacts_dir, stage=stage, verify_checksums=True)
    base_models = {k: v for k, v in loaded.items() if v.ensemble_meta is None}

    if evaluate_holdout:
        bundle.vault.unlock_for_final_reporting()

    rows: list[dict[str, Any]] = []
    for name, art in loaded.items():
        live_probs = predict_with_artifact(art, bundle.X_test, base_artifacts=base_models, return_binary=False)
        max_abs_diff = float(np.max(np.abs(live_probs - art.test_probs_unlabeled)))
        row: dict[str, Any] = {
            "model": name,
            "stage": art.stage,
            "threshold_final": float(art.threshold_final),
            "max_abs_prob_diff_vs_saved": max_abs_diff,
            "reproducible_ok": bool(max_abs_diff < 1e-4),
        }
        if evaluate_holdout:
            ev = bundle.vault.evaluate_final(live_probs, threshold=art.threshold_final, tag=f"Verify::{name}")
            row.update(
                {
                    "live_test_f1": ev["f1"],
                    "live_test_pr_auc": ev["pr_auc"],
                    "live_test_roc_auc": ev["roc_auc"],
                }
            )
        rows.append(row)

    sort_col = "live_test_f1" if evaluate_holdout else "model"
    return pd.DataFrame(rows).sort_values(sort_col, ascending=not evaluate_holdout).reset_index(drop=True)


def pack_artifacts_bundle(
    project_root: str | Path = ".",
    zip_path: str | Path = "mle_artifacts_bundle.zip",
    include_notebook_and_report: bool = True,
) -> Path:
    """Pack `outputs/` (saved models, tables, figures, summary) into one portable zip archive."""
    root = Path(project_root).resolve()
    out_zip = Path(zip_path)
    if not out_zip.is_absolute():
        out_zip = root / out_zip
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    targets: list[Path] = []
    outputs_dir = root / "outputs"
    if outputs_dir.exists():
        targets.extend(p for p in outputs_dir.rglob("*") if p.is_file())
    if include_notebook_and_report:
        for fname in ["bai_tap_cuoi_khoa_Nhom02.ipynb", "bao_cao_tom_tat.md"]:
            fp = root / fname
            if fp.exists():
                targets.append(fp)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(set(targets)):
            zf.write(fp, arcname=fp.relative_to(root).as_posix())

    return out_zip


def unpack_artifacts_bundle(zip_path: str | Path, project_root: str | Path = ".") -> list[str]:
    """Unpack a portable artifacts zip archive safely into `project_root`."""
    root = Path(project_root).resolve()
    zpath = Path(zip_path).resolve()
    if not zpath.exists():
        raise FileNotFoundError(f"Zip archive not found: {zpath}")

    extracted: list[str] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.namelist():
            # Guard against zip-slip path traversal
            dest = (root / member).resolve()
            if not str(dest).startswith(str(root)):
                raise ValueError(f"Unsafe zip member path blocked: {member}")
            zf.extract(member, path=root)
            extracted.append(member)
    return extracted


def cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify, run inference with, pack, or unpack portable CNC ML model artifacts."
    )
    parser.add_argument("--artifacts-dir", default="outputs/models", help="Path to saved model artifacts directory.")
    parser.add_argument("--dataset-dir", default="dataset", help="Path to dataset directory containing train/test CSV.")
    parser.add_argument("--stage", default="round2", choices=["round1", "round2"], help="Artifact stage to inspect.")
    parser.add_argument("--verify", action="store_true", help="Reload all saved models and verify live inference.")
    parser.add_argument("--predict", type=str, default=None, help="CSV file path to run live predictions on.")
    parser.add_argument("--model", type=str, default=None, help="Model name to use with --predict (defaults to champion).")
    parser.add_argument("--out", type=str, default="predictions.csv", help="Output CSV path for --predict.")
    parser.add_argument("--pack", type=str, default=None, help="Create portable zip bundle at given path.")
    parser.add_argument("--unpack", type=str, default=None, help="Unpack portable zip bundle into current workspace.")

    args = parser.parse_args()

    if args.unpack:
        files = unpack_artifacts_bundle(args.unpack, project_root=".")
        print(f"Unpacked {len(files)} files from {args.unpack}.")
        return

    if args.pack:
        out_zip = pack_artifacts_bundle(".", zip_path=args.pack)
        size_mb = out_zip.stat().st_size / (1024 * 1024)
        print(f"Packed portable bundle to {out_zip} ({size_mb:.2f} MB).")
        return

    if args.predict:
        manifest = load_manifest(args.artifacts_dir)
        model_name = args.model or manifest["champion_model_by_iw_oof_nested"]
        loaded = load_all_model_artifacts(args.artifacts_dir, stage=args.stage, verify_checksums=True)
        base_models = {k: v for k, v in loaded.items() if v.ensemble_meta is None}
        df_in = pd.read_csv(args.predict)
        probs, preds = predict_with_artifact(
            loaded[model_name], df_in, base_artifacts=base_models, return_binary=True
        )
        df_out = df_in.copy()
        df_out["pred_prob_hong_hoc"] = probs
        df_out["pred_hong_hoc"] = preds
        df_out.to_csv(args.out, index=False)
        print(f"Saved {len(df_out)} live predictions from '{model_name}' to {args.out}.")
        return

    # Default action: verify saved artifacts
    df_ver = verify_saved_artifacts(
        artifacts_dir=args.artifacts_dir,
        dataset_dir=args.dataset_dir,
        stage=args.stage,
        evaluate_holdout=True,
    )
    print(df_ver.to_string(index=False))
    if not bool(df_ver["reproducible_ok"].all()):
        sys.exit(1)


if __name__ == "__main__":
    cli_main()

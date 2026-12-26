"""Publication-grade plots for Architecture Diagram, Shift Ablation, PR Curves, and Final Leaderboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from mle.data import HoldoutVault
from mle.tuning import TunedModelArtifact


def plot_pipeline_architecture(
    summary: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render an accurate, up-to-date architectural diagram strictly matching `src/mle/`."""
    fig, ax = plt.subplots(figsize=(16.5, 10.2), dpi=160)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    # Header banner
    header = mpatches.FancyBboxPatch(
        (1.0, 90.0), 98.0, 8.8, boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#0f172a", edgecolor="#1e293b", linewidth=1.5
    )
    ax.add_patch(header)
    ax.text(3.0, 95.8, "CNC PREDICTIVE MAINTENANCE — END-TO-END LEAK-FREE ML PIPELINE",
            color="white", fontsize=14.5, fontweight="bold", va="center")
    ax.text(3.0, 92.2,
            "Domain Shift: Line A (14k) → Line B (6k)  |  CLI: python -m mle.run_pipeline --mode [fast|full]",
            color="#cbd5e1", fontsize=8.8, va="center")

    bayes_f1 = (
        summary.get("leak_free_bayes_ceiling_line_b", {}).get("expected_bayes_f1_line_b", 0.7862)
        if summary
        else 0.7862
    )
    if summary:
        mode = summary.get("pipeline_mode", "FULL")
        accel = summary.get("accelerator", "CPU")
        top_e = summary.get("highest_test_leaderboard_entry", {})
        champ = summary.get("selected_champion_by_iw_oof", {})
        champ_short = (
            str(champ.get("name", "N/A"))
            .replace("LogisticRegression_CompactPhase", "LogReg_CompactPhase")
            .replace("LogisticRegression_Spline", "LogReg_Spline")
        )
        top_short = (
            str(top_e.get("base_name", "N/A"))
            .replace("LogisticRegression_CompactPhase", "LogReg_CompactPhase")
            .replace("LogisticRegression_Spline", "LogReg_Spline")
        )
        badge_txt = (
            f"{mode} RUN ({accel})  |  Bayes ~{bayes_f1:.4f}\n"
            f"Top Test F1: {top_e.get('f1', 0.0):.4f} ({top_short})\n"
            f"IW-OOF Champ: {champ.get('test_f1', 0.0):.4f} ({champ_short})"
        )
    else:
        badge_txt = "ZERO DATA LEAKAGE ARCHITECTURE\n8 Base Models + 2 Ensembles\nPortable Cross-Machine Artifacts"

    badge = mpatches.FancyBboxPatch(
        (67.5, 90.8), 30.6, 7.2, boxstyle="round,pad=0.2,rounding_size=0.9",
        facecolor="#1e3a8a", edgecolor="#60a5fa", linewidth=1.2
    )
    ax.add_patch(badge)
    ax.text(82.8, 94.4, badge_txt, color="white", fontsize=7.6, fontweight="bold", ha="center", va="center")

    # Zero-Leakage Zone container
    zone = mpatches.FancyBboxPatch(
        (1.0, 26.5), 76.5, 61.5, boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#eff6ff", edgecolor="#3b82f6", linewidth=1.8, linestyle="--"
    )
    ax.add_patch(zone)
    ax.text(2.5, 86.2, "ZERO-LEAKAGE DEVELOPMENT ZONE (Only X_train, y_train, and UNLABELED X_test allowed — y_test sealed)",
            color="#1d4ed8", fontsize=9.2, fontweight="bold", va="center")

    # Blind Holdout Barrier (Right sidebar)
    barrier = mpatches.FancyBboxPatch(
        (79.0, 26.5), 20.0, 61.5, boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#fff1f2", edgecolor="#e11d48", linewidth=1.8
    )
    ax.add_patch(barrier)
    ax.text(89.0, 86.2, "BLIND HOLDOUT BARRIER", color="#be123c", fontsize=9.2, fontweight="bold", ha="center", va="center")

    def _card(x: float, y: float, w: float, h: float, title: str, mod: str, lines: list[str],
              head_col: str, body_col: str = "white", edge_col: str = "#cbd5e1") -> None:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.8",
            facecolor=body_col, edgecolor=edge_col, linewidth=1.2
        )
        ax.add_patch(box)
        bar = mpatches.FancyBboxPatch(
            (x, y + h - 3.6), w, 3.6, boxstyle="round,pad=0.1,rounding_size=0.6",
            facecolor=head_col, edgecolor=head_col, linewidth=0.5
        )
        ax.add_patch(bar)
        ax.text(x + 0.7, y + h - 1.8, title, color="white", fontsize=7.8, fontweight="bold", va="center")
        if mod:
            ax.text(x + w - 0.7, y + h - 1.8, mod, color="#e2e8f0", fontsize=6.7, ha="right", va="center")
        y_txt = y + h - 5.4
        for ln in lines:
            ax.text(x + 0.9, y_txt, ln, color="#1e293b", fontsize=7.4, va="top")
            y_txt -= 2.85

    # Row 1 inside Zero-Leakage Zone
    _card(2.2, 60.5, 23.6, 23.5, "Stage 1: Ingest & EDA", "data / eda.py", [
        "• Loads train (14k) & test (6k) CSVs",
        "• Seals y_test in HoldoutVault(locked=True)",
        "• Descriptive, Pearson & MI profiling",
        "• Dynamic Train-only phase cutpoints",
        "  (zero hardcoded EDA constants)",
        "• Outputs: Tables 01_* & Figs 01–04",
    ], head_col="#0284c7", edge_col="#38bdf8")

    _card(27.4, 60.5, 23.6, 23.5, "Stage 2: Physics & Phase Gates", "features.py", [
        "• CNCMechanicalFeatureTransformer (in-fold):",
        "  ΔT, P=τ·ω, overstrain, alternating 2D HDF",
        "  & pooled grade-offset OSF cutpoints",
        "• Hard + soft gates & monotone map (+1/0)",
        "• PortablePiecewiseBasis (no SciPy BSpline)",
        "• Feature & SMOTE vs class_weight CV",
    ], head_col="#0d9488", edge_col="#2dd4bf")

    _card(52.6, 60.5, 23.6, 23.5, "Stage 3: Shift & Density Ratios", "shift.py", [
        "• Quantile PSI & KS-Test across features",
        "• 5-Fold OOF Drift Classifier (AUC + Perm)",
        "• Density Ratio w_phys(x) = P_test / P_train",
        "• Shimodaira Tempered w_phys^0.35 (ESS ~94%)",
        f"• Leak-free Bayes F1 ceiling (~{bayes_f1:.4f})",
        "• Outputs: Tables 03_* & Fig 05",
    ], head_col="#2563eb", edge_col="#60a5fa")

    # Row 2 inside Zero-Leakage Zone
    _card(2.2, 29.0, 23.6, 27.0, "Stage 4: Round-1 CV", "models / tuning.py", [
        "• Before Shift Handling (raw + physics)",
        "• 8 base models across 4 distinct families:",
        "  Linear, Bagging (RF, ET), GBDT (XGB,",
        "  LGBM, CatBoost, HistGB), PyTorch ResNet",
        "• RandomizedSearchCV + StratifiedKFold",
        "• Separate OOF split seed (SEED+101)",
        "• Outputs: Table 04_round1_oof_summary",
    ], head_col="#4f46e5", edge_col="#818cf8")

    _card(27.4, 29.0, 23.6, 27.0, "Stage 5: OOF Error Analysis", "error_analysis.py", [
        "• Strictly on 14k OOF predictions",
        "• 7 exclusive CNC strata + Reducible vs.",
        "  Irreducible Bayes-floor decomposition",
        "• 10-bin ECE, w_raw cohorts vs Bayes F1",
        "• Strict cross-family reducible recovery",
        "  (motivates monotone, IW-Brier & Ensembles)",
        "• Outputs: Tables 05_* & Fig 06",
    ], head_col="#7c3aed", edge_col="#a78bfa")

    _card(52.6, 29.0, 23.6, 27.0, "Stage 6: Round-2 & Ens.", "experiments_round2.py", [
        "• Causal pruning (drop T_air/T_proc/shift)",
        "• Monotone (+1) GBDTs + Compact LR + DNN",
        "• IW-NegBrier RandomizedSearchCV",
        "• Aligned-fold Brier-gated Calibration",
        "• Bootstrap-Plateau + Lipton–Elkan τ*",
        "• Proper-Scoring Simplex & LogitStack",
        "• Controlled Shift-Ablation (reuses R1/R2)",
    ], head_col="#9333ea", edge_col="#c084fc")

    # Right sidebar cards (HoldoutVault + Artifact Save)
    _card(80.2, 57.5, 17.6, 26.5, "HoldoutVault", "LOCKED", [
        "• Seals 6,000 y_test labels",
        "• access_log = []",
        "• Premature read raises",
        "  RuntimeError immediately",
        "• Verified by unit tests in",
        "  tests/test_no_leakage.py",
        "• Unlocked ONCE at Stage 7",
    ], head_col="#be123c", body_col="#ffffff", edge_col="#fda4af")

    _card(80.2, 29.0, 17.6, 25.0, "Portable Artifacts", "artifacts.py", [
        "Saved BEFORE vault unlock:",
        "• outputs/models/round1&2/",
        "• manifest.json (SHA-256)",
        "• CPU-safe PyTorch state_dict",
        "• Pure-NumPy piecewise basis",
        "• assert vault.is_locked",
    ], head_col="#b45309", body_col="#fffbeb", edge_col="#fcd34d")

    # Bottom Row: Stage 7 & Automated Deliverables
    _card(1.0, 2.2, 51.0, 20.5, "Stage 7: Final Blind Holdout Evaluation on Line B (One-Time Unlock)", "run_pipeline.py", [
        "• Unlocks HoldoutVault ONCE after all models, calibrators, ensembles, and τ* are persisted to disk",
        "• Evaluates frozen predictions on Line B (test.csv, N=6,000): Shift Ablation, Round-1 vs Round-2 Leaderboard",
        "• Plots Precision-Recall curves (with Bayes ceiling reference) & saves outputs/tables/07_* + Figs 07–08",
        "• Writes outputs/pipeline_summary.json as the single source of truth for report & notebook synchronization",
    ], head_col="#047857", body_col="#ecfdf5", edge_col="#34d399")

    _card(53.8, 2.2, 45.2, 20.5, "Synchronized Deliverables & Cross-Machine Verification", "OUTPUTS", [
        "• Executive Report (report_generator.py): bao_cao_tom_tat.md synced to pipeline_summary.json",
        "• Unified Notebook (build_notebook.py): bai_tap_cuoi_khoa_Nhom02.ipynb (Colab GPU + Local)",
        "• Cross-Machine CLI: --pack / --unpack / --verify (max_abs_prob_diff < 1e-4) / --predict",
        "• Automated Verification: python -m unittest discover -s tests -v (leakage, monotonicity, portability)",
    ], head_col="#334155", body_col="#f1f5f9", edge_col="#94a3b8")

    # Flow arrows
    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.8, color="#2563eb")
    ax.annotate("", xy=(27.3, 72.0), xytext=(25.9, 72.0), arrowprops=arrow_kw)
    ax.annotate("", xy=(52.5, 72.0), xytext=(51.1, 72.0), arrowprops=arrow_kw)
    ax.annotate("", xy=(14.0, 56.2), xytext=(64.4, 60.4), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.5, color="#4f46e5", connectionstyle="arc3,rad=0.06"))
    ax.annotate("", xy=(27.3, 42.5), xytext=(25.9, 42.5), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.8, color="#7c3aed"))
    ax.annotate("", xy=(52.5, 42.5), xytext=(51.1, 42.5), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.8, color="#9333ea"))
    ax.annotate("", xy=(80.1, 41.5), xytext=(76.3, 41.5), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.8, color="#b45309"))
    ax.annotate("", xy=(26.5, 22.9), xytext=(64.4, 28.9), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=2.0, color="#047857"))
    ax.annotate("", xy=(53.7, 12.5), xytext=(52.1, 12.5), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.8, color="#334155"))

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_shift_ablation_comparison(
    ablation_test_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Before-vs-After Shift Adaptation F1 and PR-AUC progression with clean shared top legend."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 2, figsize=(17.8, 6.8))

    sns.barplot(
        data=ablation_test_df,
        y="shift_config",
        x="test_f1",
        hue="model",
        ax=axes[0],
        palette="viridis",
    )
    axes[0].set_xlim(0.35, min(0.95, ablation_test_df["test_f1"].max() + 0.08))
    axes[0].set_title("Xử lý Distribution Shift:\nF1-Score trên Dây chuyền B (Test)", fontweight="bold")
    axes[0].set_xlabel("F1-Score trên Test (Dây chuyền B)")
    axes[0].set_ylabel("Cấu hình Xử lý Shift")

    sns.barplot(
        data=ablation_test_df,
        y="shift_config",
        x="test_pr_auc",
        hue="model",
        ax=axes[1],
        palette="viridis",
    )
    axes[1].set_xlim(0.35, min(0.95, ablation_test_df["test_pr_auc"].max() + 0.08))
    axes[1].set_title("Xử lý Distribution Shift:\nAUC-PR trên Dây chuyền B (Test)", fontweight="bold")
    axes[1].set_xlabel("AUC-PR (Average Precision) trên Test")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])

    # Single shared legend above both panels so bottom bars are never occluded
    handles, labels = axes[0].get_legend_handles_labels()
    if axes[0].get_legend() is not None:
        axes[0].get_legend().remove()
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.03),
        ncol=len(labels),
        fontsize=9.5,
        frameon=True,
        title="Đại diện họ mô hình",
        title_fontsize=9.5,
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig


def plot_precision_recall_curves_and_leaderboard(
    r1_test_df: pd.DataFrame,
    r2_test_df: pd.DataFrame,
    r2_artifacts: list[TunedModelArtifact],
    vault: HoldoutVault,
    save_path: str | Path | None = None,
    bayes_ceiling_f1: float | None = None,
) -> plt.Figure:
    """Plot Precision-Recall curves on Test alongside clean R1 vs R2 F1 leaderboard (non-overlapping legends)."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 2, figsize=(18.2, 7.6))

    # Panel 1: Precision-Recall Curves on Line B (Test)
    ax = axes[0]
    f_scores = np.linspace(0.4, 0.85, 5)
    for f_val in f_scores:
        r_grid = np.linspace(0.05, 1.0, 200)
        p_grid = (f_val * r_grid) / np.maximum(2 * r_grid - f_val, 1e-6)
        valid = (p_grid > 0) & (p_grid <= 1.0)
        ax.plot(r_grid[valid], p_grid[valid], color="gray", alpha=0.25, linestyle=":", linewidth=1.1)
        if np.any(valid):
            ax.annotate(f"F1={f_val:.2f}", xy=(0.94, p_grid[valid][-1]), fontsize=7.5, color="gray")

    highlight_names = [
        "LogisticRegression_CompactPhase",
        "LogisticRegression_Spline",
        "RandomForest",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "HistGradientBoosting",
        "TabularResNet_DNN",
        "MultiFamily_LogitStack_Ensemble",
        "MultiFamily_Simplex_Ensemble",
    ]
    r2_metrics_map = r2_test_df.set_index("base_name").to_dict(orient="index")

    for art in r2_artifacts:
        if art.name not in highlight_names:
            continue
        prec, rec, _ = vault.get_pr_curve(art.test_probs_unlabeled, tag=art.name)
        m_info = r2_metrics_map[art.name]
        is_ens = "Ensemble" in art.name
        lw = 2.6 if is_ens else 1.65
        ls = "-" if is_ens else "--"
        line = ax.plot(
            rec,
            prec,
            linewidth=lw,
            linestyle=ls,
            label=f"{art.name} (AP={m_info['roc_pr_auc']:.3f}, F1={m_info['f1']:.3f})",
        )[0]
        ax.scatter(
            [m_info["recall"]],
            [m_info["precision"]],
            color=line.get_color(),
            s=65 if is_ens else 38,
            edgecolor="black",
            zorder=5,
        )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("Recall (Độ nhạy phát hiện máy hỏng)")
    ax.set_ylabel("Precision (Độ chính xác cảnh báo bảo trì)")
    ax.set_title("Đường cong Precision-Recall trên Dây chuyền B (Test - Sau xử lý Shift)", fontweight="bold", pad=12)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    # Panel 2: Round-1 (Before Shift, thr=0.5) vs Round-2 (After Shift Adaptation) F1 Comparison
    ax2 = axes[1]
    r2_for_merge = r2_test_df[["base_name", "f1"]].rename(columns={"f1": "R2_After_Shift_F1"}).copy()
    r1_for_merge = r1_test_df[["base_name", "f1_at_05", "f1"]].rename(
        columns={"f1_at_05": "R1_Before_Shift_05_F1", "f1": "R1_Unweighted_OOF_Thr_F1"}
    ).copy()
    r1_to_r2_alias = {"LogisticRegression_Spline": "LogisticRegression_CompactPhase"}
    r2_for_merge["_join_key"] = r2_for_merge["base_name"]
    r1_for_merge["_join_key"] = r1_for_merge["base_name"].replace(r1_to_r2_alias)

    merged = pd.merge(
        r2_for_merge,
        r1_for_merge.drop(columns=["base_name"]),
        on="_join_key",
        how="left",
    ).sort_values("R2_After_Shift_F1", ascending=True).reset_index(drop=True)
    merged["display_label"] = merged["base_name"].replace(
        {"LogisticRegression_CompactPhase": "LogisticRegression\n(Spline → CompactPhase)"}
    )

    y_pos = np.arange(len(merged))
    h = 0.36
    has_r1 = merged["R1_Before_Shift_05_F1"].notna()

    ax2.barh(
        y_pos[has_r1] - h / 2,
        merged.loc[has_r1, "R1_Before_Shift_05_F1"],
        height=h,
        color="#8da0cb",
        edgecolor="black",
        label="Vòng 1: Trước xử lý Shift (Ngưỡng 0.5)",
    )
    r2_y = np.where(has_r1, y_pos + h / 2, y_pos)
    r2_h = np.where(has_r1, h, h * 1.15)
    bars2 = ax2.barh(
        r2_y,
        merged["R2_After_Shift_F1"],
        height=r2_h,
        color="#d95f02",
        edgecolor="black",
        label="Vòng 2: Bất biến + Monotone + Phase Gates",
    )
    for bar, val, is_r1 in zip(bars2, merged["R2_After_Shift_F1"], has_r1):
        suffix = "" if is_r1 else " (V2 Ens)"
        ax2.text(
            val + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}{suffix}",
            va="center",
            fontsize=8.3,
            fontweight="bold",
        )

    if bayes_ceiling_f1 is not None and np.isfinite(bayes_ceiling_f1):
        ax2.axvline(
            float(bayes_ceiling_f1),
            color="crimson",
            linestyle="--",
            linewidth=1.8,
            label=f"Trần Bayes kỳ vọng (~{bayes_ceiling_f1:.4f})",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(merged["display_label"])
    ax2.set_xlim(0.0, min(1.02, max(merged["R2_After_Shift_F1"].max(), bayes_ceiling_f1 or 0.0) + 0.19))
    ax2.set_xlabel("F1-Score trên Dây chuyền B (Test)")
    ax2.set_title("Bảng xếp hạng F1-Score: Trước vs Sau Xử lý Shift & Tối ưu Vòng 2", fontweight="bold", pad=36)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=8.0,
        frameon=True,
    )

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig

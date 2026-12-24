"""Exploratory Data Analysis (EDA) and CNC Machinery Domain Profiling (Leak-Free)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from mle import PRODUCT_ORDER, RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS, SEED, SHIFT_ORDER

FEATURE_LABELS_VI: dict[str, str] = {
    "nhiet_do_moi_truong": "Nhiệt độ môi trường (K)",
    "nhiet_do_quy_trinh": "Nhiệt độ quy trình (K)",
    "toc_do_quay": "Tốc độ quay trục chính (rpm)",
    "momen_xoan": "Mômen xoắn (Nm)",
    "do_mon_dao": "Độ mòn dao tích luỹ (phút)",
    "delta_T": "Chênh lệch nhiệt độ ΔT (K)",
    "power_W": "Công suất cơ học P (W)",
    "overstrain": "Ứng suất mỏi - mòn (phút·Nm)",
    "loai_san_pham": "Hạng chất lượng SP (L/M/H)",
    "loai_san_pham_ord": "Hạng chất lượng SP (L=0, M=1, H=2)",
    "ca_lam_viec": "Ca làm việc",
    "hong_hoc": "Hỏng hóc (0/1)",
}


def add_basic_domain_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless physical quantities derived purely from row-level Newtonian/thermal equations."""
    df = X.copy()
    df["delta_T"] = np.round(df["nhiet_do_quy_trinh"] - df["nhiet_do_moi_truong"], 6)
    df["omega_rad_s"] = df["toc_do_quay"] * (2.0 * np.pi / 60.0)
    df["power_W"] = df["momen_xoan"] * df["omega_rad_s"]
    df["overstrain"] = df["do_mon_dao"] * df["momen_xoan"]
    df["loai_san_pham_ord"] = df["loai_san_pham"].map({"L": 0.0, "M": 1.0, "H": 2.0}).fillna(1.0)
    return df


def compute_descriptive_comparison(X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    """Compare descriptive statistics of numeric features between Line A (Train) and Line B (X_test)."""
    tr_phys = add_basic_domain_columns(X_train)
    te_phys = add_basic_domain_columns(X_test)
    cols = RAW_NUMERIC_COLS + ["delta_T", "power_W", "overstrain"]

    rows: list[dict[str, Any]] = []
    for col in cols:
        s_tr = tr_phys[col]
        s_te = te_phys[col]
        pooled_sd = np.sqrt(0.5 * (s_tr.var(ddof=1) + s_te.var(ddof=1)))
        smd = (s_te.mean() - s_tr.mean()) / max(pooled_sd, 1e-9)
        rows.append(
            {
                "feature": col,
                "mo_ta": FEATURE_LABELS_VI.get(col, col),
                "loai": "Gốc (Sensor)" if col in RAW_NUMERIC_COLS else "Cơ học (Engineered)",
                "train_mean": float(s_tr.mean()),
                "train_std": float(s_tr.std()),
                "train_median": float(s_tr.median()),
                "train_min": float(s_tr.min()),
                "train_max": float(s_tr.max()),
                "test_mean": float(s_te.mean()),
                "test_std": float(s_te.std()),
                "test_median": float(s_te.median()),
                "test_min": float(s_te.min()),
                "test_max": float(s_te.max()),
                "mean_diff": float(s_te.mean() - s_tr.mean()),
                "pct_mean_shift": float((s_te.mean() - s_tr.mean()) / max(abs(s_tr.mean()), 1e-9) * 100.0),
                "cohen_d_smd": float(smd),
            }
        )
    return pd.DataFrame(rows)


def compute_categorical_comparison(
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame
) -> pd.DataFrame:
    """Compare categorical feature proportions (Train vs X_test) and Train failure rates."""
    rows: list[dict[str, Any]] = []
    for col, order in [("loai_san_pham", PRODUCT_ORDER), ("ca_lam_viec", SHIFT_ORDER)]:
        tr_freq = X_train[col].value_counts(normalize=True)
        te_freq = X_test[col].value_counts(normalize=True)
        tr_cnt = X_train[col].value_counts()
        te_cnt = X_test[col].value_counts()
        fail_by_cat = y_train.groupby(X_train[col]).mean()
        for val in order:
            rows.append(
                {
                    "feature": col,
                    "category": val,
                    "train_count": int(tr_cnt.get(val, 0)),
                    "train_pct": float(tr_freq.get(val, 0.0) * 100.0),
                    "test_count": int(te_cnt.get(val, 0)),
                    "test_pct": float(te_freq.get(val, 0.0) * 100.0),
                    "diff_pct_pt": float((te_freq.get(val, 0.0) - tr_freq.get(val, 0.0)) * 100.0),
                    "train_failure_rate_pct": float(fail_by_cat.get(val, 0.0) * 100.0),
                }
            )
    return pd.DataFrame(rows)


def compute_feature_target_associations(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Compute Pearson, Spearman, and non-linear Mutual Information against y_train on Train only."""
    tr_phys = add_basic_domain_columns(X_train)
    cols = RAW_NUMERIC_COLS + ["delta_T", "power_W", "overstrain", "loai_san_pham_ord"]
    X_num = tr_phys[cols]
    mi = mutual_info_classif(X_num, y_train, random_state=SEED, n_neighbors=5)

    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(cols):
        r_p, p_p = stats.pearsonr(X_num[col], y_train)
        r_s, p_s = stats.spearmanr(X_num[col], y_train)
        rows.append(
            {
                "feature": col,
                "mo_ta": FEATURE_LABELS_VI.get(col, col),
                "pearson_r": float(r_p),
                "pearson_p": float(p_p),
                "spearman_rho": float(r_s),
                "spearman_p": float(p_s),
                "mutual_info": float(mi[idx]),
            }
        )
    return pd.DataFrame(rows).sort_values("mutual_info", ascending=False).reset_index(drop=True)


def plot_target_and_categoricals(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot target imbalance on Line A and categorical distributions (Line A vs Line B)."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Target Imbalance
    counts = y_train.value_counts().reindex([0, 1])
    pcts = counts / len(y_train) * 100.0
    bars = axes[0].bar(
        ["0: Bình thường", "1: Hỏng hóc"],
        counts.values,
        color=["#2b5c8f", "#d95f02"],
        edgecolor="black",
        alpha=0.9,
    )
    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 220,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, counts.max() * 1.18)
    axes[0].set_title("Mất cân bằng biến mục tiêu (Train - Dây chuyền A)", fontweight="bold")
    axes[0].set_ylabel("Số lượng mẫu")

    # Panel 2 & 3: Categorical comparisons + Train failure rate overlay
    for ax, (col, order, title) in zip(
        axes[1:],
        [
            ("loai_san_pham", PRODUCT_ORDER, "Phân phối Hạng sản phẩm (loai_san_pham)"),
            ("ca_lam_viec", SHIFT_ORDER, "Phân phối Ca làm việc (ca_lam_viec)"),
        ],
    ):
        tr_p = X_train[col].value_counts(normalize=True).reindex(order) * 100.0
        te_p = X_test[col].value_counts(normalize=True).reindex(order) * 100.0
        x = np.arange(len(order))
        w = 0.36
        ax.bar(x - w / 2, tr_p.values, width=w, label="Train (Dây chuyền A)", color="#2b5c8f", alpha=0.88)
        ax.bar(x + w / 2, te_p.values, width=w, label="Test (Dây chuyền B)", color="#e7298a", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_ylabel("Tỷ trọng mẫu (%)")
        ax.set_ylim(0, max(tr_p.max(), te_p.max()) * 1.25)
        ax.set_title(title, fontweight="bold")

        # Secondary axis for Train failure rate
        fail_rate = y_train.groupby(X_train[col]).mean().reindex(order) * 100.0
        ax2 = ax.twinx()
        ax2.plot(x, fail_rate.values, color="#d95f02", marker="o", linewidth=2.0, label="Tỷ lệ hỏng (Train %)")
        ax2.set_ylabel("Tỷ lệ hỏng trên Train (%)", color="#d95f02")
        ax2.set_ylim(0, 14)
        ax2.grid(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig


def plot_train_vs_test_distributions(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Visual comparison of numeric distributions between Line A (Train) and Line B (Test)."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    tr_p = add_basic_domain_columns(X_train)
    te_p = add_basic_domain_columns(X_test)
    cols = RAW_NUMERIC_COLS + ["delta_T", "power_W", "overstrain"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2))
    axes_flat = axes.ravel()

    for ax, col in zip(axes_flat, cols):
        sns.kdeplot(
            tr_p[col],
            ax=ax,
            fill=True,
            color="#2b5c8f",
            alpha=0.32,
            linewidth=2.0,
            label=f"Train A (μ={tr_p[col].mean():.1f})",
        )
        sns.kdeplot(
            te_p[col],
            ax=ax,
            fill=True,
            color="#e7298a",
            alpha=0.28,
            linewidth=2.0,
            label=f"Test B (μ={te_p[col].mean():.1f})",
        )
        ax.axvline(tr_p[col].mean(), color="#2b5c8f", linestyle="--", linewidth=1.3)
        ax.axvline(te_p[col].mean(), color="#e7298a", linestyle="--", linewidth=1.3)
        tag = "[Gốc]" if col in RAW_NUMERIC_COLS else "[Cơ học]"
        ax.set_title(f"{tag} {FEATURE_LABELS_VI.get(col, col)}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Mật độ")
        ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        "So sánh phân phối Dây chuyền A (Train) vs Dây chuyền B (Test): Biến cảm biến gốc & Biến cơ học",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig


def plot_correlation_and_mi(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Pearson correlation heatmap alongside Linear vs Non-Linear Mutual Information bars."""
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    tr_p = add_basic_domain_columns(X_train)
    cols = RAW_NUMERIC_COLS + ["delta_T", "power_W", "overstrain", "loai_san_pham_ord"]
    corr_df = tr_p[cols].copy()
    corr_df["hong_hoc"] = y_train.values

    assoc = compute_feature_target_associations(X_train, y_train)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Heatmap
    corr_mat = corr_df.corr()
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        cbar_kws={"shrink": 0.82},
        ax=axes[0],
        annot_kws={"size": 8.5},
    )
    axes[0].set_title("Ma trận tương quan Pearson (Tập Train - Dây chuyền A)", fontweight="bold")

    # Bar comparison: |Pearson r| vs Mutual Information
    y_pos = np.arange(len(assoc))
    h = 0.38
    axes[1].barh(
        y_pos - h / 2,
        assoc["mutual_info"].values,
        height=h,
        color="#d95f02",
        label="Mutual Information (Phi tuyến + Tuyến tính)",
    )
    axes[1].barh(
        y_pos + h / 2,
        assoc["pearson_r"].abs().values,
        height=h,
        color="#2b5c8f",
        label="|Pearson r| (Chỉ tuyến tính)",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(assoc["feature"].values)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Độ mạnh liên hệ với nhãn hong_hoc")
    axes[1].set_title("So sánh Tín hiệu Phi tuyến (MI) vs Tuyến tính (|r|)", fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig


def plot_cnc_failure_mechanisms(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Visualize the 4 underlying CNC mechanical failure regimes learned dynamically from Train."""
    from mle.features import CNCMechanicalFeatureTransformer

    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    tr = add_basic_domain_columns(X_train)
    tr["hong_hoc"] = y_train.values
    te = add_basic_domain_columns(X_test)

    tf = CNCMechanicalFeatureTransformer(drop_raw_temperatures=True, include_regime_margins=True)
    tf.fit(X_train, y_train.to_numpy(dtype=int))
    wear_c = float(tf.wear_crit_)
    dt_c = float(tf.hdf_dt_crit_)
    rpm_c = float(tf.hdf_rpm_crit_)
    pw_lo = float(tf.power_low_crit_)
    pw_hi = float(tf.power_high_crit_)
    os_map = {k: float(v) for k, v in tf.os_crit_by_grade_.items()}

    neg = tr[tr["hong_hoc"] == 0].sample(n=min(3000, (y_train == 0).sum()), random_state=SEED)
    pos = tr[tr["hong_hoc"] == 1]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))

    # 1. Heat Dissipation Failure (delta_T vs toc_do_quay)
    ax = axes[0, 0]
    ax.scatter(neg["toc_do_quay"], neg["delta_T"], s=10, alpha=0.22, color="#2b5c8f", label="Train: Bình thường")
    ax.scatter(pos["toc_do_quay"], pos["delta_T"], s=18, alpha=0.65, color="#d95f02", label="Train: Hỏng hóc")
    ax.axvline(rpm_c, color="crimson", linestyle="--", linewidth=1.6)
    ax.axhline(dt_c, color="crimson", linestyle="--", linewidth=1.6)
    ax.fill_between(
        [1150, rpm_c],
        5.0,
        dt_c,
        color="crimson",
        alpha=0.12,
        label=f"Vùng HDF học từ Train (ΔT≤{dt_c:.2f} & rpm≤{rpm_c:.1f})",
    )
    ax.set_xlim(1150, 2250)
    ax.set_ylim(5.2, 14.2)
    ax.set_xlabel("Tốc độ quay trục chính toc_do_quay (rpm)")
    ax.set_ylabel("Chênh lệch nhiệt độ ΔT = T_proc - T_air (K)")
    ax.set_title("Cơ chế 1: Hỏng do Tản nhiệt kém (Heat Dissipation Failure)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # 2. Power Failure (toc_do_quay vs momen_xoan + iso-power hyperbolas)
    ax = axes[0, 1]
    ax.scatter(neg["toc_do_quay"], neg["momen_xoan"], s=10, alpha=0.22, color="#2b5c8f", label="Train: Bình thường")
    ax.scatter(pos["toc_do_quay"], pos["momen_xoan"], s=18, alpha=0.65, color="#d95f02", label="Train: Hỏng hóc")
    rpm_grid = np.linspace(1160, 2300, 300)
    omega_grid = rpm_grid * 2.0 * np.pi / 60.0
    ax.plot(rpm_grid, pw_lo / omega_grid, color="purple", linestyle="--", linewidth=2.0, label=f"Biên P ≤ {pw_lo:,.1f} W (Hụt tải)")
    ax.plot(rpm_grid, pw_hi / omega_grid, color="crimson", linestyle="--", linewidth=2.0, label=f"Biên P ≥ {pw_hi:,.1f} W (Quá tải)")
    # Overlay Test mean shift arrow with clean white background box
    ax.annotate(
        "Dịch chuyển tâm Test B",
        xy=(te["toc_do_quay"].mean(), te["momen_xoan"].mean()),
        xytext=(tr["toc_do_quay"].mean() - 180, tr["momen_xoan"].mean() + 18),
        arrowprops={"arrowstyle": "->", "color": "#c51b7d", "lw": 2.3},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#c51b7d", "alpha": 0.9},
        fontsize=9.2,
        fontweight="bold",
        color="#c51b7d",
    )
    ax.set_xlim(1160, 2300)
    ax.set_ylim(0, 82)
    ax.set_xlabel("Tốc độ quay trục chính toc_do_quay (rpm)")
    ax.set_ylabel("Mômen xoắn momen_xoan (Nm)")
    ax.set_title("Cơ chế 2: Hỏng Công suất cơ học P = τ·ω (Biên chữ U phi tuyến)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # 3. Tool Wear Failure curve (fine binning near learned wear_crit_)
    ax = axes[1, 0]
    bins_w = sorted(set([0, 50, 100, 150, 180, 200, 215, 230, 238, 242, round(wear_c, 2), 246, 250, 255]))
    w_grp = tr.groupby(pd.cut(tr["do_mon_dao"], bins=bins_w, right=False), observed=False)["hong_hoc"].agg(["count", "mean"])
    valid_w = w_grp[w_grp["count"] >= 3]
    centers = [0.5 * (iv.left + iv.right) for iv in valid_w.index]
    ax.plot(centers, valid_w["mean"] * 100.0, marker="o", linewidth=2.4, color="#d95f02")
    ax.axvline(wear_c, color="crimson", linestyle="--", linewidth=1.6, label=f"Ngưỡng TWF học từ Train: {wear_c:.2f} phút")
    ax.set_xlabel("Độ mòn dao tích luỹ do_mon_dao (phút)")
    ax.set_ylabel("Tỷ lệ hỏng thực nghiệm trên Train (%)")
    ax.set_title("Cơ chế 3: Hỏng do Hao mòn dao tới hạn (Tool Wear Failure)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9, frameon=True)

    # 4. Overstrain by product quality (L / M / H)
    ax = axes[1, 1]
    os_bins = [0, 6000, 9000, 11000, 12500, 12800, 13400, 13850, 14500, 19000]
    palette = {"L": "#1b9e77", "M": "#7570b3", "H": "#e7298a"}
    mask_other = (
        (tr["do_mon_dao"] >= wear_c)
        | ((tr["delta_T"] <= dt_c) & (tr["toc_do_quay"] <= rpm_c))
        | (tr["power_W"] <= pw_lo)
        | (tr["power_W"] >= pw_hi)
    )
    tr_clean_os = tr[~mask_other]
    for grade in PRODUCT_ORDER:
        sub = tr_clean_os[tr_clean_os["loai_san_pham"] == grade]
        grp = sub.groupby(pd.cut(sub["overstrain"], bins=os_bins), observed=False)["hong_hoc"].agg(["count", "mean"])
        valid = grp[grp["count"] >= 2]
        c_pts = [0.5 * (iv.left + iv.right) for iv in valid.index]
        ax.plot(
            c_pts,
            valid["mean"] * 100.0,
            marker="s",
            linewidth=2.2,
            color=palette[grade],
            label=f"Hạng {grade} (n={len(sub):,}, ngưỡng={os_map[grade]:,.0f})",
        )
        ax.axvline(os_map[grade], color=palette[grade], linestyle=":", linewidth=1.2, alpha=0.85)
    ax.set_xlabel("Ứng suất mỏi tích luỹ: do_mon_dao × momen_xoan (phút·Nm)")
    ax.set_ylabel("Tỷ lệ hỏng riêng phần (%)")
    ax.set_title("Cơ chế 4: Quá tải căng thẳng (Overstrain) theo Hạng sản phẩm L/M/H", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig

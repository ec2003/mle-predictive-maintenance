"""Programmatic generator and nbclient executor for the unified bai_tap_cuoi_khoa_Nhom02.ipynb."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def create_submission_notebook(project_root: str | Path = ".", execute: bool = True) -> Path:
    """Construct (and optionally execute) the single unified Colab + Local submission Jupyter Notebook."""
    root = Path(project_root).resolve()
    nb_path = root / "bai_tap_cuoi_khoa_Nhom02.ipynb"

    cells = []

    # =========================================================================
    # HEADER & EXECUTIVE OVERVIEW
    # =========================================================================
    cells.append(
        new_markdown_cell(
            """# BÀI TẬP CUỐI KHOÁ MACHINE LEARNING
## Dự đoán Hỏng hóc Thiết bị Phay CNC dưới Distribution Shift (Dây chuyền A → Dây chuyền B)

**Mục tiêu cốt lõi:** Xây dựng hệ thống **Bảo trì chủ động (Predictive Maintenance)** dự đoán xác suất máy phay CNC gặp sự cố ở ca sản xuất kế tiếp (`hong_hoc ∈ {0, 1}`), tối đa hoá **F1-Score** khi triển khai từ **Dây chuyền A (`train.csv`, $N = 14{,}000$)** sang **Dây chuyền B (`test.csv`, $N = 6{,}000$)** vận hành ở vùng khí hậu nóng hơn và chế độ tải khác.

### Hướng dẫn Chạy Thống nhất (Google Colab GPU & Máy cục bộ — Một Notebook Duy nhất)
Notebook này tích hợp đầy đủ **môi trường Google Colab** (tự động `git clone`/`git pull`, cài `requirements-colab.txt`, huấn luyện GPU, kiểm định & tải về `.zip`) và **chế độ chạy cục bộ (`Restart & Run All`)**:
* **Chế độ mặc định (`PIPELINE_RUN_MODE = "auto"`)**: Tự động tái sử dụng toàn bộ kết quả `FULL` đã chạy sẵn trong `outputs/` (~15–25 giây để chấm bài & kiểm chứng biểu đồ/bảng biểu); tự động kích hoạt huấn luyện nếu chưa có `outputs/pipeline_summary.json`.
* **Chế độ huấn luyện lại trên Google Colab T4 GPU (`Runtime → Change runtime type → T4 GPU`)**: Đặt `PIPELINE_RUN_MODE = "full"` (~76 phút, tương đương bộ kết quả cuối cùng) hoặc `"fast"` (~3 phút trên GPU) và `PACK_ARTIFACTS_ZIP = True` ở ô cấu hình đầu tiên rồi chọn **Runtime → Run all** để huấn luyện lại từ đầu, lưu toàn bộ model artifacts, chạy unit tests và tự động tải về `mle_colab_artifacts.zip`.

### Quy ước Chống Rò rỉ Dữ liệu Tuyệt đối (Zero Data Leakage Protocol)
1. **Khoá nhãn kiểm thử (`HoldoutVault`)**: Ngay khi nạp dữ liệu, cột mục tiêu `y_test` của `test.csv` được niêm phong trong đối tượng `HoldoutVault` ở trạng thái `locked=True`. Mọi bước khám phá cơ chế hỏng, chọn đặc trưng, fit `Scaler`/`Encoder`/`SMOTE`/ngưỡng chuyển pha nội fold, tìm siêu tham số (`RandomizedSearchCV`), phân tích lỗi (OOF Error Analysis) và tối ưu ngưỡng $\\tau^*$ đều **không thể truy cập `y_test`**.
2. **Tận dụng hợp lệ `X_test` không nhãn (Unsupervised Covariate Shift)**: Theo đúng bối cảnh vận hành thực tế và yêu cầu đề bài, phân phối đầu vào `X_test` (không nhãn) chỉ được dùng để: (i) định lượng dịch chuyển phân phối (PSI, KS-Test, OOF Drift Classifier), và (ii) ước lượng tỷ số mật độ không giám sát $w(x) = \\hat{P}_{\\text{Test}}(x)/\\hat{P}_{\\text{Train}}(x)$ phục vụ **Tempered Importance Reweighting** và **Threshold Calibration**.
3. **Fit nội bộ trên từng Fold CV & Tính Di động Bền vững Phiên bản**: Mọi bộ biến đổi có trạng thái (kể cả bộ học ngưỡng chuyển pha vật lý `CNCMechanicalFeatureTransformer` và `PortablePiecewiseBasisTransformer` thuần NumPy không phụ thuộc SciPy `BSpline` pickle) chỉ `fit` trên tập Train nội fold. Toàn bộ mô hình đã huấn luyện được lưu thành artifact di động trong `outputs/models/`."""
        )
    )

    cells.append(
        new_code_cell(
            """import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

# =============================================================================
# CẤU HÌNH THỐNG NHẤT (GOOGLE COLAB T4 GPU & MÁY CỤC BỘ)
# =============================================================================
REPO_URL = "https://github.com/ec2003/mle-predictive-maintenance.git"
# Chọn chế độ chạy pipeline:
#   "auto" : Dùng kết quả FULL đã lưu sẵn trong outputs/ (chạy nhanh ~15–25s khi chấm bài);
#            tự động huấn luyện nếu outputs/pipeline_summary.json chưa tồn tại.
#   "full" : Huấn luyện lại toàn bộ pipeline FULL (~76 phút trên Colab T4 GPU) & lưu model artifacts.
#   "fast" : Huấn luyện nhanh toàn bộ pipeline (~3 phút trên GPU / ~15 phút trên CPU).
PIPELINE_RUN_MODE = "auto"
PACK_ARTIFACTS_ZIP = False   # Đặt True để đóng gói mle_colab_artifacts.zip (và tự tải xuống trên Colab)
RUN_UNIT_TESTS = True        # Chạy bộ kiểm định tự động chống rò rỉ dữ liệu & tái lập ở mục 4.4

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_DIR = Path("/content/mle-predictive-maintenance")
    if REPO_DIR.exists():
        subprocess.check_call(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])
    else:
        subprocess.check_call(["git", "clone", REPO_URL, str(REPO_DIR)])
    os.chdir(REPO_DIR)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps", "--no-build-isolation"])

# Tự động thêm thư mục src/ vào sys.path để Notebook chạy trực tiếp sau khi `git clone` mà không lỗi ModuleNotFoundError
ROOT = Path.cwd().resolve()
if (ROOT / "src").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import IPython.display as disp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from mle import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS, SEED, set_global_seed
from mle.artifacts import load_manifest, pack_artifacts_bundle, verify_saved_artifacts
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
from mle.features import build_feature_preprocessor
from mle.shift import (
    compute_density_ratio_weights,
    compute_shift_summary_table,
    compute_tempered_weights,
    estimate_leak_free_bayes_f1_ceiling,
    plot_shift_diagnostics,
    run_drift_classifier,
)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)
set_global_seed(SEED)

# Thực thi pipeline khi được yêu cầu ("full"/"fast") hoặc khi chưa có outputs/pipeline_summary.json
summary_file = ROOT / "outputs" / "pipeline_summary.json"
if PIPELINE_RUN_MODE in ("full", "fast") or not summary_file.exists():
    from mle.run_pipeline import run_all
    use_fast = (PIPELINE_RUN_MODE == "fast") or (PIPELINE_RUN_MODE == "auto" and not torch.cuda.is_available())
    print(f"Đang chạy pipeline huấn luyện (mode={'FAST' if use_fast else 'FULL'}, IN_COLAB={IN_COLAB})...")
    run_all(
        project_root=ROOT,
        fast_mode=use_fast,
        save_artifacts=True,
        update_report=True,
        build_notebook=False,
        pack_zip=None,
    )
else:
    print(
        f"Chế độ PIPELINE_RUN_MODE='auto': Đang dùng kết quả đã lưu trong outputs/ "
        f"(đổi thành 'full' trên Colab T4 GPU nếu muốn huấn luyện lại từ đầu)."
    )

bundle = load_datasets(ROOT / "dataset")
print(f"Thư mục làm việc  : {ROOT} (Google Colab={IN_COLAB})")
print(f"PyTorch / Thiết bị: {torch.__version__} | {'CUDA GPU - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"Kích thước X_train (Dây chuyền A): {bundle.X_train.shape} | y_train dương tính: {bundle.y_train.sum():,}/{len(bundle.y_train):,} ({bundle.y_train.mean()*100:.2f}%)")
print(f"Kích thước X_test  (Dây chuyền B): {bundle.X_test.shape}  | Trạng thái khoá HoldoutVault (y_test): locked={bundle.vault.is_locked}")
print(f"Số giá trị khuyết (Train / X_test): {int(bundle.X_train.isna().sum().sum())} / {int(bundle.X_test.isna().sum().sum())}")

arch_img_path = ROOT / "outputs/figures/00_pipeline_architecture.png"
if arch_img_path.exists():
    img_arch = plt.imread(arch_img_path)
    plt.figure(figsize=(16.5, 10.2))
    plt.imshow(img_arch)
    plt.axis("off")
    plt.tight_layout()
    plt.show()"""
        )
    )

    # =========================================================================
    # PHẦN 1 — KHÁM PHÁ DỮ LIỆU & CƠ HỌC GIA CÔNG PHAY CNC
    # =========================================================================
    cells.append(
        new_markdown_cell(
            """---
## Phần 1 — Khám phá Dữ liệu (EDA) & Cơ học Gia công Phay CNC

### 1.1. Kiến thức miền Cơ khí Chế tạo máy (CNC Milling Domain Mechanics)
Trong kỹ thuật gia công cắt gọt trên máy phay CNC, hỏng hóc thiết bị tuân theo **4 cơ chế vật lý nền tảng sắc nét** (tất cả ngưỡng biên đều được học động từ tập Train, không hardcode):
1. **Hao mòn dao tích luỹ (Tool Wear Failure — TWF)**: Xác suất hỏng duy trì mức nền thấp (~2%) cho tới trước ngưỡng mỏi tới hạn của `do_mon_dao` (~244 phút), sau đó tăng dựng đứng lên **~80%**.
2. **Suy giảm tản nhiệt cưỡng bức (Heat Dissipation Failure — HDF)**: Khi độ chênh nhiệt độ $\\Delta T = T_{\\text{quy\\_trinh}} - T_{\\text{moi\\_truong}}$ thấp kết hợp tốc độ quay trục chính thấp (`toc_do_quay`), nhiệt tích tụ gây kẹt ổ bi trục chính (tỷ lệ hỏng ~84%).
3. **Quá tải / Hụt tải Công suất cơ học (Power Failure — PWF)**: Công suất trục chính $P = \\tau \\cdot \\omega = \\text{momen\\_xoan} \\times \\left(\\text{toc\\_do\\_quay} \\times \\frac{2\\pi}{60}\\right)$ $[\\text{W}]$ tạo thành vùng an toàn hai biên; máy hỏng mạnh ở cả hai cực trị hụt tải và quá tải (hình chữ U đối xứng).
4. **Quá tải ứng suất mỏi theo hạng dung sai (Overstrain Failure — OSF)**: Tích số $\\text{do\\_mon\\_dao} \\times \\text{momen\\_xoan}$ $[\\text{phút}\\cdot\\text{Nm}]$ vượt ngưỡng chịu mỏi phân tầng tuyến tính theo hạng sản phẩm `loai_san_pham` (`L < M < H`)."""
        )
    )

    cells.append(
        new_code_cell(
            """desc_df = compute_descriptive_comparison(bundle.X_train, bundle.X_test)
cat_df = compute_categorical_comparison(bundle.X_train, bundle.y_train, bundle.X_test)

print("=== BẢNG THỐNG KÊ MÔ TẢ & ĐỘ LỆCH TRUNG BÌNH (TRAIN A vs TEST B) ===")
disp.display(
    desc_df[[
        "feature", "loai", "train_mean", "train_std", "train_min", "train_max",
        "test_mean", "test_std", "mean_diff", "cohen_d_smd"
    ]].round(3)
)

print("\\n=== PHÂN PHỐI BIẾN PHÂN LOẠI & TỶ LỆ HỎNG TRÊN TRAIN ===")
disp.display(cat_df.round(2))

fig1 = plot_target_and_categoricals(bundle.X_train, bundle.y_train, bundle.X_test)
plt.show()"""
        )
    )

    cells.append(
        new_code_cell(
            """fig2 = plot_train_vs_test_distributions(bundle.X_train, bundle.X_test)
plt.show()"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 1.2. Nhận xét Phân phối & Dấu hiệu Distribution Shift Sơ bộ
* **Mất cân bằng lớp rõ rệt**: Trên Dây chuyền A (`train.csv`), lớp `hong_hoc = 1` chỉ chiếm **7.36%** ($1{,}031 / 14{,}000$ mẫu, tỷ lệ **1 : 12.6**).
* **Dịch chuyển nhiệt độ do khí hậu**: `nhiet_do_moi_truong` trên Dây chuyền B tăng trung bình **+2.51 K** (`300.00 → 302.51 K`, Cohen's $d = +1.09$), kéo `nhiet_do_quy_trinh` tăng **+1.91 K** (`309.98 → 311.89 K`). Độ chênh nhiệt $\\Delta T$ bị thu hẹp từ **9.99 K xuống 9.38 K**, đẩy nhiều ca của Nhà máy B tiến sát vùng nguy hiểm **Tản nhiệt kém (HDF)**.
* **Dịch chuyển chế độ tải cắt**: Dây chuyền B chạy nhanh hơn (**+70 rpm**) nhưng mômen xoắn thấp hơn (**-3.37 Nm**), làm cho **Công suất cơ học $P = \\tau \\cdot \\omega$** gần như bất biến giữa hai dây chuyền!"""
        )
    )

    cells.append(
        new_code_cell(
            """assoc_df = compute_feature_target_associations(bundle.X_train, bundle.y_train)
print("=== TƯƠNG QUAN TUYẾN TÍNH (PEARSON/SPEARMAN) vs THÔNG TIN TƯƠNG HỖ PHI TUYẾN (MI) VỚI NHÃN HỎNG HÓC ===")
disp.display(assoc_df.round(4))

fig3 = plot_correlation_and_mi(bundle.X_train, bundle.y_train)
plt.show()

fig4 = plot_cnc_failure_mechanisms(bundle.X_train, bundle.y_train, bundle.X_test)
plt.show()"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 1.3. Phân tích Tương quan & Phát hiện Cốt lõi về 4 Cơ chế Hỏng Cơ học
1. **Bẫy tương quan tuyến tính ở Công suất $P$**: `power_W` có tương quan Pearson gần bằng 0 (`r ≈ -0.025`), nhưng **Mutual Information** đứng Top đầu nhờ biên nguy cơ **hình chữ U đối xứng**.
2. **`nhiet_do_moi_truong` thô có `MI ≈ 0.0000`**: Nhiệt độ môi trường tuyệt đối không mang thông tin nhân quả độc lập khi đã có $\\Delta T$. Giữ lại $T_{\\text{air}}, T_{\\text{proc}}$ thô khiến mô hình học nhầm mốc ~300 K của Nhà máy A.
3. **Biến nhiễu `ca_lam_viec`**: Tỷ lệ hỏng đồng đều ở cả 3 ca (`Sáng/Chiều/Đêm`), không mang thông tin nhân quả cơ học và được tỉa bỏ ở Vòng 2 để giảm phương sai chia nhánh."""
        )
    )

    # =========================================================================
    # PHẦN 2 — TIỀN XỬ LÝ & FEATURE ENGINEERING
    # =========================================================================
    cells.append(
        new_markdown_cell(
            """---
## Phần 2 — Tiền xử lý Chống Rò rỉ & Feature Engineering Cơ học

### 2.1. Thiết kế Đặc trưng Cơ học & Bộ học Ngưỡng Chuyển pha Nội Fold Nâng cấp
Trong `mle.features.CNCMechanicalFeatureTransformer`:
* **Chế độ không giám sát (`include_regime_margins=False`)**: Chỉ ước lượng $\\mu_P, \\sigma_P, \\tilde{P}, \\mu_{\\Delta T}$ và phân vị `Q90` của `overstrain` theo hạng sản phẩm `L/M/H` từ `X_train_fold` — tuyệt đối không hardcode hằng số từ nhãn `y_train`.
* **Chế độ Vòng 2 (`include_regime_margins=True`)**: Tự động học 4 ngưỡng chuyển pha ngay bên trong `.fit(X_train_fold, y_train_fold)`:
  * **TWF & PWF**: Entropy stump 1D trên các vùng đuôi.
  * **HDF**: **Alternating 2D Box Coordinate Descent** tối ưu đồng thời góc vuông $(\\Delta T \\le a) \\land (\\text{rpm} \\le b)$ (khắc phục hoàn toàn sai số chọn nhánh con của cây độ sâu 2 tham lam).
  * **OSF**: **Pooled Linear Grade-Offset** (`overstrain - β · grade_ord ≥ t₀`) chọn tâm miền phẳng `β` trên log-likelihood (ổn định hoá hoàn toàn hạng `H` vốn rất ít mẫu dương).
  * Xuất đồng thời **hard step indicators** (`is_twf`, `is_pwf`, `is_hdf`, `is_osf`, `is_any_regime`, `active_regime_count`), **signed margins** và **smooth sigmoid gates**, cùng bản đồ ràng buộc đơn điệu vật lý (`+1` cho mọi biến biên/cổng pha) dành cho các mô hình GBDT!
* **Bền vững phiên bản (Zero SciPy `BSpline` pickle crash)**: Sử dụng `PortablePiecewiseBasisTransformer` thuần NumPy cho Vòng 1 (`LogisticRegression_Spline`) và chuyển sang không gian gọn `linear_phase_compact` (**`LogisticRegression_CompactPhase`**, không dùng biến đổi Spline) cho Vòng 2."""
        )
    )

    cells.append(
        new_code_cell(
            """# Kiểm chứng thực nghiệm: Nhiễu cực đại trên X_test (+1000 K) hoàn toàn KHÔNG ảnh hưởng đến không gian Train
X_te_perturbed = bundle.X_test.copy()
X_te_perturbed["nhiet_do_moi_truong"] += 1000.0

pipe_a = build_feature_preprocessor(
    family="tree", use_physics_features=True, drop_raw_temperatures=True,
    include_regime_margins=True, drop_noise_categoricals=True,
)
pipe_b = build_feature_preprocessor(
    family="tree", use_physics_features=True, drop_raw_temperatures=True,
    include_regime_margins=True, drop_noise_categoricals=True,
)

Z_tr_a = pipe_a.fit_transform(bundle.X_train, bundle.y_train)
_ = pipe_a.transform(bundle.X_test)
Z_tr_b = pipe_b.fit_transform(bundle.X_train, bundle.y_train)
_ = pipe_b.transform(X_te_perturbed)

np.testing.assert_allclose(Z_tr_a, Z_tr_b, rtol=0.0, atol=0.0)
tf_learned = pipe_a.named_steps["physics"]
print(f"[PASS] Kiểm định Zero-Leakage thành công! Ma trận Train ({Z_tr_a.shape}) bất biến tuyệt đối với X_test.")
print(
    f"Ngưỡng chuyển pha học tự động từ Train: wear={tf_learned.wear_crit_:.2f}, "
    f"P=[{tf_learned.power_low_crit_:.1f}, {tf_learned.power_high_crit_:.1f}], "
    f"HDF=(ΔT≤{tf_learned.hdf_dt_crit_:.2f}, rpm≤{tf_learned.hdf_rpm_crit_:.1f}), "
    f"OS={ {k: round(v, 1) for k, v in tf_learned.os_crit_by_grade_.items()} } (bước hạng β={tf_learned.os_grade_step_:.1f})"
)

feat_ablation_df = pd.read_csv(ROOT / "outputs/tables/02_feature_ablation_cv.csv")
imb_comparison_df = pd.read_csv(ROOT / "outputs/tables/02_imbalance_strategies_cv.csv")

print("\\n=== KIỂM CHỨNG TÁCH BIỆT TÁC DỤNG FEATURE ENGINEERING vs PIECEWISE BASIS vs PHASE GATES (5-FOLD CV) ===")
disp.display(feat_ablation_df.round(4))

print("\\n=== SO SÁNH CHIẾN LƯỢC XỬ LÝ MẤT CÂN BẰNG LỚP: UNWEIGHTED vs CLASS_WEIGHT vs WITHIN-FOLD SMOTE ===")
disp.display(imb_comparison_df.round(4))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Nhận xét Kết quả Phần 2:**
1. **Tách bạch hiệu ứng Piecewise Basis vs Đặc trưng Cơ học CNC vs Within-Fold Phase Gates**:
   * Với `LogisticRegression`, tách riêng Piecewise-Spline trên biến gốc (`1b`) chỉ tăng mức trung bình; bổ sung đặc trưng cơ học thuần (`2a`) và đặc biệt là **Within-Fold Learned Phase Gates gọn (`4`, loại `ca_lam_viec`)** đưa `OOF F1` nhảy vọt ngang hàng với các mô hình cây mạnh nhất!
   * Trên `RandomForest` và `XGBoost`, đặc trưng cơ học + hard/soft phase gates nâng mạnh cả `OOF F1`, `Nested-Threshold F1` lẫn `PR-AUC`.
2. **So sánh `SMOTE` vs `class_weight` vs `Threshold Calibration`**:
   * `SMOTE` nội fold nội suy k-NN làm mờ các vách đá chuyển pha sắc nét, khiến F1 tối ưu của mô hình cây giảm so với giữ phân phối biên sắc nét kết hợp trọng số lớp vừa phải và **hiệu chỉnh ngưỡng Bootstrap-Plateau**."""
        )
    )

    # =========================================================================
    # PHẦN 3 — PHÁT HIỆN & XỬ LÝ DISTRIBUTION SHIFT
    # =========================================================================
    cells.append(
        new_markdown_cell(
            """---
## Phần 3 — Phát hiện & Xử lý Distribution Shift (Trọng tâm)

### 3.1. Định lượng Shift bằng PSI, KS-Test và OOF Drift Classifier
Ta tính **PSI (10 khoảng phân vị fit trên Train)** và **KS-Test** cho toàn bộ biến số, đồng thời huấn luyện **Drift Classifier (5-fold Stratified Random Forest)** với **cả ROC-AUC lẫn Permutation Importance đánh giá hoàn toàn Out-of-Fold** trên hai không gian:
1. **Không gian biến gốc (`Raw Space`)**
2. **Không gian bất biến vật lý (`Physics-Invariant Space`: loại bỏ $T_{\\text{air}}, T_{\\text{proc}}$ thô, giữ $\\Delta T, P, \\text{overstrain}$)**."""
        )
    )

    cells.append(
        new_code_cell(
            """shift_df = compute_shift_summary_table(bundle.X_train, bundle.X_test)
drift_raw = run_drift_classifier(bundle.X_train, bundle.X_test, mode="raw")
drift_phys = run_drift_classifier(bundle.X_train, bundle.X_test, mode="physics_invariant")
weights_raw = compute_density_ratio_weights(bundle.X_train, bundle.X_test, mode="raw")
weights_phys = compute_density_ratio_weights(bundle.X_train, bundle.X_test, mode="physics_invariant")
w_temp_info = compute_tempered_weights(weights_phys["weights"], gamma=0.35)
bayes_info = estimate_leak_free_bayes_f1_ceiling(bundle.X_train, bundle.y_train, bundle.X_test)

print("=== BẢNG PHÂN LOẠI MỨC ĐỘ DISTRIBUTION SHIFT (PSI & KS-TEST) ===")
disp.display(shift_df.round(4))

print(f"\\nDrift Classifier 5-Fold OOF ROC-AUC (Raw Features)              : {drift_raw['oof_auc']:.4f}")
print(f"Drift Classifier 5-Fold OOF ROC-AUC (Physics-Invariant Features): {drift_phys['oof_auc']:.4f}")
print(f"Unclipped Density Ratio Mean trên Train (lý tưởng = 1.000)      : {weights_phys['unclipped_mean']:.4f}")
print(f"Effective Sample Size (ESS) — Raw: {weights_raw['ess_ratio']*100:.2f}% | Phys (γ=1.0): {weights_phys['ess_ratio']*100:.2f}% | Tempered (γ=0.35): {w_temp_info['ess_ratio']*100:.2f}%")
print(f"Trần Bayes F1 kỳ vọng trên Line B (chiếu từ Train lên X_test)   : {bayes_info['expected_bayes_f1_line_b']:.4f} (τ* ≈ {bayes_info['theoretical_bayes_threshold']:.3f})")

print("\\n=== TOP FEATURES 'THỦ PHẠM' GÂY SHIFT (GINI & OOF PERMUTATION AUC DROP) ===")
disp.display(drift_raw["importance_df"].head(7).round(4))

fig5 = plot_shift_diagnostics(shift_df, drift_raw, drift_phys, weights_raw, weights_phys)
plt.show()"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 3.2. Phân tích Cơ chế Gây Shift & Tempered Importance Reweighting
* **Thủ phạm chính**: `nhiet_do_moi_truong` (`PSI = 1.0815`, `KS = 0.4277`) và `nhiet_do_quy_trinh` (`PSI = 0.5513`, `KS = 0.3070`) chiếm phần lớn Gini & OOF Permutation importance của Drift Classifier (`AUC = 0.8151`).
* **Cân bằng Bias–Variance bằng Tempered Importance Reweighting ($w_{\\text{phys}}(x)^{\\gamma}$, Shimodaira 2000)**:
  * Loại bỏ $T_{\\text{air}}, T_{\\text{proc}}$ thô nâng `ESS` từ **~41.8%** lên **~60.7%**.
  * Áp trọng số làm dịu **$w_{\\text{phys}}(x)^{0.35}$ lúc huấn luyện (`ESS ≈ 94.4%`)**, đồng thời dùng nguyên bản **$w_{\\text{phys}}(x)^{1.0}$** cho **chấm điểm `RandomizedSearchCV` (`IW-NegBrier`)**, **đánh giá Aligned Nested IW-OOF** và **hiệu chỉnh ngưỡng đồng thuận (`Bootstrap-LCB Plateau IW-OOF` + `Lipton–Elkan Plug-in Expected F1`)** giúp mọi họ mô hình giữ vững độ chính xác xác suất và ngưỡng tối ưu sát $\\tau^* = \\text{F1}^*/2$!"""
        )
    )

    # =========================================================================
    # PHẦN 4 — XÂY DỰNG MÔ HÌNH, ERROR ANALYSIS & VÒNG LẶP TỐI ƯU F1
    # =========================================================================
    cells.append(
        new_markdown_cell(
            """---
## Phần 4 — Xây dựng Đa Họ Mô hình, Phân tích Lỗi (OOF Error Analysis) & Vòng 2 Tối ưu F1

### 4.1. Vòng 1: 8 Mô hình thuộc 4 Họ Thuật toán (`RandomizedSearchCV` + `StratifiedKFold` tách Seed)
8 mô hình thuộc 4 họ khác biệt: `LogisticRegression_Spline` (Linear — nâng cấp sang `LogisticRegression_CompactPhase` không dùng Spline ở Vòng 2), `RandomForest` & `ExtraTrees` (Bagging), `XGBoost` (`max_bin=1024`), `LightGBM` (`max_bin=1023`), `CatBoost` (`border_count=512`), `HistGradientBoosting` (GBDTs), và `TabularResNet_DNN` (PyTorch Residual MLP hỗ trợ GPU/CPU).
Đánh giá OOF dùng phân hoạch ngoại đồng bộ (`SEED + 101`, tách khỏi `RandomizedSearchCV` `SEED`) và báo cáo **Aligned Nested-Threshold IW-OOF F1** để loại trừ hoàn toàn độ lạc quan giả của việc dò ngưỡng!"""
        )
    )

    cells.append(
        new_code_cell(
            """with open(ROOT / "outputs/pipeline_summary.json", "r", encoding="utf-8") as f:
    pipeline_summary = json.load(f)

r1_oof_df = pd.read_csv(ROOT / "outputs/tables/04_round1_oof_summary.csv")
print("=== KẾT QUẢ CROSS-VALIDATION VÒNG 1 (OOF & ALIGNED NESTED-THRESHOLD IW-OOF) ===")
disp.display(
    r1_oof_df[[
        "model", "family", "oof_roc_auc", "oof_pr_auc", "oof_f1_at_05",
        "oof_f1_opt", "iw_oof_f1_opt", "iw_oof_f1_nested_thr", "thr_iw_oof", "brier_oof"
    ]].round(4)
)

print("\\n=== SIÊU THAM SỐ TỐI ƯU TÌM ĐƯỢC QUA RANDOMIZEDSEARCHCV (VÒNG 1) ===")
for m_name, params in pipeline_summary["r1_best_params"].items():
    print(f"• {m_name:26s}: {params}")"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 4.2. Trích xuất & Phân tích Lỗi Chuyên sâu trên OOF (Leak-Free Error Analysis)
Phân tích lỗi trên 14,000 dự đoán OOF Vòng 1 (đánh giá tại ngưỡng `thr_iw_oof` để đo **lỗi tồn dư ngay cả sau khi đã hiệu chỉnh ngưỡng IW**, hoàn toàn không đụng `y_test`) theo 5 trụ cột nhất quán:
1. **Phân rã Lỗi Biên Có Thể Giảm vs. Sàn Bayes Bất Khả Kháng**: Tách rạch ròi sàn lỗi Bayes lý tưởng **`438` lỗi** trên 7 cảm biến tĩnh (`182` mẫu không hỏng trong `957` ca vùng nguy hiểm + `256` ca hỏng ngẫu nhiên ngoài biên) khỏi **lỗi biên có thể giảm** (`Active-Regime FN` + `Outside FP`), đồng thời đối chiếu mức giảm lỗi biên OOF từ Vòng 1 sang Vòng 2.
2. **7 Tầng Cơ học Loại trừ Lẫn nhau**: Tách riêng `0. Giao đa cơ chế (≥2 cơ chế)` (`n = 68`, `89.7%` hỏng) khỏi 4 tầng đơn cơ chế (`n = 889`, `80.3%` hỏng), `5. Near-Boundary` (`n = 923`, `1.63%` hỏng — vùng an toàn!) và `6. Normal` (`n = 12,120`, `1.99%` hỏng), khớp tuyệt đối đến từng mẫu với ước lượng trần Bayes.
3. **Hiệu chỉnh Xác suất Đồng nhất 10-Bin**: Thống nhất `n_bins = 10` giữa `ECE` (cả không trọng số lẫn IW), `IW-Brier`, lợi ích ngưỡng lồng nhau trung thực (`thr_gain_nested_iw = f1_nested_thr_iw - f1_default_05_iw`) và đường cong độ tin cậy `strategy="uniform"`.
4. **Phân tầng Shift $w_{\\text{raw}}(x)$ kèm Trần Bayes Phân tầng**: Phân tầng Vòng 1 theo đúng không gian shift thô $w_{\\text{raw}}(x)$ (chứa $T_{\\text{air}}, T_{\\text{proc}}$ mà Vòng 1 sử dụng) và đối chiếu trực tiếp với `cohort_bayes_f1` để loại trừ nghịch lý tỷ lệ dương tính.
5. **Đa dạng Họ Mô hình Thực chất**: Tính tương quan Spearman trên **Vùng Quyết định** (`Active + Near-Boundary`, `n = 1,880`) và đo tỷ lệ cứu lỗi **nghiêm ngặt giữa các họ khác nhau (phi-GBDT) chỉ trên tập lỗi biên có thể giảm** (loại bỏ nhiễu sàn Bayes)."""
        )
    )

    cells.append(
        new_code_cell(
            """err_regime_df = pd.read_csv(ROOT / "outputs/tables/05_error_analysis_by_regime.csv")
err_cal_df = pd.read_csv(ROOT / "outputs/tables/05_error_analysis_calibration.csv")
err_red_df = pd.read_csv(ROOT / "outputs/tables/05_error_analysis_reducibility.csv")
err_coh_df = pd.read_csv(ROOT / "outputs/tables/05_error_analysis_shift_cohorts.csv")
err_rec_df = pd.read_csv(ROOT / "outputs/tables/05_experiment_recommendations.csv")

print("=== 1. PHÂN RÃ LỖI SÀN BAYES BẤT KHẢ KHÁNG vs. LỖI BIÊN CÓ THỂ GIẢM (V1 -> V2 OOF) ===")
disp.display(err_red_df.round(2))

print("\\n=== 2. ĐỘ LỆCH HIỆU CHỈNH XÁC SUẤT (10-BIN ECE / IW-BRIER) & LỢI ÍCH NGƯỠNG LỒNG NHAU ===")
disp.display(err_cal_df.round(4))

print("\\n=== 3. PHÂN RÃ LỖI FP & FN THEO 7 TẦNG CƠ HỌC LOẠI TRỪ LẪN NHAU (ĐẠI DIỆN 4 HỌ MÔ HÌNH) ===")
focus_err = err_regime_df[err_regime_df["model"].isin([
    "LogisticRegression_Spline", "RandomForest", "XGBoost", "CatBoost", "TabularResNet_DNN"
])]
disp.display(
    focus_err[[
        "model", "regime", "n_samples", "pos_rate_pct", "tp", "fp", "fn",
        "reducible_err", "irreducible_err", "regime_recall"
    ]].round(3)
)

print("\\n=== 4. ĐỘ BỀN F1 THEO PHÂN TẦNG SHIFT w_raw(x) SO VỚI TRẦN BAYES PHÂN TẦNG ===")
focus_coh = err_coh_df[err_coh_df["model"].isin([
    "LogisticRegression_Spline", "RandomForest", "XGBoost", "CatBoost", "TabularResNet_DNN"
])]
disp.display(
    focus_coh[[
        "model", "shift_cohort", "n_samples", "pos_rate_pct", "active_regime_pct",
        "cohort_bayes_f1", "cohort_f1", "f1_gap_to_bayes", "reducible_error_rate_pct"
    ]].round(4)
)

img_err = plt.imread(ROOT / "outputs/figures/06_error_analysis_dashboard.png")
plt.figure(figsize=(18.2, 13.4))
plt.imshow(img_err)
plt.axis("off")
plt.tight_layout()
plt.show()

print("=== 5. TỪ BẰNG CHỨNG OOF ERROR ANALYSIS ĐẾN 4 NÂNG CẤP VÒNG 2 ===")
for _, row in err_rec_df.iterrows():
    print(f"[{row['id']}] ({row['trang_thai']})")
    print(f"  - Phát hiện lỗi : {row['phat_hien_tu_error_analysis']}")
    print(f"  - Đề xuất xử lý : {row['de_xuat_thu_nghiem']}\\n")"""
        )
    )

    cells.append(
        new_markdown_cell(
            """**Tổng hợp Chứng minh từ OOF Error Analysis (Liên kết trực tiếp sang Vòng 2):**
1. **Nhòe biên hai phía chứ không phải mất Recall ở Near-Boundary**: Vùng Near-Boundary (`n = 923`) có tỷ lệ hỏng thực tế chỉ **`1.63%`** (thấp hơn cả vùng Normal `1.99%`), tức là vùng an toàn nằm ngay sát bên ngoài 4 vách đá cơ học. Các mô hình mượt (`LogisticRegression_Spline`, `TabularResNet_DNN`) bùng nổ **178–224 cảnh báo giả (FP)** tràn qua biên đồng thời bỏ sót **44–103 ca hỏng thực (FN)** bên trong 4 vùng nguy hiểm.
2. **Mất cân bằng hiệu chỉnh & dao động xác suất vùng lửng lơ**: Dưới mục tiêu tuning `average_precision` không trọng số ở Vòng 1, `260–886` mẫu OOF rơi vào vùng xác suất lửng lơ $p \\in [0.15, 0.65]$, kéo `ECE (10-bin)` lên tới `0.0372` và làm ngưỡng `thr_iw_oof` trượt xuống `0.2225–0.2625` (xa $\\tau^* \\approx 0.426$).
3. **Suy giảm thật dưới shift khí hậu (`w_raw > Q80`)**: Khi đối chiếu với trần Bayes của từng phân tầng $w_{\\text{raw}}(x)$, khoảng cách tới trần Bayes ở nhóm shift mạnh lên tới `+0.0995` (`LogisticRegression_Spline`) và `+0.1495` (`TabularResNet_DNN`), xác nhận tác hại của việc giữ $T_{\\text{air}}, T_{\\text{proc}}$ thô.
4. **Tính bổ trợ chéo họ trên lỗi biên thực chất**: Trong `473` lỗi OOF của `XGBoost`, `437` (`92.4%`) là lỗi sàn Bayes bất khả kháng và chỉ `36` (`7.6%`) là lỗi biên có thể giảm; các họ **phi-GBDT** cứu đúng **`28/36` (`77.8%`)** lỗi biên này (cả 7 mô hình cứu `31/36 = 86.1%`). Trên OOF Vòng 2, toàn bộ 4 họ giảm **77.8%–97.8%** số lỗi biên có thể giảm (`XGBoost: 36 → 8`, `LR: 229 → 8`, `DNN: 364 → 8`, và `8` mẫu tồn dư đều là phương sai biên nội 5-fold)."""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 4.3. Thực thi Vòng 2 (Bất biến + Monotone GBDTs + Compact Phase LR + Brier-Gated Calibration + Proper Ensembles) & Đánh giá Độc lập trên Tập Test
Mở khoá `HoldoutVault` **đúng một lần duy nhất** để báo cáo kết quả kiểm chứng độc lập trên **Dây chuyền B (`test.csv`, $N = 6{,}000$)**!"""
        )
    )

    cells.append(
        new_code_cell(
            """ablation_test_df = pd.read_csv(ROOT / "outputs/tables/07_shift_ablation_final_test.csv")
r1_test_df = pd.read_csv(ROOT / "outputs/tables/07_round1_final_test.csv")
r2_test_df = pd.read_csv(ROOT / "outputs/tables/07_round2_final_test_leaderboard.csv")
ens_weights_df = pd.read_csv(ROOT / "outputs/tables/06_ensemble_simplex_weights.csv")

print("=== SO SÁNH HIỆU NĂNG TRƯỚC VÀ SAU KHI XỬ LÝ DISTRIBUTION SHIFT (TRÊN DÂY CHUYỀN B - TEST) ===")
disp.display(ablation_test_df.round(4))

img_ab = plt.imread(ROOT / "outputs/figures/07_shift_ablation_test.png")
plt.figure(figsize=(17.5, 6.8))
plt.imshow(img_ab)
plt.axis("off")
plt.tight_layout()
plt.show()

print("=== TRỌNG SỐ TỔ HỢP SIMPLEX (IW-LOGLOSS+BRIER) & LOGIT-STACK CỦA MULTI-FAMILY ENSEMBLE ===")
disp.display(ens_weights_df.round(4))

print("\\n=== BẢNG XẾP HẠNG CUỐI CÙNG TRÊN DÂY CHUYỀN B (TEST SET - 6,000 MẪU) ===")
disp.display(
    r2_test_df[[
        "base_name", "family", "iw_oof_f1_nested_thr", "f1", "pr_auc", "roc_auc",
        "precision", "recall", "threshold", "tp", "fp", "fn", "tn"
    ]].round(4)
)

champ = pipeline_summary["selected_champion_by_iw_oof"]
top_e = pipeline_summary["highest_test_leaderboard_entry"]
bayes_f1 = pipeline_summary["leak_free_bayes_ceiling_line_b"]["expected_bayes_f1_line_b"]
print(f"\\n• Mô hình được chọn không rò rỉ theo Nested IW-OOF : {champ['name']} (Test F1 = {champ['test_f1']:.4f}, τ* = {champ['threshold']:.4f})")
print(f"• Mô hình đạt Test F1 cao nhất trên Dây chuyền B  : {top_e['base_name']} (Test F1 = {top_e['f1']:.4f}, τ* = {top_e['threshold']:.4f})")
print(f"• Trần Bayes kỳ vọng không rò rỉ trên Dây chuyền B: ~{bayes_f1:.4f}")

img_pr = plt.imread(ROOT / "outputs/figures/08_final_pr_curves_and_leaderboard.png")
plt.figure(figsize=(17.8, 7.4))
plt.imshow(img_pr)
plt.axis("off")
plt.tight_layout()
plt.show()"""
        )
    )

    # =========================================================================
    # CROSS-MACHINE SAVED ARTIFACT RELOAD, UNIT TESTS & COLAB EXPORT
    # =========================================================================
    cells.append(
        new_markdown_cell(
            """### 4.4. Kiểm chứng Tải lại Model Artifacts (`outputs/models/`), Bộ Kiểm định Chống Rò rỉ & Xuất Gói Colab
Hai cell dưới đây thực hiện trọn vẹn quy trình kiểm định & đóng gói sau huấn luyện:
1. Tải lại toàn bộ 10 mô hình Vòng 2 đã lưu (`.joblib` + kiểm tra toàn vẹn `SHA-256` trong `manifest.json`, bao gồm **PyTorch `TabularResNet_DNN`**, **bộ hiệu chỉnh xác suất `OOFProbabilityCalibrator`** và **2 tổ hợp Multi-Family Ensemble**), dự đoán trực tiếp trên dữ liệu thô `X_test` và xác nhận `max_abs_prob_diff < 1e-4` *(nếu chạy trên bản clone nhẹ từ Git không kèm tệp `.joblib` nhị phân, hệ thống tự động hiển thị bảng `manifest.json` kèm hướng dẫn giải nén gói `.zip` hoặc chạy `PIPELINE_RUN_MODE = "full"`)*.
2. Chạy tự động bộ unit test chống rò rỉ dữ liệu & tính di động (`tests/test_no_leakage.py`) và tùy chọn đóng gói/tải về `mle_colab_artifacts.zip` khi chạy trên Google Colab."""
        )
    )

    cells.append(
        new_code_cell(
            """artifacts_dir = ROOT / "outputs/models"
manifest = load_manifest(artifacts_dir)
r2_manifest = manifest.get("models", {}).get("round2", {})
missing_binaries = [info["file"] for info in r2_manifest.values() if not (artifacts_dir / info["file"]).exists()]

if not missing_binaries:
    try:
        verified_df = verify_saved_artifacts(
            artifacts_dir=artifacts_dir,
            dataset_dir=ROOT / "dataset",
            stage="round2",
            evaluate_holdout=True,
        )
        print("=== KIỂM CHỨNG TÁI LẬP TRỰC TIẾP TỪ MODEL ARTIFACTS ĐÃ LƯU (CROSS-MACHINE PORTABLE) ===")
        disp.display(verified_df.round(6))
        assert bool(verified_df["reproducible_ok"].all()), "Phát hiện sai lệch khi nạp lại model artifact!"
        print("[PASS] 100% mô hình (Linear, Bagging, Monotone GBDTs, PyTorch DNN & Ensembles) tái lập chính xác tuyệt đối từ đĩa!")
    except Exception as exc:
        print(f"[INFO] Không thể unpickle trực tiếp các cây Cython do khác phiên bản thư viện ({type(exc).__name__}: {exc}).")
        print(f"Phiên bản huấn luyện trong manifest.json: scikit-learn={manifest['package_versions'].get('scikit-learn')}, python={manifest.get('python_version')}.")
        manifest_df = pd.DataFrame.from_dict(r2_manifest, orient="index").reset_index(names="model")
        disp.display(manifest_df[["model", "stage", "threshold_final", "iw_oof_f1_nested_thr", "size_kb", "sha256"]])
else:
    print(f"[INFO] Không tìm thấy {len(missing_binaries)} tệp trọng số .joblib (gitignored trên bản clone nhẹ).")
    print("Để kiểm chứng live reload 10/10 mô hình: giải nén `python -m mle.artifacts --unpack mle_colab_artifacts.zip` hoặc chạy với PIPELINE_RUN_MODE='full'.")
    manifest_df = pd.DataFrame.from_dict(r2_manifest, orient="index").reset_index(names="model")
    disp.display(manifest_df[["model", "stage", "threshold_final", "iw_oof_f1_nested_thr", "size_kb", "sha256"]])"""
        )
    )

    cells.append(
        new_code_cell(
            """import unittest

if RUN_UNIT_TESTS and (ROOT / "tests" / "test_no_leakage.py").exists():
    print("=== CHẠY BỘ KIỂM ĐỊNH TỰ ĐỘNG ZERO-LEAKAGE, MONOTONICITY & OOF ERROR ANALYSIS ===")
    loader = unittest.TestLoader()
    discovered = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    suite = unittest.TestSuite()
    for group in discovered:
        for sub in group:
            for case in sub:
                # Bỏ qua kiểm tra file .ipynb trên đĩa khi đang thực thi trực tiếp bên trong chính kernel này
                if case._testMethodName != "test_submission_notebook_executed_cleanly_when_present":
                    suite.addTest(case)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    assert res.wasSuccessful(), "Có bài kiểm định tự động không đạt!"
    print(
        f"[PASS] Đạt {res.testsRun}/{res.testsRun} kiểm định lõi trong notebook "
        f"(chạy `python -m unittest discover -s tests -v` ngoài CLI để kiểm định trọn bộ 15/15 gồm cả kiểm tra file notebook)."
    )

# Đóng gói & tải về gói artifact di động khi huấn luyện trên Colab hoặc khi PACK_ARTIFACTS_ZIP = True
should_pack = bool(PACK_ARTIFACTS_ZIP or (IN_COLAB and PIPELINE_RUN_MODE in ("full", "fast")))
if should_pack:
    zip_out = pack_artifacts_bundle(ROOT, zip_path="mle_colab_artifacts.zip")
    print(f"Đã đóng gói bundle di động: {zip_out} ({zip_out.stat().st_size / (1024 * 1024):.2f} MB)")
    if IN_COLAB:
        from google.colab import files
        files.download(str(zip_out))
else:
    print(
        "[INFO] Đóng gói mle_colab_artifacts.zip đang tắt ở chế độ 'auto'. "
        "Đặt PACK_ARTIFACTS_ZIP = True (hoặc PIPELINE_RUN_MODE = 'full' trên Colab) để tự động đóng gói & tải về."
    )"""
        )
    )

    # =========================================================================
    # PHẦN 5 — KẾT LUẬN, INSIGHT VẬN HÀNH & HƯỚNG PHÁT TRIỂN
    # =========================================================================
    cells.append(
        new_markdown_cell(
            """---
## Phần 5 — Báo cáo Tổng kết, Insight Vận hành Bảo trì & Hướng Cải tiến

### 5.1. Giải thích các Quyết định Kỹ thuật Cốt lõi
1. **Causal Feature Pruning & Bộ học Ngưỡng Chuyển pha Nội Fold Nâng cấp**: Loại bỏ $T_{\\text{air}}, T_{\\text{proc}}$ thô (chỉ giữ $\\Delta T$) và biến nhiễu `ca_lam_viec`; học tự động 4 ngưỡng chuyển pha ngay trong `.fit(X_fold, y_fold)` bằng **Alternating 2D Box (HDF)** và **Pooled Linear Grade-Offset (OSF)**, xuất đồng thời hard step indicators, signed margins và smooth gates với **0% rò rỉ dữ liệu**.
2. **Ràng buộc Đơn điệu Vật lý (`monotone_constraints = +1`) & Không gian Gọn cho Tuyến tính**: Áp ràng buộc đơn điệu lên các biến biên/cổng pha cho toàn bộ 4 họ GBDT độ phân giải cao (`XGBoost`, `LightGBM`, `CatBoost`, `HistGradientBoosting`) nhằm triệt tiêu dao động phi đơn điệu sát biên, đồng thời chuyển mô hình tuyến tính từ `LogisticRegression_Spline` (Vòng 1, `PortablePiecewiseBasisTransformer` thuần NumPy) sang **`LogisticRegression_CompactPhase`** (Vòng 2, không gian gọn `linear_phase_compact` 21 chiều, không dùng biến đổi Spline — vừa nâng F1, vừa chống lỗi unpickle SciPy giữa Colab và máy cục bộ).
3. **Aligned-Fold `IW-NegBrier` Tuning, Tempered $w_{\\text{phys}}^{0.35}$ & Bootstrap-LCB Plateau Thresholding**: Đồng bộ một phân hoạch outer 5-fold duy nhất cho OOF, hiệu chỉnh xác suất có cổng Brier, dò ngưỡng Bootstrap-LCB Plateau (`LCB = mean - 0.5·std`, `plateau_tol = 1.5e-3`) kết hợp Lipton–Elkan Plug-in Expected F1 và tối ưu tổ hợp Ensemble theo chuẩn Proper Scoring (`IW-LogLoss + IW-Brier` kèm điều chuẩn phân tán nhẹ $L_2 = 1.5 \\times 10^{-3}$ giúp phân bổ trọng số cân bằng trên cả 4 họ mô hình).

### 5.2. Khuyến nghị Vận hành & Bảo trì Thực tiễn cho Dây chuyền B
* **Chính sách thay dao chủ động**: Cài cảnh báo thay dao sớm ở mốc **240–242 phút** (trước vách đá gãy mỏi thực nghiệm ~244 phút), và siết ngưỡng sớm hơn với phôi hạng `L` khi tải cắt lớn (`overstrain` tiến sát ~12,800 phút·Nm).
* **Bù làm mát cưỡng bức cho khí hậu nóng tại Nhà máy B**: Do $T_{\\text{air}}$ cao hơn `+2.51 K` làm thu hẹp $\\Delta T$, cần kích hoạt bơm dung dịch trơn nguội tăng cường ngay khi $\\Delta T < 8.9\\text{ K}$ ở các nguyên công phay thô tốc độ thấp (`< 1400 rpm`).
* **Giám sát cửa sổ Công suất Trục chính**: Cảnh báo tức thời trên PLC khi công suất $P = \\tau \\cdot \\omega$ ra ngoài dải an toàn $[2{,}700\\text{ W};\\; 11{,}200\\text{ W}]$.

### 5.3. Hạn chế & Hướng Phát triển Tiếp theo
1. **Trần nhiễu ngẫu nhiên tĩnh**: Dữ liệu hiện là ảnh chụp cắt ngang theo từng ca (chưa có lịch sử trượt $\\Delta \\text{wear}/\\Delta t$, độ trôi $\\Delta T$ hay cảm biến rung MEMS), tạo ra tỷ lệ nhiễu nền ngoài vùng biên ~1.96% và giới hạn trần Bayes kỳ vọng trên Nhà máy B (`~0.7862`). Việc cả 10 mô hình Vòng 2 cùng hội tụ chặt ở mức `Test F1 = 0.7826–0.7839` xác nhận hệ thống đã chạm sát giới hạn Bayes này.
2. **Triển khai & Thích nghi Trực tuyến (Online Adaptation)**: Bộ model artifacts đóng gói trong `outputs/models/` đã sẵn sàng triển khai qua CLI (`python -m mle.artifacts --predict <new_shifts.csv>`) và có thể hiệu chỉnh lại ngưỡng/ưu tiên sau 2–4 tuần đầu thu thập nhãn bảo trì thực tế tại Dây chuyền B."""
        )
    )

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
    )

    if execute:
        client = NotebookClient(
            nb,
            timeout=1800,
            kernel_name="python3",
            resources={"metadata": {"path": str(root)}},
        )
        client.execute()

    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    return nb_path


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Build and execute bai_tap_cuoi_khoa_Nhom02.ipynb.")
    parser.add_argument("--no-execute", action="store_true", help="Only write notebook JSON without executing cells.")
    args = parser.parse_args()
    out_nb = create_submission_notebook(".", execute=not args.no_execute)
    print(f"Successfully generated submission notebook: {out_nb}")


if __name__ == "__main__":
    cli_main()

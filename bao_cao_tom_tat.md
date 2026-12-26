# BÁO CÁO TÓM TẮT CUỐI KHOÁ MACHINE LEARNING
## Dự đoán Hỏng hóc Thiết bị Phay CNC dưới Distribution Shift (Dây chuyền A → Dây chuyền B)

**Nhóm thực hiện:** Nhóm 02 &nbsp;|&nbsp; **Chế độ chạy:** `FULL` (CUDA (Tesla T4), `4,587.5s` ≈ `76.5 phút`) &nbsp;|&nbsp; **Dữ liệu:** Train Line A ($N = 14,000$) → Test Line B ($N = 6,000$)

---

### 1. Bối cảnh Bài toán & Nguyên tắc Chống Rò rỉ Dữ liệu (Zero Data Leakage)
Nhà máy cơ khí cần chuyển đổi từ bảo trì bị động sang **bảo trì chủ động (Predictive Maintenance)** thông qua mô hình phân loại nhị phân dự đoán hỏng hóc máy phay CNC ở ca kế tiếp (`hong_hoc ∈ {0, 1}`). Mô hình được huấn luyện trên **Dây chuyền A (`train.csv`, $N = 14,000$, tỷ lệ hỏng `7.36%`)** và triển khai sang **Dây chuyền B (`test.csv`, $N = 6,000$, khí hậu nóng hơn và chế độ tải cắt dịch chuyển)**.

Để bảo đảm tính trung thực khoa học tuyệt đối:

* Nhãn kiểm thử `y_test` được khoá cứng trong đối tượng **`HoldoutVault` (`locked=True`)** xuyên suốt toàn bộ quá trình EDA, tiền xử lý, kỹ thuật đặc trưng, phát hiện/xử lý shift, tìm siêu tham số (`RandomizedSearchCV`), phân tích lỗi (OOF Error Analysis) và tối ưu ngưỡng $\tau^*$. Mọi chỉ số trên tập Test chỉ được báo cáo một lần duy nhất ở Mục 5.2–5.3 sau khi mở khoá `HoldoutVault` và lưu hoàn tất toàn bộ model artifacts.
* Toàn bộ bộ biến đổi có trạng thái (`CNCMechanicalFeatureTransformer` bao gồm bộ học ngưỡng chuyển pha nội fold, `PortablePiecewiseBasisTransformer`, `StandardScaler`, `RobustScaler`, `OrdinalEncoder`, `OneHotEncoder`, `SMOTE`) **chỉ `fit` trên tập Train (hoặc từng fold huấn luyện nội bộ)**, không hardcode hằng số lấy từ toàn tập Train, đã được kiểm chứng bởi bộ unit tests tự động (`tests/test_no_leakage.py` — 15/15 kiểm định đạt chuẩn).

![Kiến trúc Pipeline Không Rò rỉ Dữ liệu](outputs/figures/00_pipeline_architecture.png)

---

### 2. Khám phá Dữ liệu (EDA) & 4 Cơ chế Hỏng Cơ học Phay CNC
Phân tích cơ học gia công cắt gọt trên tập Train kết hợp kiểm định thông tin tương hỗ phi tuyến (**Mutual Information**) đã làm sáng tỏ **4 cơ chế vật lý sinh nhãn hỏng sắc nét** (các ngưỡng dưới đây đều được học tự động từ tập Train):

1. **Hao mòn dao tới hạn (Tool Wear Failure — TWF)**: Xác suất hỏng duy trì mức nền (~2%) cho tới trước ngưỡng mỏi cơ-nhiệt **`do_mon_dao ≥ 243.95 phút`**, sau đó tăng dựng đứng lên **~80%**.
2. **Suy giảm tản nhiệt cưỡng bức (Heat Dissipation Failure — HDF)**: Khi chênh lệch nhiệt độ truyền nhiệt $\Delta T = T_{\text{quy\_trinh}} - T_{\text{moi\_truong}} \le 8.60\text{ K}$ kết hợp tốc độ trục chính thấp `toc_do_quay ≤ 1379.7 rpm`, tỷ lệ hỏng vọt lên **~84%**.
3. **Hụt tải / Quá tải Công suất cơ học (Power Failure — PWF)**: Công suất trục chính $P = \tau \cdot \omega = \text{momen\_xoan} \times \frac{2\pi \cdot \text{toc\_do\_quay}}{60}$ $[\text{W}]$ có tương quan tuyến tính Pearson gần bằng 0, nhưng đứng **Top đầu về Mutual Information** do biên nguy cơ **hình chữ U đối xứng**: hỏng nặng ở cả vùng hụt tải ($P \le 2,601.1\text{ W}$) lẫn quá tải ($P \ge 11,499.3\text{ W}$).
4. **Quá tải ứng suất mỏi theo hạng chất lượng (Overstrain Failure — OSF)**: Tích số $\text{do\_mon\_dao} \times \text{momen\_xoan}$ gây gãy mỏi vượt ngưỡng dung sai tuyến tính theo hạng sản phẩm `loai_san_pham`: **`L` (~12,801) < `M` (~13,726) < `H` (~14,651 phút·Nm)**.

![4 Cơ chế Hỏng Cơ học Phay CNC trên Tập Train](outputs/figures/04_cnc_failure_mechanisms.png)

---

### 3. Tiền xử lý, Feature Engineering & Xử lý Mất cân bằng Lớp
* **Kiểm chứng Tách biệt Tác dụng Đặc trưng Cơ học & Within-Fold Phase Gates (5-Fold Stratified CV trên Train)**:
  * `LogisticRegression`: Từ biến cảm biến gốc (`OOF F1 = 0.3000`), riêng Piecewise-Spline trên biến gốc chỉ đạt `0.6439`, thêm đặc trưng cơ học thuần đạt `0.4127`, và khi kết hợp không gian Bất biến Vật lý + **Within-Fold Learned Phase Gates (Compact, loại biến nhiễu `ca_lam_viec`)** đạt **`0.7750`**!
  * `RandomForest` & `XGBoost (exact)`: OOF F1 tăng mạnh lần lượt từ **`0.6840` → `0.7750`** và **`0.6884` → `0.7750`**.
* **So sánh `class_weight` vs `Within-Fold SMOTE` vs `Threshold Calibration`**:
  * Nội suy k-NN của `SMOTE` làm mờ các vách đá chuyển pha cơ học sắc nét, khiến OOF F1 tối ưu của `RandomForest` giảm từ `0.7651` xuống `0.7470`. Do đó, sử dụng trọng số lớp tinh chỉnh vừa phải kết hợp **Hiệu chỉnh Xác suất có cổng Brier trên cùng fold OOF & Ngưỡng Bootstrap-LCB Plateau** là tối ưu nhất.

---

### 4. Phát hiện & Xử lý Distribution Shift (Trọng tâm)

#### 4.1. Bảng Định lượng PSI & KS-Test (`X_train` vs `X_test`)
| Nhóm biến | Tên Feature | PSI | KS Statistic | p-value | Phân loại mức độ Shift |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Cảm biến gốc | `nhiet_do_moi_truong` | **1.0815** | 0.4277 | `< 1e-300` | **Shift mạnh (PSI ≥ 0.25)** |
| Cảm biến gốc | `nhiet_do_quy_trinh` | **0.5513** | 0.3070 | `< 1e-300` | **Shift mạnh (PSI ≥ 0.25)** |
| Đặc trưng cơ học | `delta_T` | **0.3195** | 0.2270 | `1.23e-190` | **Shift mạnh (PSI ≥ 0.25)** |
| Cảm biến gốc | `toc_do_quay` | **0.1557** | 0.1676 | `1.38e-103` | Shift nhẹ (0.10 ≤ PSI < 0.25) |
| Cảm biến gốc | `momen_xoan` | **0.1195** | 0.1386 | `7.30e-71` | Shift nhẹ (0.10 ≤ PSI < 0.25) |
| Đặc trưng cơ học | `power_W` | **0.0231** | 0.0608 | `6.37e-14` | Không shift (PSI < 0.10) |
| Đặc trưng cơ học | `overstrain` | **0.0194** | 0.0567 | `3.41e-12` | Không shift (PSI < 0.10) |
| Phân loại gốc | `loai_san_pham` | **0.0099** | — | `7.63e-10` | Không shift (PSI < 0.10) |
| Cảm biến gốc | `do_mon_dao` | **0.0013** | 0.0092 | `8.65e-01` | Không shift (PSI < 0.10) |
| Phân loại gốc | `ca_lam_viec` | **0.0003** | — | `5.43e-01` | Không shift (PSI < 0.10) |

* **Drift Classifier (5-Fold Out-of-Fold AUC & OOF Permutation Importance)**: Đạt **`ROC-AUC = 0.8151`** trên không gian biến gốc; hai biến "thủ phạm" `nhiet_do_moi_truong` và `nhiet_do_quy_trinh` chi phối phần lớn độ phân biệt dù `nhiet_do_moi_truong` có `MI ≈ 0` với nhãn hỏng.
* **Giải pháp Thích nghi Shift Kép (Không dùng `y_test`)**:
  1. **Causal Feature Pruning**: Loại bỏ $T_{\text{air}}, T_{\text{proc}}$ thô (giữ $\Delta T$) và loại biến nhiễu `ca_lam_viec` giúp giảm `Drift AUC` xuống **`0.7055`** và nâng Effective Sample Size (ESS) của $w_{\text{phys}}(x)$ từ **`41.80%` lên `60.68%`**.
  2. **Tempered Importance Reweighting ($w_{\text{phys}}(x)^{0.35}$, Shimodaira 2000)**: Nâng `ESS` lúc huấn luyện lên **`94.41%`** (giảm phương sai chia nhánh của mô hình cây), đồng thời giữ nguyên $w_{\text{phys}}(x)^{1.0}$ cho **chấm điểm `RandomizedSearchCV` theo `IW-NegBrier`**, **chọn mô hình theo Aligned Nested IW-OOF F1**, và **hiệu chỉnh ngưỡng quyết định đồng thuận (`Bootstrap-LCB Plateau IW-OOF` + `Lipton–Elkan Plug-in Expected F1`)**.

![Chẩn đoán Distribution Shift: PSI, Drift Classifier và Tỷ số Mật độ w(x)](outputs/figures/05_shift_diagnostics.png)

---

### 5. Từ OOF Error Analysis Vòng 1 đến Đột phá Vòng 2 & Kết quả Kiểm thử Độc lập

#### 5.1. Bằng chứng Định lượng từ OOF Error Analysis (100% OOF trên Train) & 4 Nâng cấp Cốt lõi ở Vòng 2
Phân tích lỗi Vòng 1 trên 14,000 dự đoán OOF (đánh giá tại ngưỡng `thr_iw_oof` để cô lập **lỗi tồn dư ngay cả sau khi đã hiệu chỉnh ngưỡng IW**, phân rã theo **7 tầng cơ học loại trừ lẫn nhau** khớp tuyệt đối với ước lượng trần Bayes: `68` mẫu giao đa cơ chế `89.7%` hỏng + `889` mẫu đơn cơ chế `80.3%` hỏng = `957` mẫu vùng nguy hiểm; `923` mẫu Near-Boundary `1.63%` hỏng + `12,120` mẫu Normal `1.99%` hỏng = `13,043` mẫu vùng an toàn). Trên 7 cảm biến tĩnh, bộ phân loại Bayes lý tưởng chịu sàn bất khả kháng **`438` lỗi** (`182` ca không hỏng trong `957` mẫu vùng nguy hiểm + `256` ca hỏng ngẫu nhiên trong `13,043` mẫu vùng an toàn); mọi sai lệch bổ sung thuộc về **lỗi biên có thể giảm (Active-Regime FN + Outside FP)**:

| Mô hình Vòng 1 | Lỗi biên có thể giảm V1 (Active FN / Safe FP) | Near-Boundary FP | Vùng lửng lơ $p\in[0.15,0.65]$ | IW-Brier V1 | ECE (10-bin) | Shift mạnh $w_{\text{raw}}>Q_{80}$ F1 (Gap Bayes) | Lỗi biên V2 OOF (Giảm %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost` | **36** (7 FN / 29 FP) | 24 | 260 | 0.0329 | 0.0087 | 0.7399 (`+0.0143`) | **8** (`-77.8%`) |
| `CatBoost` | **40** (6 FN / 34 FP) | 34 | 204 | 0.0331 | 0.0270 | 0.7346 (`+0.0196`) | **8** (`-80.0%`) |
| `LightGBM` | **41** (17 FN / 24 FP) | 23 | 220 | 0.0321 | 0.0054 | 0.7404 (`+0.0138`) | **8** (`-80.5%`) |
| `RandomForest` | **41** (18 FN / 23 FP) | 20 | 585 | 0.0352 | 0.0316 | 0.7404 (`+0.0138`) | **8** (`-80.5%`) |
| `HistGradientBoosting` | **76** (9 FN / 67 FP) | 60 | 305 | 0.0332 | 0.0084 | 0.7230 (`+0.0312`) | **8** (`-89.5%`) |
| `ExtraTrees` | **79** (18 FN / 61 FP) | 61 | 961 | 0.0379 | 0.0372 | 0.7294 (`+0.0248`) | **9** (`-88.6%`) |
| `LogisticRegression_Spline` | **229** (44 FN / 185 FP) | 178 | 807 | 0.0411 | 0.0225 | 0.6546 (`+0.0995`) | **8** (`-96.5%`) |
| `TabularResNet_DNN` | **364** (103 FN / 261 FP) | 224 | 886 | 0.0469 | 0.0283 | 0.6047 (`+0.1495`) | **8** (`-97.8%`) |

*(Lưu ý: Trên OOF Vòng 2, 7/8 mô hình chỉ còn đúng **8 lỗi biên** so với ngưỡng học trên toàn tập Train — `4 FN + 4 FP` — và kiểm tra đối chiếu chứng minh **8/8 mẫu này có `0` sai khác so với cổng chuyển pha 5-fold OOF**, tức hoàn toàn do phương sai biên hữu hạn giữa 4/5 fold và toàn tập Train!)*

![Phân tích Lỗi OOF Vòng 1: Lỗi biên có thể giảm, Hiệu chỉnh Xác suất, Độ bền Shift và Đa dạng Họ Mô hình](outputs/figures/06_error_analysis_dashboard.png)

Từ bằng chứng OOF trên, 4 nâng cấp cốt lõi ở Vòng 2 được dẫn xuất trực tiếp:

1. **Tách bạch Causal Shift Pruning & Zero-Signal Noise Pruning + Within-Fold Phase Learner Nâng cấp**: Ở vùng Near-Boundary (tỷ lệ hỏng chỉ `1.63%`, ngang nhiễu nền), các mô hình mượt chịu **nhòe biên hai phía**: bùng nổ cảnh báo giả (`LogisticRegression`: **`178` FP**, `TabularResNet_DNN`: **`224` FP**; nhóm cây: **`20–61` FP**) đồng thời bỏ sót hỏng thực bên trong 4 vùng nguy hiểm (`LR`: `44` FN, `DNN`: `103` FN). Vòng 2 loại bỏ $T_{\text{air}}, T_{\text{proc}}$ thô để bất biến shift khí hậu (`PSI = 1.08 / 0.55`), tách biệt với việc tỉa bỏ biến nhiễu 0 tín hiệu `ca_lam_viec` (`PSI = 0.0003`, không shift), và học tự động 4 biên chuyển pha nội fold bằng **Alternating 2D Box Coordinate Descent (HDF)** + **Pooled Linear Grade-Offset (`overstrain - β·grade ≥ t₀`, OSF)**.
2. **Ràng buộc Đơn điệu Vật lý (`monotone_constraints = +1`) & Không gian Pha Gọn (`21` chiều)**: Áp ràng buộc đơn điệu trên toàn bộ các biến biên/cổng pha cho cả 4 họ GBDT độ phân giải cao (`XGBoost max_bin=1024`, `LightGBM max_bin=1023`, `CatBoost border_count=512`, `HistGradientBoosting max_bins=255`), giúp thu hẹp vùng xác suất lửng lơ $p \in [0.15, 0.65]$ từ `260–886` mẫu xuống còn `3–49` mẫu (giảm `88%–99.7%`). Đồng thời, thay vì dùng biến đổi Spline như Vòng 1 (`LogisticRegression_Spline`, `231` chiều, vốn sẽ phình lên `716` chiều đa cộng tuyến nếu mở rộng thêm phase margins), Vòng 2 chuyển mô hình tuyến tính sang **`LogisticRegression_CompactPhase`** với đúng **`21` đặc trưng pha gọn (`linear_phase_compact`)**, vừa đạt độ tách sắc tương đương GBDT vừa loại hoàn toàn lỗi pickle SciPy `BSpline`.
3. **Aligned-Fold `IW-NegBrier` Tuning, Brier-Gated Calibration & Ngưỡng Đồng thuận Bootstrap-LCB + Lipton–Elkan**: Tuning V1 theo `average_precision` không trọng số gây lệch hiệu chỉnh (`ECE 10-bin` lên tới `0.0372`, `IW-Brier = 0.0321–0.0469`) và kéo ngưỡng IW-OOF lệch sâu xuống `0.2225`. Vòng 2 chuyển `RandomizedSearchCV` sang `IW-NegBrier`, dùng cùng một phân hoạch outer 5-fold duy nhất cho hiệu chỉnh xác suất có cổng Brier, và kết hợp đồng thuận 50/50 giữa **Bootstrap-LCB Plateau IW-OOF** (`LCB = mean - 0.5·std`, `plateau_tol = 1.5e-3`) và **Lipton–Elkan Plug-in Expected F1**, đưa ngưỡng quyết định về dải **`[0.294, 0.524]`** (sát $\tau^* = \text{F1}^*/2 \approx 0.426$; đặc biệt cứu `TabularResNet_DNN` khi `thr_iw_oof = 0.6875` bị kéo về `0.524` nhờ plug-in `0.3605`).
4. **Đa dạng họ mô hình thực chất trên Lỗi Biên Có Thể Giảm (`28/36 = 77.8%` lỗi biên của `XGBoost` được cứu bởi các họ phi-GBDT)**: Trong `473` lỗi OOF của `XGBoost`, `437` (`92.4%`) là lỗi sàn Bayes bất khả kháng và chỉ `36` (`7.6%`) là lỗi biên có thể giảm — trên tập lỗi biên thực chất này (loại bỏ hoàn toàn các lần đoán ngẫu nhiên trên nhiễu sàn Bayes), các họ phi-GBDT cứu đúng **`28/36` (`77.8%`)** và cả 7 mô hình khác cứu **`31/36` (`86.1%`)**. Do đó Vòng 2 xây dựng `MultiFamily_Simplex_Ensemble` (tối ưu chuẩn **IW-LogLoss + IW-Brier** kèm điều chuẩn phân tán nhẹ $L_2 = 1.5 \times 10^{-3}$ — trọng số phân bổ cân bằng trên cả 4 họ: `TabularResNet_DNN` (41.1%), `CatBoost` (20.7%), `LogisticRegression_CompactPhase` (14.9%), `RandomForest` (8.6%), `ExtraTrees` (8.3%), `XGBoost` (2.3%), `HistGradientBoosting` (2.2%), `LightGBM` (1.8%)) và `MultiFamily_LogitStack_Ensemble` trên cùng phân hoạch Aligned Nested 5-Fold OOF.

#### 5.2. So sánh Hiệu năng Trước vs. Sau Xử lý Shift trên Dây chuyền B (`test.csv`)
*(Ablation kiểm soát tái sử dụng đúng artifact Vòng 1 và Vòng 2: `LogisticRegression` (V1: Spline → V2: CompactPhase) tăng từ `0.6683` → **`0.7826`**; `TabularResNet_DNN` tăng từ `0.6622` → **`0.7826`**; `XGBoost` tăng từ `0.7457` → **`0.7826`**.)*

| Mô hình | Vòng 1 (Trước Shift, $\tau=0.5$) | Vòng 1 (Trước Shift, OOF $\tau$) | **Vòng 2 (Sau xử lý Shift)** | $\Delta$ vs V1 ($\tau=0.5$) | $\Delta$ vs V1 (OOF $\tau$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ExtraTrees` | 0.7569 | 0.7554 | **0.7839** | +0.0270 | +0.0285 |
| `LogisticRegression` *(V1: Spline → V2: CompactPhase)* | 0.6683 | 0.7108 | **0.7826** | +0.1143 | +0.0718 |
| `RandomForest` | 0.7581 | 0.7645 | **0.7826** | +0.0245 | +0.0181 |
| `XGBoost` | 0.7457 | 0.7756 | **0.7826** | +0.0369 | +0.0070 |
| `LightGBM` | 0.7617 | 0.7692 | **0.7826** | +0.0209 | +0.0134 |
| `CatBoost` | 0.7701 | 0.7691 | **0.7826** | +0.0125 | +0.0135 |
| `HistGradientBoosting` | 0.7575 | 0.7696 | **0.7826** | +0.0251 | +0.0130 |
| `TabularResNet_DNN` | 0.6622 | 0.6782 | **0.7826** | +0.1204 | +0.1044 |

#### 5.3. Bảng Xếp hạng Tổng hợp Cuối cùng trên Dây chuyền B (`test.csv`, $N = 6,000$, tỷ lệ hỏng thực tế `7.95%`, chế độ chạy `FULL`)
| Hạng | Mô hình (Vòng 2 - Đã xử lý Shift) | Họ Thuật toán | Nested IW-OOF F1 | **Test F1 (Line B)** | Test AUC-PR | Test AUC-ROC | Precision | Recall | Ngưỡng $\tau^*$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`ExtraTrees`** | Tree (Randomized Bagging) | 0.7824 | **0.7839** | 0.6747 | 0.8752 | 0.8131 | 0.7568 | 0.2943 |
| **2** | **`LogisticRegression_CompactPhase`** *(Được chọn bởi Nested IW-OOF)* | Linear Model | 0.7864 | **0.7826** | 0.6715 | 0.8776 | 0.8126 | 0.7547 | 0.3550 |
| **3** | **`RandomForest`** | Tree (Bagging) | 0.7864 | **0.7826** | 0.6846 | 0.8715 | 0.8126 | 0.7547 | 0.3077 |
| **4** | **`XGBoost`** | Tree (GBDT) | 0.7821 | **0.7826** | 0.6851 | 0.8735 | 0.8126 | 0.7547 | 0.3090 |
| **5** | **`LightGBM`** | Tree (GBDT) | 0.7864 | **0.7826** | 0.6868 | 0.8744 | 0.8126 | 0.7547 | 0.2940 |
| **6** | **`CatBoost`** | Tree (Symmetric GBDT) | 0.7864 | **0.7826** | 0.6792 | 0.8759 | 0.8126 | 0.7547 | 0.3072 |
| **7** | **`HistGradientBoosting`** | Tree (HistGBDT) | 0.7864 | **0.7826** | 0.6741 | 0.8712 | 0.8126 | 0.7547 | 0.3100 |
| **8** | **`TabularResNet_DNN`** | Deep Neural Network (PyTorch) | 0.7821 | **0.7826** | 0.6741 | 0.8711 | 0.8126 | 0.7547 | 0.5240 |
| **9** | **`MultiFamily_Simplex_Ensemble`** | Cross-Family Ensemble (Linear + Bagging + Monotone GBDT + PyTorch DNN) | 0.7864 | **0.7826** | 0.6770 | 0.8728 | 0.8126 | 0.7547 | 0.3430 |
| **10** | **`MultiFamily_LogitStack_Ensemble`** | Cross-Family Ensemble (Linear + Bagging + Monotone GBDT + PyTorch DNN) | 0.7864 | **0.7826** | 0.6799 | 0.8732 | 0.8126 | 0.7547 | 0.3250 |

![Đường cong Precision-Recall và Bảng xếp hạng F1-Score Cuối cùng trên Dây chuyền B](outputs/figures/08_final_pr_curves_and_leaderboard.png)

> **Phân tích Trần Bayes Lý thuyết & Độ hội tụ Đa họ Mô hình (Ước lượng Không Rò rỉ từ Train chiếu lên `X_test`)**:
>
> * Từ xác suất hỏng điều kiện trên tập Train (nhiễu nền ngoài biên `1.96%`, vùng 1 cơ chế `80.3%`, vùng giao đa cơ chế `89.2%`) chiếu lên phân phối đầu vào không nhãn `X_test` (`7.38%` mẫu nằm trong vùng cơ chế hoạt động), công thức kỳ vọng Lipton–Elkan cho **trần Bayes kỳ vọng trên Dây chuyền B là `~0.7862`** tại ngưỡng lý thuyết `τ ≈ 0.426`.
> * Mô hình được chọn hoàn toàn không rò rỉ bởi Aligned Nested IW-OOF (`LogisticRegression_CompactPhase`) đạt **`Test F1 = 0.7826`** (cũng dẫn đầu `Test AUC-ROC = 0.8776`), trong khi mô hình cao nhất bảng xếp hạng F1 là `ExtraTrees` (**`Test F1 = 0.7839`**, `TP=361, FP=83, FN=116`), và dẫn đầu `Test AUC-PR` là `LightGBM` (**`0.6868`**).
> * Việc cả 10 mô hình Vòng 2 thuộc 4 họ thuật toán khác nhau (Linear, Bagging, Monotone GBDT, PyTorch ResNet & Multi-Family Ensembles) cùng hội tụ chặt quanh mức **`0.7826–0.7839`** (chỉ chênh nhau `0–1` mẫu sát biên trên tổng số `6,000` ca) là bằng chứng thực nghiệm rõ ràng rằng hệ thống đã chạm sát giới hạn Bayes lý thuyết của dữ liệu!

---

### 6. Khuyến nghị Bảo trì Chủ động, Hạn chế & Hướng Phát triển

#### 6.1. Insight Vận hành & Khuyến nghị Bảo trì cho Dây chuyền B
1. **Thay dao phòng ngừa tại mốc `240–242 phút`**: Can thiệp ngay trước vách đá gãy mỏi thực nghiệm **`243.95 phút`** (nơi rủi ro nhảy vọt từ ~2% lên ~80%), đồng thời siết ngưỡng sớm hơn với phôi hạng `L` khi chạy tải lớn (`overstrain` tiệm cận **`12,801 phút·Nm`**).
2. **Bù làm mát cưỡng bức cho khí hậu nóng tại Nhà máy B**: Do nhiệt độ môi trường cao hơn `+2.51 K` làm thu hẹp biên độ tản nhiệt $\Delta T$, cần kích hoạt bơm làm mát tăng cường ngay khi $\Delta T < 8.9\text{ K}$ ở các nguyên công phay thô tốc độ thấp (`< 1400 rpm`).
3. **Giám sát cửa sổ Công suất Trục chính trên PLC**: Đặt cảnh báo sớm hai biên khi công suất $P = \tau \cdot \omega$ tiến gần vùng hụt tải ($\le 2,701\text{ W}$) hoặc quá tải ($\ge 11,199\text{ W}$).

#### 6.2. Hạn chế Hiện tại, Tính Di động & Hướng Cải tiến Giai đoạn tới
1. **Hạn chế của dữ liệu cắt ngang tĩnh**: Dữ liệu hiện chỉ chụp ảnh tĩnh theo từng ca, chưa có lịch sử chuỗi thời gian trượt ($\Delta \text{wear}/\Delta t$, tốc độ trôi $\Delta T$ qua 3 ca liên tiếp) hay cảm biến rung MEMS/dòng điện trục chính. Khoảng **`1.96%`** ca nằm ngoài cả 4 cơ chế vẫn hỏng ngẫu nhiên (không thể dự đoán từ 7 biến hiện có), tạo nên trần Bayes tự nhiên `~0.7862`.
2. **Đóng gói Mô hình Di động & Kiểm chứng Tái lập (`outputs/models/`)**: Toàn bộ mô hình Vòng 1, Vòng 2, bộ hiệu chỉnh xác suất OOF (`OOFProbabilityCalibrator`), hai tổ hợp Ensemble và bộ ước lượng Density-Ratio đều được lưu thành artifact `.joblib` kèm `manifest.json` ghi rõ phiên bản thư viện và mã kiểm tra SHA-256 (`python -m mle.artifacts --verify`, đã kiểm chứng **10/10 mô hình Vòng 2 tái lập chính xác `max_abs_prob_diff < 1e-6`**). Nhờ lưu PyTorch weights dưới dạng CPU `state_dict`, chạy `XGBoost` ở chế độ CPU-hist và thay `SplineTransformer` (SciPy `BSpline`) bằng `PortablePiecewiseBasisTransformer` thuần NumPy, các artifact huấn luyện trên Colab GPU nạp chạy an toàn trên máy CPU *(lưu ý kỹ thuật: theo chuẩn `scikit-learn`, các cây Cython như `RandomForest`/`ExtraTrees`/`HistGradientBoosting` cần cùng phiên bản minor `scikit-learn` như ghi trong `manifest.json` khi unpickle)*.
3. **Thích nghi Trực tuyến (Online Adaptation) & Nâng cấp Cảm biến**: Triển khai CLI suy luận trực tiếp (`python -m mle.artifacts --predict <new_shifts.csv>`), thu thập nhãn bảo trì thực tế trong 2–4 tuần đầu vận hành Dây chuyền B để cập nhật prior/ngưỡng trực tuyến (Online Threshold Recalibration) và bổ sung cảm biến rung/nhiệt độ ổ bi theo chuỗi thời gian.

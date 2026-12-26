# Kịch bản Thuyết trình (Presentation Script) — Nhóm 02

**Đề tài:** Dự đoán Hỏng hóc Thiết bị Phay CNC dưới Distribution Shift (Dây chuyền A → Dây chuyền B)  
**Thời lượng mục tiêu:** **16–18 phút** (phần trình bày chính: 16 slides, chừa 2–4 phút đệm trong khung 15–20 phút) + 3 slide Backup Q&A  
**Tốc độ nói khuyến nghị:** ~135–145 tiếng/phút (chậm rãi, nhấn rõ các con số `0.7839`, `0.7862`, `PSI = 1.08`, `ESS = 94.4%`)  
**Chế độ dữ liệu:** `FULL` (CUDA Tesla T4, `4.587,5s`), đồng bộ hoàn toàn với `outputs/pipeline_summary.json`, `bao_cao_tom_tat.md` và mã nguồn `src/mle/`.

---

## 1. Bảng Phân bổ Thời gian & Mốc Kiểm soát (Pacing Checkpoints)

| Slide | Nội dung chính | Khung giờ | Thời lượng | Mốc kiểm tra |
| :---: | :--- | :---: | :---: | :--- |
| **1 / 16** | Trang bìa | `0:00 – 0:30` | `~30s` |  |
| **2 / 16** | Bối cảnh & Mục tiêu | `0:30 – 1:30` | `~60s` |  |
| **3 / 16** | Kiến trúc Pipeline Không Rò rỉ | `1:30 – 2:40` | `~70s` |  |
| **4 / 16** | EDA (1/3): Mất cân bằng & Biến phân loại | `2:40 – 3:30` | `~50s` |  |
| **5 / 16** | EDA (2/3): Dấu hiệu Distribution Shift | `3:30 – 4:30` | `~60s` |  |
| **6 / 16** | EDA (3/3): Tương quan Pearson vs. Mutual Information | `4:30 – 5:30` | `~60s` | Hết EDA (~5:30) |
| **7 / 16** | 4 Cơ chế Hỏng Cơ học Phay CNC | `5:30 – 7:00` | `~90s` |  |
| **8 / 16** | Feature Engineering & Xử lý Mất cân bằng | `7:00 – 8:20` | `~80s` |  |
| **9 / 16** | Chuyển tiếp: Trọng tâm Distribution Shift | `8:20 – 9:10` | `~50s` |  |
| **10 / 16** | Chẩn đoán Shift: PSI, KS-Test & Drift Classifier | `9:10 – 10:30` | `~80s` |  |
| **11 / 16** | Giải pháp Thích nghi Shift Kép | `10:30 – 11:40` | `~70s` | Hết Shift (~11:40) |
| **12 / 16** | Phân tích Lỗi OOF Vòng 1 | `11:40 – 13:00` | `~80s` |  |
| **13 / 16** | 4 Nâng cấp Cốt lõi ở Vòng 2 | `13:00 – 14:20` | `~80s` |  |
| **14 / 16** | Ablation Kiểm soát trên Dây chuyền B | `14:20 – 15:20` | `~60s` |  |
| **15 / 16** | Bảng Xếp hạng Cuối cùng & Trần Bayes | `15:20 – 16:30` | `~70s` | Hết Kết quả (~16:30) |
| **16 / 16** | Khuyến nghị Bảo trì, Hạn chế & Kết luận | `16:30 – 17:30` | `~60s` |  |

> **Mẹo căn giờ:** Nếu đến **Slide 11** bạn đã chạm mốc `12:30`, hãy rút gọn phần liệt kê tham số ở Slide 13 (chỉ nêu 4 ý lớn) để luôn kết thúc phần chính trước `18:30`.

---

## 2. Kịch bản Đọc Chi tiết (Slides 1–16)

### Slide 1 / 16 — Trang bìa  `[0:00 – 0:30 (~30s)]`

[0:00 – 0:30 | ~30s] Chào thầy cô và các bạn. Hôm nay đại diện Nhóm 02, mình xin trình bày bài tập cuối khoá Machine Learning với đề tài: Dự đoán hỏng hóc máy phay CNC dưới hiện tượng Distribution Shift — chuyển giao mô hình từ Dây chuyền A sang Dây chuyền B.
Mục tiêu của chúng mình là trình bày gọn gàng, trực quan những phát hiện cốt lõi, đồng thời đi sâu vào các quyết định kỹ thuật và cơ học thực sự quyết định hiệu năng mô hình. [Nhấn mạnh 3 con số ở dải dưới: Drift AUC giảm từ 0.815 xuống 0.706, Top Test F1 đạt 0.7839, và toàn bộ 15/15 kiểm thử chống rò rỉ dữ liệu đều vượt qua.]

---

### Slide 2 / 16 — Bối cảnh & Mục tiêu  `[0:30 – 1:30 (~60s)]`

[0:30 – 1:30 | ~60s] Đầu tiên là bối cảnh bài toán. Nhà máy cần chuyển từ bảo trì bị động — tức là hỏng mới sửa — sang bảo trì chủ động: dự đoán xác suất máy phay CNC hỏng ở ca kế tiếp (biến nhị phân hong_hoc bằng 0 hoặc 1).
Điểm khó nằm ở chỗ: tập huấn luyện đến từ Dây chuyền A (14.000 ca, vận hành ổn định ~2 năm, tỷ lệ hỏng 7.36%), nhưng khi triển khai thực tế lại chạy trên Dây chuyền B (6.000 ca, tỷ lệ hỏng thực tế 7.95%), đặt ở khí hậu nóng hơn và chạy chế độ tải cắt khác. Nói cách khác, cơ chế vật lý gây hỏng không đổi, nhưng phân phối đầu vào bị dịch chuyển.
Bài trình bày gồm 5 phần bám sát rubric: (1) Kiến trúc chống rò rỉ, (2) Khám phá dữ liệu & 4 cơ chế cơ học, (3) Feature Engineering & mất cân bằng lớp, (4) Phát hiện & xử lý Distribution Shift, và (5) Từ phân tích lỗi đến kết quả kiểm thử độc lập cùng khuyến nghị bảo trì.

---

### Slide 3 / 16 — Kiến trúc Pipeline Không Rò rỉ  `[1:30 – 2:40 (~70s)]`

[1:30 – 2:40 | ~70s] Trước khi chạm vào bất kỳ biểu đồ hay mô hình nào, nguyên tắc số một của nhóm là chống rò rỉ dữ liệu tuyệt đối — Zero Data Leakage.
[Chỉ vào hộp màu đỏ bên phải: HoldoutVault] Ngay từ hàm load_datasets(), toàn bộ 6.000 nhãn y_test của Dây chuyền B bị khoá kín trong đối tượng HoldoutVault với cờ locked=True. Nếu bất kỳ bước EDA, tuning, phân tích lỗi hay tối ưu ngưỡng nào vô tình gọi hàm đọc y_test, chương trình sẽ lập tức ném RuntimeError.
Ở vùng bên trái, toàn bộ bộ biến đổi có trạng thái — từ scaler, encoder, bộ học ngưỡng chuyển pha vật lý, cho tới SMOTE trong lúc so sánh — đều chỉ fit trên tập Train hoặc bên trong từng fold nội bộ. Thậm chí, vòng RandomizedSearchCV dùng seed riêng (SEED) tách khỏi phân hoạch outer 5-fold (SEED+101) để tránh thiên lệch tái sử dụng split. Chỉ ở Stage 7 — sau khi mọi mô hình, calibrator và ngưỡng đã lưu xong — HoldoutVault mới được mở khoá đúng một lần duy nhất để báo cáo kết quả.

---

### Slide 4 / 16 — EDA (1/3): Mất cân bằng & Biến phân loại  `[2:40 – 3:30 (~50s)]`

[2:40 – 3:30 | ~50s] Bước vào phần Khám phá dữ liệu trên tập Train Dây chuyền A. [Chỉ biểu đồ trái] Biến mục tiêu mất cân bằng rõ rệt: chỉ có 1.031 ca hỏng trên 14.000 mẫu, tức 7.36% — nên accuracy sẽ vô nghĩa và metric so sánh chính phải là F1 cùng AUC-PR.
[Chỉ hai biểu đồ giữa và phải] Với hai biến phân loại: hạng sản phẩm loai_san_pham (L/M/H) dịch chuyển rất nhẹ (tỷ lệ L giảm nhẹ từ 50% xuống ~45%), còn ca_lam_viec (Sáng/Chiều/Đêm) gần như giống hệt giữa A và B và có đường tỷ lệ hỏng phẳng gần 7.4% — dấu hiệu sớm cho thấy ca làm việc không mang tín hiệu dự báo hỏng.

---

### Slide 5 / 16 — EDA (2/3): Dấu hiệu Distribution Shift  `[3:30 – 4:30 (~60s)]`

[3:30 – 4:30 | ~60s] Khi đặt phân phối của Dây chuyền A (màu xanh) cạnh Dây chuyền B (màu hồng), hiện tượng Distribution Shift hiện lên rất rõ.
[Chỉ hàng trên] Nhiệt độ môi trường tăng trung bình +2.51 K, nhiệt độ quy trình tăng +1.91 K — tức cả hai cùng dịch chuyển về phía nóng do khí hậu nhà máy B. Đáng chú ý hơn, vì môi trường nóng lên nhanh hơn quy trình, độ chênh lệch tản nhiệt delta_T ở hàng dưới lại bị thu hẹp -0.60 K.
Đồng thời, chế độ cắt ở Dây chuyền B chạy nhanh hơn (+70 rpm) nhưng mômen xoắn thấp hơn (-3.37 Nm). Ngược lại, do_mon_dao (độ mòn dao), power_W và overstrain lại rất ổn định giữa hai dây chuyền.

---

### Slide 6 / 16 — EDA (3/3): Tương quan Pearson vs. Mutual Information  `[4:30 – 5:30 (~60s)]`

[4:30 – 5:30 | ~60s] Biểu đồ này lý giải vì sao chỉ nhìn ma trận tương quan tuyến tính sẽ dễ bỏ sót tín hiệu quan trọng. [Chỉ biểu đồ phải — cột cam Mutual Information vs cột xanh |Pearson r|] Độ mòn dao và ứng suất mỏi overstrain có cả tương quan tuyến tính lẫn phi tuyến cao. Nhưng hãy nhìn công suất power_W và momen_xoan: hệ số Pearson gần bằng 0, nhưng điểm Mutual Information lại nằm trong nhóm dẫn đầu!
Điều đó báo hiệu mối quan hệ phi tuyến đối xứng — cụ thể là hỏng xảy ra ở cả hai đầu quá thấp và quá cao — mà một mô hình tuyến tính thô chắc chắn không thể nhìn thấy nếu không có Feature Engineering cơ học.

---

### Slide 7 / 16 — 4 Cơ chế Hỏng Cơ học Phay CNC  `[5:30 – 7:00 (~90s)]`

[5:30 – 7:00 | ~90s] Dựa trên vật lý gia công cắt gọt và học ngưỡng tự động từ tập Train — tuyệt đối không hardcode — nhóm bóc tách được 4 cơ chế hỏng rất sắc nét, giống như 4 vách đá chuyển pha:
Thứ nhất, Hao mòn dao TWF (biểu đồ dưới trái): tỷ lệ hỏng nằm im quanh mức nền ~2%, nhưng vừa chạm mốc 243.95 phút thì dựng đứng lên khoảng 80%.
Thứ hai, Tản nhiệt kém HDF (trên trái): khi chênh lệch nhiệt độ delta_T <= 8.60 K kết hợp tốc độ quay chậm <= 1379.7 rpm, quạt làm mát cưỡng bức yếu đi và tỷ lệ hỏng vọt lên ~84%.
Thứ ba, Hụt/quá tải Công suất PWF (trên phải): với công suất P = tau * omega (đơn vị Watt), biên nguy cơ tạo hình chữ U: dưới 2.601 W hoặc trên 11.499 W đều hỏng rất nặng.
Và thứ tư, Quá tải ứng suất mỏi OSF (dưới phải): tích độ mòn nhân mômen xoắn tăng dần ngưỡng chịu đựng theo hạng chất lượng phôi: L khoảng 12.801, M khoảng 13.726, và H khoảng 14.651 phút nhân Nm. Mọi ngưỡng này đều được học tự động nội fold bằng thuật toán entropy stump, 2D coordinate descent cho HDF và pooled linear grade-offset cho OSF.

---

### Slide 8 / 16 — Feature Engineering & Xử lý Mất cân bằng  `[7:00 – 8:20 (~80s)]`

[7:00 – 8:20 | ~80s] Để kiểm chứng từng giả thuyết, chúng mình chạy ablation 5-Fold Stratified CV hoàn toàn trên Train.
[Chỉ bảng trái] Với biến cảm biến gốc, LogisticRegression chỉ đạt OOF F1 là 0.3000. Khi bổ sung đặc trưng cơ học thuần, RandomForest tăng từ 0.6840 lên 0.7635 và XGBoost tăng từ 0.6884 lên 0.7672. Bước nhảy lớn nhất xuất hiện ở cấu hình 4: bỏ T_air/T_proc thô, bỏ ca_lam_viec nhiễu và thêm cổng chuyển pha học nội fold — cả ba mô hình LogisticRegression, RandomForest và XGBoost cùng hội tụ lên 0.7750!
[Chỉ bảng phải] Về mất cân bằng lớp, nhiều người thường mặc định dùng SMOTE. Nhưng thực nghiệm cho thấy SMOTE nội suy k-NN vô tình rải điểm giả băng qua các vách đá chuyển pha cơ học sắc nét, làm RandomForest tụt từ 0.7651 xuống 0.7470 và XGBoost từ 0.7696 xuống 0.7495. Vì vậy, nhóm quyết định không dùng SMOTE, mà kết hợp class_weight vừa phải cùng hiệu chỉnh xác suất và tối ưu ngưỡng quyết định.

---

### Slide 9 / 16 — Chuyển tiếp: Trọng tâm Distribution Shift  `[8:20 – 9:10 (~50s)]`

[8:20 – 9:10 | ~50s] Bây giờ là phần trọng tâm nhất của đồ án: Phát hiện và xử lý Distribution Shift. Ba con số này tóm gọn toàn bộ câu chuyện của chúng mình:
Một là PSI của nhiệt độ môi trường lên tới 1.08 — gấp hơn 4 lần ngưỡng cảnh báo mạnh 0.25.
Hai là khi đưa dữ liệu qua không gian bất biến vật lý, khả năng phân biệt Train và Test của Drift Classifier giảm mạnh từ AUC 0.8151 xuống 0.7055.
Và ba là kích thước mẫu hiệu dụng ESS khi tái trọng số tăng từ 41.8% lên 60.7%, và đạt 94.4% khi áp dụng kỹ thuật điều hoà Shimodaira ở bước huấn luyện. Giờ ta xem chi tiết cách nhóm đo lường và xử lý.

---

### Slide 10 / 16 — Chẩn đoán Shift: PSI, KS-Test & Drift Classifier  `[9:10 – 10:30 (~80s)]`

[9:10 – 10:30 | ~80s] Để định lượng shift một cách khách quan mà không dùng nhãn Test, nhóm kết hợp 3 công cụ: PSI chia theo 10 quantile fit trên Train, kiểm định hai mẫu KS-Test, và mô hình Drift Classifier RandomForest 5-fold.
[Chỉ biểu đồ trái — PSI] Ba biến có PSI vượt ngưỡng mạnh 0.25 là nhiet_do_moi_truong (1.08, KS 0.43), nhiet_do_quy_trinh (0.55, KS 0.31) và delta_T (0.32, KS 0.23). Tốc độ quay và mômen xoắn chỉ shift nhẹ (0.16 và 0.12), còn độ mòn dao, power_W, overstrain và ca làm việc hoàn toàn ổn định.
[Chỉ biểu đồ phải — Drift Classifier] Trên không gian thô, Drift Classifier đạt OOF AUC 0.8151 và chỉ đích danh hai thủ phạm số 1 là nhiệt độ môi trường và nhiệt độ quy trình — mặc dù T_air lại có MI gần bằng 0 với nhãn hỏng! Điểm quan trọng là delta_T dù shift mạnh nhưng mang tín hiệu vật lý HDF nên ta giữ lại, chỉ loại hai nhiệt độ thô.

---

### Slide 11 / 16 — Giải pháp Thích nghi Shift Kép  `[10:30 – 11:40 (~70s)]`

[10:30 – 11:40 | ~70s] Từ chẩn đoán đó, nhóm thiết kế giải pháp thích nghi kép hoàn toàn không dùng y_test:
Lớp thứ nhất là Causal Feature Pruning: loại bỏ T_air và T_proc thô (vốn chỉ phản ánh khí hậu vùng miền), giữ lại delta_T bất biến theo độ lệch nhiệt độ đồng đều, và tách riêng bước loại biến nhiễu ca_lam_viec (0 tín hiệu).
Lớp thứ hai là Tempered Importance Reweighting theo Shimodaira (2000). Chúng mình ước lượng tỷ số mật độ w_phys(x) = P_B(x) / P_A(x) bằng HistGradientBoosting 5-fold OOF có điều chuẩn. [Chỉ biểu đồ phải] Trên không gian thô, đuôi trọng số kéo dài khiến ESS tụt còn 41.8%. Sau khi pruning, ESS tăng lên 60.7%. Tuy nhiên khi huấn luyện mô hình cây, trọng số quá nhọn vẫn tăng phương sai chia nhánh — nên nhóm hạ mũ gamma = 0.35 để đưa ESS lúc train lên 94.4%, trong khi vẫn giữ nguyên w_phys mũ 1.0 khi chấm CV, hiệu chỉnh xác suất và chọn ngưỡng.

---

### Slide 12 / 16 — Phân tích Lỗi OOF Vòng 1  `[11:40 – 13:00 (~80s)]`

[11:40 – 13:00 | ~80s] Trước khi sang Vòng 2, nhóm thực hiện phân tích lỗi chuyên sâu trên toàn bộ 14.000 dự đoán OOF Vòng 1 để đảm bảo mọi cải tiến đều dựa trên bằng chứng định lượng, không đoán mò.
[Chỉ biểu đồ trái] Đầu tiên, nhóm tách rõ hai loại lỗi: trên 7 cảm biến tĩnh, sàn Bayes bất khả kháng là 438 lỗi (182 máy không hỏng nằm trong vùng nguy hiểm và 256 ca hỏng ngẫu nhiên ngoài biên). Phần còn lại mới là lỗi biên có thể giảm. Ta thấy XGBoost chỉ còn 36 lỗi biên, nhưng LogisticRegression còn tới 229 lỗi và TabularResNet DNN tới 364 lỗi — chủ yếu là cảnh báo giả ở vùng sát biên Near-Boundary (nơi tỷ lệ hỏng thực chỉ 1.63%).
[Chỉ biểu đồ phải] Thứ hai, tuning Vòng 1 theo average_precision không trọng số gây lệch hiệu chỉnh xác suất khá rõ, với ECE lên tới 0.0372. Thứ ba, quan trọng nhất cho ensembling: trong 36 lỗi biên của XGBoost, các họ phi-GBDT cứu đúng 28 mẫu, tức 77.8%! Bằng chứng này dẫn thẳng sang 4 nâng cấp của Vòng 2.

---

### Slide 13 / 16 — 4 Nâng cấp Cốt lõi ở Vòng 2  `[13:00 – 14:20 (~80s)]`

[13:00 – 14:20 | ~80s] Bốn nâng cấp Vòng 2 đều giải quyết trực tiếp 4 nút thắt vừa phát hiện từ OOF Vòng 1:
Một — Phase Learner nâng cấp nội fold: dùng 2D Box Coordinate Descent cho HDF và Pooled Linear Grade-Offset cho OSF giúp ổn định hạng sản phẩm H ít mẫu, đồng thời làm sạch nhiễu số thực float64 của delta_T.
Hai — Ràng buộc đơn điệu vật lý (+1) cho cả 4 họ GBDT độ phân giải cao (XGBoost max_bin=1024, LightGBM 1023, CatBoost 512) cùng việc chuyển mô hình tuyến tính từ 231 chiều spline ở Vòng 1 (`LogisticRegression_Spline`, vốn sẽ phình 716 chiều nếu mở rộng) sang 21 chiều pha gọn (`LogisticRegression_CompactPhase`, bỏ biến đổi Spline). Nhờ đó, số mẫu có xác suất lửng lơ [0.15, 0.65] giảm từ 260–886 xuống chỉ còn 3–49 mẫu.
Ba — Tuning theo IW-NegBrier, hiệu chỉnh xác suất có cổng Brier trên cùng phân hoạch 5-fold (chỉ giữ khi giảm Brier ≥ 1e-4), và chọn ngưỡng đồng thuận 50/50 giữa Bootstrap-LCB Plateau và Lipton–Elkan Plug-in Expected F1 trên X_test không nhãn.
Bốn — Xây dựng 2 Cross-Family Ensembles (Simplex và LogitStack) kết hợp đủ 4 họ: Linear, Bagging, Monotone GBDT và PyTorch ResNet DNN.

---

### Slide 14 / 16 — Ablation Kiểm soát trên Dây chuyền B  `[14:20 – 15:20 (~60s)]`

[14:20 – 15:20 | ~60s] Sau khi hoàn tất huấn luyện, lưu artifact và khoá toàn bộ quyết định, HoldoutVault mới được mở khoá đúng một lần để đánh giá trên 6.000 ca Dây chuyền B.
[Chỉ biểu đồ ablation] Biểu đồ so sánh 5 cấu hình lũy tiến trên 3 họ mô hình đại diện: Linear (xanh đậm), GBDT (xanh ngọc) và PyTorch ResNet DNN (xanh lá). Đáng chú ý ở hàng cấu hình 2: nếu chỉ tái trọng số trên không gian thô (ESS thấp 41.8%), hiệu năng của LR và DNN thậm chí còn giảm nhẹ do phương sai trọng số! Chỉ khi chuyển sang trọn bộ Vòng 2 ở hàng dưới cùng — bất biến vật lý, gamma 0.35, phase gates, đơn điệu và ngưỡng hiệu chỉnh — cả 3 họ đều bứt phá đồng loạt lên 0.7826: LogisticRegression tăng +0.1143, TabularResNet tăng +0.1204, và XGBoost tăng +0.0369.

---

### Slide 15 / 16 — Bảng Xếp hạng Cuối cùng & Trần Bayes  `[15:20 – 16:30 (~70s)]`

[15:20 – 16:30 | ~70s] Đây là kết quả tổng kết trên Dây chuyền B.
[Chỉ biểu đồ PR Curve bên trái] Đường cong Precision-Recall của cả 10 mô hình Vòng 2 gần như chồng khít lên nhau với diện tích AUC-PR từ 0.6715 đến 0.6868 (dẫn đầu bởi LightGBM), cho thấy thứ tự xếp hạng rủi ro cực kỳ ổn định.
[Chỉ biểu đồ cột bên phải và đường đứt nét đỏ] Điều ấn tượng nhất nằm ở đường đứt nét màu đỏ: trần Bayes lý thuyết trên Dây chuyền B — ước lượng hoàn toàn không rò rỉ từ tỷ lệ hỏng của Train chiếu lên X_test không nhãn — đạt khoảng 0.7862 tại ngưỡng lý thuyết 0.426. Và toàn bộ 10 mô hình Vòng 2 thuộc 4 họ khác nhau đều hội tụ chặt trong khoảng 0.7826 đến 0.7839 — tức chỉ chênh nhau đúng 0 đến 1 mẫu sát biên trên tổng cộng 6.000 ca! Cao nhất F1 là ExtraTrees (0.7839, TP=361, FP=83, FN=116), trong khi mô hình được chọn mù qua Nested IW-OOF là LogisticRegression_CompactPhase đạt 0.7826 và cũng dẫn đầu ROC-AUC với 0.8776.

---

### Slide 16 / 16 — Khuyến nghị Bảo trì, Hạn chế & Kết luận  `[16:30 – 17:30 (~60s)]`

[16:30 – 17:30 | ~60s] Để khép lại phần trình bày, nhóm xin đúc kết 3 khuyến nghị bảo trì hành động ngay được cho Dây chuyền B cùng hướng cải tiến tiếp theo.
[Chỉ cột trái] Về vận hành: (1) lên lịch thay dao phòng ngừa ở mốc 240–242 phút, ngay trước vách đá gãy mỏi 243.95 phút, và siết sớm hơn với phôi hạng L; (2) kích hoạt làm mát cưỡng bức khi delta_T xuống dưới 8.9 K ở tốc độ thấp dưới 1400 rpm do khí hậu nhà máy B nóng hơn; (3) gắn cảnh báo PLC hai biên công suất gần mức 2.7 kW và 11.2 kW.
[Chỉ cột phải] Về hạn chế: dữ liệu hiện tại chỉ là ảnh chụp tĩnh từng ca, nên khoảng 1.96% ca nằm ngoài 4 cơ chế vẫn hỏng ngẫu nhiên — chính là trần Bayes ~0.7862. Giai đoạn tiếp theo có thể bổ sung cảm biến rung MEMS và chuỗi thời gian trượt tốc độ mòn, đồng thời hiệu chỉnh ngưỡng trực tuyến khi có nhãn bảo trì thực tế 2–4 tuần đầu. Toàn bộ 10/10 model artifacts đã được đóng gói di động kèm mã SHA-256 để tái lập ngay trên máy bất kỳ.
Xin cảm ơn thầy cô và các bạn đã lắng nghe — nhóm sẵn sàng trả lời câu hỏi ạ!

---

## 3. Hướng dẫn Sử dụng Slide Backup (Q&A)

### B1 — Bảng đầy đủ 10 mô hình & Công thức Trần Bayes

[Backup B1 — Mở khi được hỏi chi tiết từng mô hình hoặc cách tính trần Bayes] Bảng này liệt kê đủ 10 mô hình Vòng 2 (8 base + 2 ensembles) từ 07_round2_final_test_leaderboard.csv. Trần Bayes tính bởi estimate_leak_free_bayes_f1_ceiling() trong src/mle/shift.py: từ tỷ lệ hỏng Train (ngoài biên 1.96%, 1 cơ chế 80.31%, ≥2 cơ chế 89.23%), chiếu lên phân bố đầu vào không nhãn X_test (7.38% mẫu thuộc vùng hoạt động), tối ưu Lipton–Elkan expected F1 cho ra ~0.7862 tại ngưỡng lý thuyết τ ≈ 0.4265.

### B2 — Đa dạng Họ Mô hình & Trọng số Ensemble

[Backup B2 — Mở khi được hỏi về ensembling hoặc vì sao Ensemble không vượt ExtraTrees trên Test] Trên 1.880 mẫu Active + Near-Boundary, tương quan Spearman giữa DNN với các họ GBDT chỉ khoảng 0.728–0.776 — khẳng định đa dạng thực chất. Simplex tối ưu 0.5*w_BCE + 2.5*w_Brier + 1.5e-3*L2 dispersion (tránh sụp đổ về 1 mô hình khi Brier sát nhau). Chênh lệch giữa 0.7826 và ExtraTrees 0.7839 chỉ là đúng 1 mẫu TP sát biên trên 6.000 ca (360 vs 361 TP), nằm hoàn toàn trong phương sai hữu hạn.

### B3 — Tái lập, Đóng gói Artifact & Kiểm thử Tự động

[Backup B3 — Mở khi được hỏi về code, tính tái lập hoặc triển khai sản xuất] Mọi artifact huấn luyện ở chế độ FULL trên Colab Tesla T4 GPU (~76.5 phút) đã được lưu trong outputs/models/ kèm SHA-256 manifest.json. PyTorch lưu CPU state_dict, XGBoost chạy device='cpu' hist, Linear dùng PortablePiecewiseBasisTransformer thuần NumPy (loại hoàn toàn lỗi SciPy BSpline). Kiểm chứng CLI python -m mle.artifacts --verify cho 10/10 mô hình Vòng 2 đạt max_abs_prob_diff < 1e-6; và tests/test_no_leakage.py đạt 15/15 unit tests. Lưu ý duy nhất: cây Cython của sklearn (RF/ET/HGB) cần cùng minor version 1.6.1 khi unpickle.

---

## 4. Bộ 18 Câu hỏi Phản biện (Q&A Defense Sheet — Có dẫn chứng Code & Toán học)

### Phần A — Câu hỏi Cốt lõi (Q1–Q8)

### Q1. Tại sao nhóm **không dùng SMOTE** để xử lý mất cân bằng lớp (`7.36%`)?
- **Trả lời ngắn:** SMOTE nội suy tuyến tính giữa k láng giềng (`k=5`), vô tình **tạo mẫu hỏng giả xuyên qua các vách đá chuyển pha cơ học sắc nét** (ví dụ `do_mon_dao ≈ 243.95` phút). Thực nghiệm 5-Fold CV (`02_imbalance_strategies_cv.csv`) cho thấy SMOTE làm OOF F1 giảm ở cả 3 mô hình: `RandomForest` (`0.7651 → 0.7470`), `XGBoost` (`0.7696 → 0.7495`), `LR_Spline` (`0.6955 → 0.6879`).
- **Dẫn chứng code:** `src/mle/features.py` (so sánh `class_weight` nhẹ + `evaluate_nested_oof_threshold` vs `ImbPipeline` với `SMOTE`).

### Q2. Tại sao dùng **Tempered Weight `w_phys^0.35`** khi train thay vì `w_phys^1.0`?
- **Trả lời ngắn:** Theo Shimodaira (2000), trọng số tỷ số mật độ mũ `1.0` giảm thiên lệch miền đích nhưng làm tăng mạnh phương sai chia nhánh trên mẫu hữu hạn (`ESS` tụt còn `60.68%` ở `physics_invariant`, thậm chí `41.80%` ở `raw`). Mũ `γ = 0.35` nâng **Train ESS lên `94.41%`**, ổn định quá trình học cây/mạng nơ-ron. Trong khi đó, nhóm **vẫn giữ nguyên `w_phys^1.0`** ở mọi bước đánh giá miền đích (`IW-NegBrier` CV scoring, Brier calibration và chọn mô hình Nested IW-OOF).
- **Dẫn chứng code:** `src/mle/shift.py::compute_tempered_weights()` & `src/mle/tuning.py::_make_iw_neg_brier_scorer()`.

### Q3. `delta_T` có **`PSI = 0.3195` (Shift mạnh)**, sao nhóm lại giữ nó mà chỉ bỏ `T_air` và `T_proc`?
- **Trả lời ngắn:** Đây là nguyên tắc **Causal Shift Pruning** thay vì loại biến mù theo PSI. `nhiet_do_moi_truong` (`PSI=1.08`) có `MI ≈ 0` với nhãn hỏng (chỉ phản ánh khí hậu vùng miền), nên bỏ đi không mất tín hiệu mà giảm mạnh `Drift AUC` (`0.8151 → 0.7055`). Ngược lại, `ΔT = T_proc − T_air` trực tiếp điều khiển cơ chế vật lý **HDF** (tản nhiệt kém khi `ΔT ≤ 8.60 K & RPM ≤ 1379.7`) — loại `ΔT` sẽ phá hỏng hoàn toàn khả năng phát hiện lỗi HDF. Ta xử lý shift của `ΔT` bằng **importance reweighting (`w_phys`)** chứ không xoá bỏ cơ chế nhân quả.
- **Dẫn chứng code:** `src/mle/features.py::CNCMechanicalFeatureTransformer(drop_raw_temperatures=True)` & `tests/test_no_leakage.py::test_raw_temperature_invariance_under_uniform_climate_shift`.

### Q4. Làm sao nhóm chứng minh **100% không có Data Leakage** (cả gián tiếp qua tuning/ngưỡng/EDA)?
- **Trả lời ngắn:** Bốn lớp bảo vệ cứng: (1) `HoldoutVault` khoá riêng `__y_test` (`_locked=True`), mọi truy cập sớm ném `RuntimeError` và ghi `access_log`; (2) Mọi transformer có trạng thái (scaler, encoder, phase-gate stumps) chỉ `.fit()` trong từng fold Train; (3) `RandomizedSearchCV` dùng `StratifiedKFold(SEED)` **tách khỏi** outer OOF `StratifiedKFold(SEED+101)` để không tái sử dụng split khi chọn siêu tham số; (4) `test_no_leakage.py` (**15/15 PASS**) kiểm tra trực tiếp bằng cách phá `X_test` (`+1000 K`, `×50 RPM`) xác nhận output Train không đổi dù `0.0`.
- **Dẫn chứng code:** `src/mle/data.py::HoldoutVault`, `src/mle/tuning.py::make_aligned_oof_splits()`, `tests/test_no_leakage.py`.

### Q5. Vì sao nhóm học ngưỡng chuyển pha bằng **Alternating 2D Box (HDF)** và **Pooled Linear Grade-Offset (OSF)**?
- **Trả lời ngắn:** Hai lỗi tinh vi thường gặp nếu dùng cây quyết định ngây thơ: (a) với HDF (`ΔT ≤ dt_c & RPM ≤ rpm_c`), duyệt tham lam nhánh con dễ lệch biên, nên `features.py` khởi tạo từ đường đi tới lá tỷ lệ hỏng cao nhất rồi tinh chỉnh 4 vòng **alternating 1D entropy stumps**; (b) với OSF, hạng chất lượng cao `H` có rất ít ca hỏng dương → fit riêng từng hạng bị phương sai cao. Học chung `overstrain − β·grade_ord ≥ t₀` (81 điểm `β`, chọn **median plateau** trong `0.05 nats`) đảm bảo `L < M < H` ổn định (`12.801 < 13.726 < 14.651`).
- **Dẫn chứng code:** `src/mle/features.py::_fit_2d_hdf_box()` và `_fit_pooled_osf_thresholds()`.

### Q6. Vì sao `LogisticRegression` (V1: Spline → V2: CompactPhase, `+0.1143`) và `TabularResNet_DNN` (`+0.1204`) tăng mạnh nhất ở Vòng 2?
- **Trả lời ngắn:** Ở Vòng 1, các hàm mượt (`LogisticRegression_Spline` & MLP/ResNet) bị **nhòe biên hai phía** tại vùng Near-Boundary (`1.63%` hỏng): `LR` sinh `178` FP & `44` FN, `DNN` sinh `224` FP & `103` FN. Sang Vòng 2, mô hình tuyến tính bỏ hoàn toàn biến đổi Spline `231D` (vốn sẽ phình `716D` đa cộng tuyến) và chuyển sang **`LogisticRegression_CompactPhase`** với **`21D` gọn (`COMPACT_PHASE_NUMERIC_COLS`)** gồm cổng pha cứng/mềm, giúp cả `LR` lẫn `DNN` tách sắc biên chuyển pha, kéo số mẫu lửng lơ `[0.15, 0.65]` từ `807–886` xuống còn `3–6` mẫu!
- **Dẫn chứng code:** `src/mle/features.py::COMPACT_PHASE_NUMERIC_COLS`, `src/mle/models.py::TabularResNetClassifier`, `outputs/tables/05_error_analysis_reducibility.csv`.

### Q7. Sao **Ensemble** (`0.7826`) lại thấp hơn `ExtraTrees` (`0.7839`) một chút trên tập Test?
- **Trả lời ngắn:** Chênh lệch `0.0013` F1 tương ứng **chỉ đúng 1 mẫu TP duy nhất** sát biên trên tổng `6.000` ca (`ExtraTrees`: `TP=361, FP=83, FN=116` vs các mô hình khác: `TP=360, FP=83, FN=117`). Cả 10 mô hình đều nằm trong dải `0.7826–0.7839`, sát trần Bayes lý thuyết `~0.7862`. Do đó, `LogisticRegression_CompactPhase` (`AUC-ROC = 0.8776`, **Blind Nested IW-OOF Champion**) hay `Simplex Ensemble` đều là lựa chọn triển khai bền vững tương đương.
- **Dẫn chứng code:** `src/mle/experiments_round2.py::run_round2_models_and_ensemble()`, `outputs/tables/07_round2_final_test_leaderboard.csv`.

### Q8. Khi triển khai thực tế trên máy tính/server khác mà **không có GPU**, mô hình có chạy lại chính xác không?
- **Trả lời ngắn:** Có. `TabularResNetClassifier.__getstate__()` chuyển trọng số PyTorch sang CPU `state_dict`; `XGBoost` chạy `device='cpu'` (`tree_method='hist'`) tránh lỗi pickle CUDA; `PortablePiecewiseBasisTransformer` viết thuần NumPy loại bỏ lỗi deserialization của SciPy `BSpline`. Toàn bộ 10/10 model Vòng 2 có mã kiểm tra **SHA-256** trong `manifest.json` và đạt `max_abs_prob_diff < 1e-6` qua lệnh `python -m mle.artifacts --verify`. Lưu ý duy nhất: các cây Cython của `scikit-learn` (`RF`, `ET`, `HGB`) cần cùng minor version (`1.6.1`) như ghi trong manifest.
- **Dẫn chứng code:** `src/mle/artifacts.py`, `src/mle/models.py::__getstate__()`, `src/mle/features.py::PortablePiecewiseBasisTransformer`.

---

### Phần B — Câu hỏi Chuyên sâu / Khó (Toán học, Cơ chế Mô hình, Siêu tham số & Edge Cases: Q9–Q18)

### Q9. *(Chứng minh toán học)* Vì sao ngưỡng Bayes tối ưu cho F1-Score lại xấp xỉ $\tau^* = F_1^* / 2$ (khoảng `0.39–0.43`), chứ **không phải `0.5`** (như Accuracy) hay tỷ lệ hỏng nền **`7.95%`**?
- **Chứng minh trực tiếp (Lipton–Elkan–Naryanaswamy, 2014):** Giả sử mô hình đã hiệu chỉnh chuẩn xác suất hậu nghiệm $p(x) = P(Y=1 \mid x)$, với kỳ vọng $F_1^* = \frac{2\mathbb{E}[\text{TP}]}{\mathbb{E}[P] + \text{PP}}$ tại quyết định tối ưu (trong đó $\text{PP}$ là số ca dự đoán dương). Nếu ta bổ sung thêm đúng 1 mẫu biên $x$ vào tập dự đoán dương, $\text{PP}$ tăng lên $\text{PP}+1$ và $\mathbb{E}[\text{TP}]$ tăng thêm $p(x)$:
  $$F_1^{\text{mới}} > F_1^* \iff \frac{2(\mathbb{E}[\text{TP}] + p(x))}{\mathbb{E}[P] + \text{PP} + 1} > \frac{2\mathbb{E}[\text{TP}]}{\mathbb{E}[P] + \text{PP}} \iff 2p(x) > \frac{2\mathbb{E}[\text{TP}]}{\mathbb{E}[P] + \text{PP}} = F_1^* \iff p(x) > \frac{F_1^*}{2}.$$
- **Áp dụng vào bài toán:** Vì trần Bayes trên Dây chuyền B là $F_1^* \approx 0.7862$, ngưỡng lý tưởng trên hậu nghiệm liên tục là $\tau^* \approx 0.7862 / 2 = \mathbf{0.3931}$. Với hậu nghiệm rời rạc 3 mức của 4 cơ chế (`{0.0196, 0.8031, 0.8923}`), mọi ngưỡng trong khoảng trống `(0.0196, 0.8031)` đều cho cùng phân hoạch tối ưu, nên thuật toán **plateau-midpoint** (`calibrate_threshold_plugin_expected_f1`) chọn trung điểm `0.4265` để tối đa hoá biên an toàn.
- **Khác biệt với Accuracy / Base-rate:** Accuracy có hàm mất mát tuyến tính symmetric nên ngưỡng luôn là `0.5`; còn F1 bất đối xứng (phạt cả FP lẫn FN theo mẫu số `2TP + FP + FN`), nên mô hình mạnh hơn ($F_1^* \to 1$) kéo $\tau^* \to 0.5$, mô hình yếu hơn ($F_1^* \to 0.4$) phải hạ $\tau^* \to 0.2$ để gom thêm Recall.
- **Dẫn chứng code:** `src/mle/shift.py::calibrate_threshold_plugin_expected_f1()` & `estimate_leak_free_bayes_f1_ceiling()`.

### Q10. *(Nghịch lý ngưỡng)* Tại sao `TabularResNet_DNN` chọn ngưỡng cuối **`0.5240`** — cao hơn hẳn cả 7 mô hình cây (`0.2940–0.3100`) — nhưng lại ra **đúng cùng ma trận nhầm lẫn** (`TP=360, FP=83, FN=117`)?
- **Giải thích từ log thực nghiệm (`06_round2_oof_summary.csv`):**
  - Ở `TabularResNet_DNN`: **`thr_iw_oof = 0.6875`** (rất cao!), còn **`thr_plugin_test = 0.3605`** → đồng thuận 50/50 kéo ngưỡng về **`0.5240`**.
  - **Vì sao `thr_iw_oof` vọt lên `0.6875`?** Do `TabularResNet_DNN` ở Vòng 2 tách nhị phân cực sắc (chỉ còn đúng **`3`** mẫu lửng lơ trong `[0.15, 0.65]`, ít nhất cả 8 mô hình — so với `20–54` mẫu ở nhóm cây!). Vì vùng trống giữa cụm an toàn (`p ≈ 0.02`) và cụm nguy hiểm (`p ≈ 0.80`) quá rộng, đường cong Bootstrap-LCB F1 gần như nằm ngang, và một gợn tăng rất nhỏ do trọng số hữu hạn quanh `p = 0.6875` (`iw_oof_f1_opt = 0.7881` vs `nested = 0.7821`) đẩy trung điểm LCB lệch lên `0.6875`.
  - **Vì sao Test F1 vẫn y hệt `0.7826`?** Vì trên 6.000 mẫu Line B, **gần như không có mẫu nào rơi vào khoảng trống `[0.29, 0.52]`** — bằng chứng rõ ràng cho tính phân tách sắc nét của không gian cổng pha Vòng 2!
  - **Lưu ý triển khai:** Phép trung bình đồng thuận `0.5 * (t_iw + t_plugin)` chính là lưới an toàn giúp cứu `DNN` khỏi quyết định ngưỡng cực đoan `0.6875` nếu dữ liệu thực tế sau này có thêm nhiễu.
- **Dẫn chứng code:** `src/mle/features.py::find_bootstrap_f1_threshold()` & `src/mle/shift.py::calibrate_threshold_under_shift()`.

### Q11. *(Chứng minh tỷ số mật độ & giới hạn ESS)* Hãy chứng minh công thức $w(x) = \frac{N_A}{N_B}\frac{q(D=1 \mid x)}{1 - q(D=1 \mid x)}$. Con số `unclipped_mean = 0.9914` nói lên điều gì, và **khi nào `ESS` cao vẫn có thể đánh lừa ta**?
- **Chứng minh bằng định lý Bayes:** Gộp tập Train ($D=0$, $N_A=14{,}000$) và Test ($D=1$, $N_B=6{,}000$) với xác suất tiền nghiệm $\pi_0 = \frac{N_A}{N_A+N_B}$, $\pi_1 = \frac{N_B}{N_A+N_B}$. Gọi $q(x) = P(D=1 \mid x)$ là xác suất mẫu $x$ đến từ Dây chuyền B:
  $$\frac{q(x)}{1 - q(x)} = \frac{P(x \mid D=1)\,\pi_1}{P(x \mid D=0)\,\pi_0} = \frac{P_B(x)}{P_A(x)} \cdot \frac{N_B}{N_A} \implies w(x) = \frac{P_B(x)}{P_A(x)} = \frac{N_A}{N_B}\cdot\frac{q(x)}{1 - q(x)}.$$
- **Kiểm định toán học `unclipped_mean = 0.9914`:** Với mọi bộ ước lượng $q(x)$ hiệu chỉnh chuẩn, kỳ vọng trên tập Train phải bằng đúng 1:
  $$\mathbb{E}_{x \sim P_A}[w(x)] = \int \frac{P_B(x)}{P_A(x)} P_A(x)\,dx = \int P_B(x)\,dx = 1.$$
  Trong `pipeline_summary.json`, **`unclipped_density_ratio_mean_phys = 0.9914`** (sai lệch `< 0.9%` so với lý thuyết `1.0`), xác nhận mô hình `HistGradientBoostingClassifier` OOF ước lượng $q(x)$ rất chuẩn xác!
- **Khi nào `ESS` cao vẫn nguy hiểm?** Có 2 giả định ẩn:
  1. *Support violation:* Nếu tồn tại vùng $x$ có $P_B(x) > 0$ nhưng $P_A(x) \approx 0$ (máy B chạy ở dải tải chưa từng xuất hiện trên A), việc `clip(raw_ratio, 0.25, 4.5)` giữ `ESS` đẹp nhưng **âm thầm tạo thiên lệch cắt cụt** (truncation bias) ở đuôi phân phối.
  2. *Covariate shift vs. Concept drift:* Reweighting chỉ đúng khi $P_A(Y \mid X) = P_B(Y \mid X)$. Ở bài toán này giả định hợp lý vì hai dây chuyền dùng **cùng dòng máy CNC tuân theo cùng định luật cơ học** — nếu nhà máy B thay đổi loại dao/vật liệu phôi khiến ngưỡng hỏng vật lý đổi thì $w(x)$ sẽ không giải quyết được.
- **Dẫn chứng code:** `src/mle/shift.py::compute_density_ratio_weights()`.

### Q12. *(Cơ chế Scoring Rule & Siêu tham số)* Tại sao ở Vòng 1 các mô hình hay chọn `scale_pos_weight = 2.0` / `class_weight = {1: 1.5–2.0}`, nhưng sang Vòng 2 **hầu hết đều tự động chọn `1.0` / `None`** (`XGB`, `LGB`, `CatBoost`, `LR`, `DNN`)?
- **Số liệu trực tiếp (`pipeline_summary.json`):**
  - *Vòng 1 (tune theo `average_precision`):* `CatBoost spw=2.0`, `DNN pos_weight=2.0`, `LR cw={1:1.5}`, `RF cw={1:1.5}`, `ET cw={1:2.0}`.
  - *Vòng 2 (tune theo `IW-NegBrier`):* **`XGB spw=1.0`, `LGB spw=1.0`, `CatBoost spw=1.0`, `LR cw=None`, `DNN pos_weight=1.0`**. Chỉ còn `RF cw={1:1.5}` và `ET cw={1:1.5}`.
- **Lý do toán học cốt lõi:**
  - `average_precision` chỉ quan tâm **thứ tự xếp hạng** (bất biến qua phép biến đổi đơn điệu), nên tăng `spw > 1` không bị phạt dù nó **đẩy log-odds lệch lên $+\ln(\text{spw})$** và làm phồng xác suất dự đoán.
  - Ngược lại, **Brier Score** $S(p, y) = (y - p)^2$ là một **strictly proper scoring rule** — nghiệm tối ưu duy nhất là xác suất hậu nghiệm thực $p^*(x) = P(Y=1 \mid x)$. Mọi phép nhân `spw > 1` đều phá vỡ sự cân bằng xác suất và bị `IW-NegBrier` trừng phạt ngay trong `RandomizedSearchCV`!
  - **Bằng chứng xác nhận chéo (`r2_calibration_modes`):** 6 mô hình tự chọn `spw=1.0/None` đều **giữ nguyên `raw`** (vì hậu nghiệm đã chuẩn, Platt/Isotonic không cải thiện IW-Brier quá `1e-4`), trong khi **đúng 2 mô hình duy nhất giữ `cw={1:1.5}`** là `RandomForest` và `ExtraTrees` lại là 2 mô hình duy nhất **phải kích hoạt hiệu chỉnh** (`RF → platt`, `ET → platt_isotonic`)!
- **Dẫn chứng code:** `src/mle/tuning.py::_make_iw_neg_brier_scorer()` & `src/mle/experiments_round2.py::select_best_calibrated_probabilities()`.

### Q13. *(Kiến trúc Ensemble)* Tại sao `TabularResNet_DNN` nhận trọng số cao nhất (**`41.15%`**) trong `MultiFamily_Simplex_Ensemble`, trong khi cả `XGBoost` + `LightGBM` + `HistGBDT` cộng lại chỉ có **`~6.36%`**?
- **Hai lý do định lượng rất bất ngờ (trái trực giác "GBDT luôn thắng tabular"):**
  1. **Thắng trực tiếp trên hàm mất mát xác suất:** Trên `06_round2_oof_summary.csv`, ở Vòng 2 chính **`TabularResNet_DNN` đạt `IW-Brier` THẤP NHẤT (`0.030491`) và `IW-AUC-PR` CAO NHẤT (`0.6915`) trong cả 8 mô hình nền!** (tốt hơn `CatBoost 0.030737`, `LR 0.030761`, `XGB 0.030934`, `LGB 0.031012`).
  2. **Khử đa cộng tuyến sai số giữa các họ cây:** Trên vùng quyết định (`n=1.880`), 4 mô hình GBDT tương quan Spearman cực chặt với nhau (`0.925–0.963`). Hàm mục tiêu Simplex:
     $$\mathcal{L}(\alpha) = 0.5\cdot w\text{-BCE}(\alpha) + 2.5\cdot w\text{-Brier}(\alpha) + 1.5\times 10^{-3}\sum_{i=1}^{M}\left(\alpha_i - \frac{1}{M}\right)^2$$
     tự động dồn trọng số vào mô hình **vừa hiệu chỉnh tốt nhất vừa trực giao nhất** (`DNN`, Spearman chỉ `0.728–0.776` với GBDT), sau đó đến **`CatBoost` (`20.66%`)** — nhờ kiến trúc **oblivious/symmetric trees** (tất cả nút cùng độ sâu dùng chung điều kiện chia nhánh nên rất ít phương sai ở `depth=3, l2_leaf_reg=6.0`) — và **`LogisticRegression_CompactPhase` (`14.93%`)**. Phần còn lại của nhóm GBDT tương đương bị chia mỏng do trùng lặp thông tin.
- **Dẫn chứng code:** `src/mle/experiments_round2.py::_proper_simplex_loss()` & `outputs/tables/06_ensemble_simplex_weights.csv`.

### Q14. *(Chi tiết thuật toán cây & quantization)* Tại sao Vòng 2 lại tăng độ phân giải histogram (`XGBoost max_bin=1024`, `LightGBM max_bin=1023`, `CatBoost border_count=512`), nhưng đồng thời lại chọn **cây nông hơn** (`depth=3–4`) và **điều chuẩn L2 mạnh hơn** (`reg_lambda=12.0`, `lr=0.025`)?
- **Giải thích lượng tử hoá biên (Split-Boundary Quantization):**
  - Mặc định của GBDT dùng `max_bin = 255/256`. Với biến liên tục trải rộng như `power_W` (`~464–13.560 W`), mỗi bucket rộng tới **`~51 W`**. Tương tự, `overstrain` (`0–18.526 phút·Nm`) có bước ~72 đơn vị/bin. Nếu biên chuyển pha vật lý nằm giữa hai bucket, cây buộc phải cắt lệch → tạo hàng chục FP/FN tại vùng `Near-Boundary`!
  - Nâng `XGBoost` lên `max_bin=1024` và `LightGBM` lên `1023` thu hẹp độ rộng bucket **4 lần** (chỉ còn ~`12.8 W/bin`), cho phép cây bám sát chính xác các vách đá cơ học (`243.95 phút`, `8.60 K`, `2601 W`).
- **Đánh đổi Bias–Variance với độ sâu cây:**
  - Khi các cổng pha/margin (`margin_twf`, `margin_hdf`, `gate_any_union`) đã "dọn sẵn" hình học 4 cơ chế, cây sâu (`depth ≥ 6`) chỉ còn tác dụng học vẹt **`1.96%` nhiễu ngẫu nhiên ngoài biên**. Do đó `RandomizedSearchCV` trên `IW-NegBrier` chọn cây nông (`XGB depth=4`, `CatBoost depth=3`, `HGB depth=3`), `min_child_weight=6`, `reg_lambda=12.0` và `learning_rate=0.025` kết hợp **`monotone_constraints = +1`** để ép xác suất không bao giờ tụt vô lý khi rủi ro cơ học tăng.
- **Dẫn chứng code:** `src/mle/models.py::get_model_specs()` & `outputs/pipeline_summary.json` (`r2_best_params`).

### Q15. *(Kiến trúc Deep Learning)* Tại sao `TabularResNet_DNN` chọn **`focal_gamma = 0.0` (BCE chuẩn)** ở cả Vòng 1 & Vòng 2 thay vì Focal Loss (`1.5`), và kiến trúc **Pre-Norm ResNet + Early Stopping** được bảo vệ chống rò rỉ thế nào?
- **Lý do loại Focal Loss (`gamma = 1.5`):** Focal Loss nhân thêm hệ số $(1 - p_t)^\gamma$ vào BCE để hạ trọng số mẫu dễ. Nhược điểm ít người để ý là **nó bóp méo xác suất hậu nghiệm** (không còn là strictly proper scoring rule!), kéo xác suất rời xa biên thực $P(Y=1 \mid x)$ và làm xấu cả Brier lẫn ECE — đặc biệt nguy hiểm khi ta cần xác suất hiệu chỉnh để tính Lipton–Elkan expected F1! Với tỷ lệ dương `7.36%` không quá cực đoan và đầu vào đã có cổng pha rõ nét, BCE chuẩn (`focal_gamma=0.0`) cho hiệu chỉnh tốt nhất (`IW-Brier = 0.03049`).
- **Chi tiết kiến trúc & ổn định huấn luyện (`models.py`):**
  - Mỗi block là **Pre-Norm Residual**: `x + Dropout(Linear(Dropout(SiLU(Linear(LayerNorm(x))))))` (`n_blocks=3, hidden_dim=192, dropout=0.25` ở R2) — `LayerNorm` trước tuyến tính ổn định gradient tốt hơn `BatchNorm` khi mini-batch nhỏ (`256`) và không bị lệch running mean/var dưới Distribution Shift!
  - Tối ưu bằng `AdamW` (`lr=1.2e-3`, `weight_decay=1e-3`), `CosineAnnealingLR` (`eta_min = 0.05 * lr`), **gradient clipping `max_norm = 2.0`**, và `patience = 9` trên split early-stopping nội bộ **12% Stratified bên trong từng training fold** (tuyệt đối không chạm validation fold!).
- **Dẫn chứng code:** `src/mle/models.py::_ResNetTabularBlock`, `TabularResNetClassifier._compute_loss()` & `.fit()`.

### Q16. *(Tự phản biện sâu về Nested CV)* Ngay cả khi tách `SEED` (tuning) và `SEED+101` (outer OOF), liệu pipeline Vòng 2 còn **bất kỳ kênh thiên lệch lạc quan (optimistic bias) thứ cấp nào** không?
- **Câu trả lời trung thực, có chiều sâu:** Có **hai kênh bậc hai rất nhỏ**, nhưng cả hai đều **không dùng `y_test`** và được kiểm soát chặt:
  1. *Transductive covariate-shift weights:* `w_phys(x)` được ước lượng OOF trên hợp `X_train ∪ X_test_unlabeled` (miễn nhiễm với nhãn `y_test` và `y_train`). Trong triển khai streaming từng mẫu mới đơn lẻ (pure inductive), ta không ước lượng lại mà gọi trực tiếp 5 `fold_models` đã lưu trong `shift_density_estimator.joblib`.
  2. *Split overlap giữa tuning và outer OOF:* Dù dùng 2 seed khác nhau (`SEED` vs `SEED+101`) để tránh tái sử dụng cùng chỉ số fold, chúng vẫn lấy mẫu từ cùng 14.000 dòng `X_train`. Do đó điểm `Nested IW-OOF F1` có thể cao hơn thực tế một chút.
- **Kiểm chứng thực nghiệm:** Khi mở khoá `HoldoutVault` trên 6.000 mẫu Line B hoàn toàn chưa từng thấy, mô hình champion `LogisticRegression_CompactPhase` đạt **`Test F1 = 0.7826`** so với **`Nested IW-OOF F1 = 0.7864`** — khoảng chênh tổng quát hoá chỉ **`0.0038`** (và còn gần sát với chính chênh lệch giữa tỷ lệ lỗi thực tế Train/Test!). Đây là bằng chứng mạnh nhất rằng không có overfitting siêu tham số.
- **Dẫn chứng code:** `src/mle/tuning.py::make_aligned_oof_splits()` & `src/mle/shift.py::compute_density_ratio_weights()`.

### Q17. *(So sánh toán học Linear vs Tree)* Tại sao mô hình tuyến tính Vòng 1 (`LogisticRegression_Spline`) thua xa GBDT (`0.700` vs `0.775` IW-OOF), nhưng sang Vòng 2 (`LogisticRegression_CompactPhase`, `21D` không dùng Spline) lại ngang bằng GBDT **và còn đứng #1 `Test AUC-ROC = 0.8776`**?
- **Vì sao Vòng 1 thua (`231D → nguy cơ 716D`):**
  - Vòng 1 dùng `PortablePiecewiseBasisTransformer(n_knots=6)` + `PolynomialFeatures(degree=2, interaction_only=True)` tạo **`231` đặc trưng**. Nếu mở rộng ngây thơ thêm phase margins, số chiều bùng lên **`716` biến đa cộng tuyến** (`error_analysis.py::_compute_linear_feature_dims`), làm suy yếu co giãn L2. Quan trọng hơn, mô hình cộng tuyến tính (additive spline) **không biểu diễn sắc nét được cổng logic 2D AND** của HDF ($\Delta T \le 8.60 \land \text{RPM} \le 1379.7$), gây nhòe góc và nổ **`178` FP** tại vùng `Near-Boundary`!
- **Vì sao Vòng 2 thắng `AUC-ROC = 0.8776`:**
  - Nén về **`21` đặc trưng gọn (`18` phase margins/gates + `3` OHE product grades)** đã mã hoá sẵn toán tử AND (`margin_hdf = min(...)`) và OR (`gate_any_union = 1 - Π(1-g_i)`). Lúc này, hồi quy Logistic có điều chuẩn L2 (`C=0.5`, `class_weight=None`) giải bài toán **tối ưu lồi toàn cục**, sinh hàm xếp hạng đơn điệu mượt liên tục khắp cả đuôi phân phối — **không bị bậc thang đồng hạng (step-function ties)** như mô hình cây → đạt `AUC-ROC` cao nhất toàn bảng (`0.8776`)!
- **Dẫn chứng code:** `src/mle/features.py::COMPACT_PHASE_NUMERIC_COLS` & `src/mle/error_analysis.py::_compute_linear_feature_dims()`.

### Q18. *(Phát hiện nghịch lý ROC vs PR)* Nhìn kỹ hai bảng kết quả: `R1::RandomForest` có **`Test AUC-ROC = 0.8830`** — CAO HƠN hẳn **`R2::RandomForest` (`0.8715`)**, nhưng **`R2` lại thắng cả `Test AUC-PR` (`0.6846` vs `0.6729`) lẫn `Test F1` (`0.7826` vs `0.7645`)**! Tại sao?
- **Đây không phải bug, mà là hiện tượng toán học kinh điển của dữ liệu mất cân bằng:**
  - `AUC-ROC` tích phân trên **toàn bộ trục FPR `[0, 1]`**, tức bị chi phối bởi khoảng **`5.440` ca âm tính** ngoài vùng nguy hiểm (tỷ lệ hỏng chỉ là nhiễu nền `~1.96%`). Ở Vòng 1, `RandomForest` dùng biến nhiệt độ/tốc độ/mômen liên tục nên gán nhiều giá trị xác suất khác nhau lắt nhắt trong vùng an toàn (tạo chút thứ hạng ngẫu nhiên có lợi rất nhỏ ở FPR lớn `0.2–1.0`).
  - Ở Vòng 2, cổng pha cứng/mềm và ràng buộc đơn điệu **nén chặt toàn bộ vùng an toàn về xấp xỉ mức nền `p ≈ 0.0196`** (đúng với bản chất Bayes của dữ liệu!). Việc các mẫu an toàn gần như đồng hạng làm mất phần "xếp hạng vi mô" ở đuôi FPR thấp/rất xa → `AUC-ROC` giảm nhẹ (`0.8830 → 0.8715`; xu hướng tương tự ở `XGBoost`: `0.8761 → 0.8735`).
  - Ngược lại, **`AUC-PR` và `F1` chỉ phóng to vào vùng Top `~7–8%` rủi ro cao nhất** — nơi thực sự quyết định dừng máy bảo trì! Ở đúng vùng này, Vòng 2 sắc hơn hẳn nên cả **`AUC-PR` (+0.0117)** lẫn **`F1` (+0.0181)** đều tăng mạnh!
- **Thông điệp chốt cho giám khảo:** Trong Predictive Maintenance mất cân bằng mạnh, **AUC-ROC có thể đánh lừa nếu không đi kèm AUC-PR, Brier và F1**!
- **Dẫn chứng số liệu:** `outputs/tables/07_round1_final_test.csv` vs `outputs/tables/07_round2_final_test_leaderboard.csv`.

# Thiết Kế Hệ Thống & Machine Learning Pipeline (System Design)

## 1. Kiến trúc Pipeline Chuỗi Thời Gian (Time-Series Pipeline Architecture)

Mỗi bước tương ứng một cell trong `notebooks/01_store_sales_pipeline.ipynb`:

```text
[Raw Data (7 CSVs)] ── Cell 1: Đọc và giải thích dữ liệu, khai báo cấu hình (DATA_DIR)
       │
       ▼
[1. Time-Series Data Split] ── Cell 2: Tách Train / Validation / Test từ train.csv, cả 3 tập đều có sales
       │
       ├──► [2. EDA (Train set only)] ── Cell 3A-3D: chất lượng, từng biến, thời gian, quan hệ giữa các biến
       │
       ▼
[3. Data Merging & Integration] ── Cell 4: Gộp stores, oil (lùi 16 ngày), holidays; bỏ `Work Day` khỏi cờ `is_holiday`
       │
       ▼
[4. Feature Engineering & Encoding] ── Cell 5: Date Features, Lag (>= 16 ngày), Rolling Windows,
       │                                       OrdinalEncoder (Fit on Train ──► Transform on Val/Test)
       │                                 Cell 5B: Kiểm tra tự động chống rò rỉ
       ▼
[5. Model Training & Comparison] ── Cell 6: Ridge (Baseline) ──► LightGBM (Advanced, tinh chỉnh siêu tham số)
       │                                   Bảng chỉ số và biểu đồ dự đoán so với thực tế trên Validation
       │                                   Cell 6B: Mốc đơn giản, số cây, thử trên 4 đoạn thời gian
       ▼
[6. Window Length Test] ── Cell 7: So sánh cửa sổ nhìn lại 14, 28, 56 ngày trên 4 đoạn thời gian
       │
       ▼
[7. Explainability] ── Cell 8: Gain, số lần chia, hệ số Ridge; Cell 8B: bỏ từng nhóm đặc trưng, hình cây
       │
       ▼
[8. Final Refit] ── Cell 9: Học lại LightGBM (bộ siêu tham số tốt nhất) trên Train + Validation
       │
       ▼
[9. Evaluation] ── Cell 10: So sánh dự đoán với sales thật trên Test
                            (Ridge, LightGBM học trên Train, LightGBM học lại trên Train + Validation)
                            Cell 10B: Sai số theo mức doanh số, danh mục, ngày
```

---

## 2. Chiến lược Chia Dữ liệu (Time-Series Split Strategy)
* Không sử dụng Random Split (`train_test_split` ngẫu nhiên).
* Bài lab lấy cả 3 tập từ `train.csv`, vì file này có `sales` thật. Validation và Test đều dài 16 ngày:
  * **Train Set**: 2013-01-01 đến 2017-07-14.
  * **Validation Set**: 16 ngày (2017-07-15 đến 2017-07-30). Ở Cell 6, tập này dùng để tinh chỉnh siêu tham số và chọn mô hình. Sau khi đã chốt, Cell 9 gộp Validation vào Train để học lại LightGBM trước khi đoán Test.
  * **Test Set**: 16 ngày cuối (2017-07-31 đến 2017-08-15), dùng để đánh giá cuối. Test không tham gia huấn luyện hay chọn mô hình.
* `test.csv` của Kaggle (2017-08-16 đến 2017-08-31) không có `sales`, chỉ được đọc ở Cell 1 để giải thích dữ liệu gốc, không dùng để chấm điểm lab.

---

## 3. Chiến lược Tạo Đặc trưng Chuỗi Thời Gian
* **Đặc trưng lịch**: `year`, `month`, `day`, `dayofweek`, `is_weekend`.
* **Lag features**: doanh số của cùng cửa hàng, cùng danh mục cách đây 16, 21 và 28 ngày.
* **Rolling windows**: trung bình doanh số 7, 14, 28 ngày, tính trên chuỗi đã lùi 16 ngày. Chọn cửa sổ 28 ngày vì tròn 4 tuần, mỗi thứ xuất hiện đúng 4 lần (so sánh với 14 và 56 ngày ở Cell 7).
* **Giao dịch**: số giao dịch của cửa hàng cách đây 16 ngày (`transactions_lag_16`). Không dùng số giao dịch cùng ngày vì lúc dự báo liền 16 ngày thì chưa biết giao dịch của các ngày đang dự báo.
* **Giá dầu**: giá cách đây 16 ngày (`oil_price_lag_16`), vì lúc dự báo chưa biết giá dầu của các ngày đang dự báo.
* **Vì sao độ trễ tối thiểu là 16 ngày**: mỗi cửa sổ Validation và Test đều dự báo liền 16 ngày. `sales` cùng ngày không được dùng làm đặc trưng của chính ngày đang dự báo. Nếu dùng lag 1 hoặc lag 7, mô hình sẽ nhìn thấy doanh số bên trong cửa sổ đang dự báo. Với Validation, lag 16 chỉ trỏ về Train. Với Test, lag 16 chỉ trỏ về Train hoặc Validation. `sales` của Validation sau đó được dùng làm nhãn khi học lại ở Cell 9; `sales` của Test chỉ dùng sau khi dự đoán để so sánh.
* Doanh số và số giao dịch quá khứ được đưa về thang `log1p`, cùng thang với biến mục tiêu.

---

## 4. Các Mô hình Thực nghiệm
Cả 2 mô hình được huấn luyện trên `log1p(sales)` để tối ưu trực tiếp RMSLE, sau đó đổi ngược bằng `expm1` và cắt giá trị âm về 0.
1. **Baseline Model**: Ridge Regression (`alpha=1.0`), kèm `StandardScaler` trong cùng pipeline. Mô hình tuyến tính đơn giản, làm mốc so sánh.
2. **Advanced Model**: LightGBM Regressor, phương pháp Ensemble kiểu Boosting (nhiều cây quyết định xây nối tiếp, cây sau học phần sai số còn lại của các cây trước).
3. **Tinh chỉnh siêu tham số**: Thử 4 tổ hợp `learning_rate` ∈ {0.05, 0.1} x `num_leaves` ∈ {31, 63}, giữ cố định `n_estimators=300`, `max_depth=10`; chọn tổ hợp có RMSLE thấp nhất trên Validation.
4. **So sánh**: Chọn mô hình trên Validation ở Cell 6, bằng bảng chỉ số và biểu đồ dự đoán so với thực tế. Cell 10 chấm Test, đặt dự đoán cạnh `sales` thật bằng bảng chỉ số và biểu đồ.
5. **Tham số và siêu tham số**: Siêu tham số do người dùng đặt trước khi huấn luyện (`alpha`, `learning_rate`, `num_leaves`, `n_estimators`, `max_depth`); tham số mô hình do mô hình tự học khi `fit` (hệ số `coef_`, `intercept_` của Ridge; ngưỡng chia nhánh và giá trị lá của từng cây LightGBM).
6. **Học lại trên Train + Validation**: Cell 9 dùng `clone(model_lgbm)` để học lại LightGBM với cùng bộ siêu tham số trên Train + Validation (2013-02-13 đến 2017-07-30). Test vẫn không tham gia huấn luyện. Cell 10 chấm cả mô hình chỉ học trên Train và mô hình học lại trên Test; kết quả: RMSLE 0.4233 và 0.4157. Mức cải thiện nhỏ và chỉ đo trên một cửa sổ Test, nên chưa kết luận học lại luôn có lợi.

---

## 5. Lưu Kết quả và Chạy lại
* Bảng và biểu đồ được lưu trong chính file notebook, dùng để trình bày.
* Cell 9 lưu 3 mô hình có trong bảng so sánh vào `models/`: `ridge_baseline.pkl`, `lgbm_store_sales.pkl`, `lgbm_store_sales_full.pkl`, mỗi file kèm bộ mã hóa và danh sách đặc trưng.
* Mỗi lần Run All là huấn luyện lại toàn bộ, nên kết quả luôn khớp với code và đặc trưng hiện tại.
* `random_state = 42` cố định để chạy lại ra cùng kết quả.

---

## 6. Rủi ro Kỹ thuật & Cách Giảm thiểu
| Rủi ro | Ảnh hưởng | Cách giảm thiểu trong dự án |
|---|---|---|
| Rò rỉ dữ liệu qua thời gian | Kết quả Validation hoặc Test tốt giả | Tách Train/Validation/Test theo thời gian trước EDA; bộ mã hóa và chuẩn hóa chỉ `fit` trên Train; mọi đặc trưng doanh số quá khứ lùi tối thiểu 16 ngày; `sales` Validation chỉ dùng để chọn mô hình, rồi mới làm nhãn khi học lại ở Cell 9; `sales` của Test chỉ dùng sau khi dự đoán |
| Dữ liệu ngoại sinh không phủ cửa sổ dự báo | Thiếu giá trị đặc trưng khi dự báo | Giá dầu (sau khi điền khuyết trên lịch ngày liên tục) và `transactions.csv` đều chỉ dùng dạng lùi 16 ngày |
| Thiếu ngày trong chuỗi (không có dữ liệu ngày 25/12) | `shift` theo dòng có thể lệch ngày | Thiếu ngày chỉ làm độ trễ thực tế dài hơn 16 ngày, không bao giờ ngắn hơn, nên không gây rò rỉ |
| Phân phối doanh số lệch mạnh, nhiều giá trị 0 | Mô hình tuyến tính ngoại suy sai, sai số lớn ở danh mục bán chạy | Huấn luyện trên `log1p(sales)`; đặc trưng doanh số quá khứ cũng đưa về thang `log1p`; giữ `sales = 0` là giá trị hợp lệ |
| Khác phiên bản thư viện giữa các máy | Kết quả có thể lệch nhẹ | Ghi rõ thư viện trong `requirements.txt` |
| Bộ nhớ khi xử lý khoảng 3 triệu dòng | Chạy chậm hoặc tràn RAM trên máy yếu | Dùng mô hình nhẹ (Ridge, LightGBM); lưới tinh chỉnh nhỏ 4 tổ hợp |

---

## 7. Cấu trúc Thư mục Dự án Local
```text
.
├── data/                      # Lưu trữ 7 file CSV (Được thêm vào .gitignore)
├── docs/                      # Tài liệu báo cáo Markdown
│   ├── define_problem.md      # Định nghĩa bài toán & Tiêu chí đánh giá
│   ├── design.md              # Kiến trúc ML Pipeline & Chiến lược Time-series split
│   └── AI_USAGE.md            # Khai báo mức độ sử dụng AI
├── notebooks/                 # Jupyter Notebooks thực nghiệm
│   └── 01_store_sales_pipeline.ipynb
├── models/                    # 3 mô hình trong bảng so sánh (Được thêm vào .gitignore)
├── .gitignore
├── README.md
└── requirements.txt
```

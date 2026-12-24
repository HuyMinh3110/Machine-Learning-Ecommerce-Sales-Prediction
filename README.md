# E-Commerce & Retail Store Sales Prediction (ML Lab 02)

> **Môn học**: Machine Learning  
> **Bài toán**: Time-Series Regression (Dự đoán Doanh thu Bán hàng Chuỗi thời gian)  
> **Tập dữ liệu**: Kaggle Store Sales - Time Series Forecasting  

---

## 1. Tổng Quan Dự Án
Dự án xây dựng pipeline Machine Learning để dự đoán số lượng/doanh số bán ra của các mặt hàng bán lẻ tại chuỗi siêu thị. Kết quả dùng để hỗ trợ nhập hàng, quản lý tồn kho và lập kế hoạch khuyến mãi.

---

## 2. Cấu Trúc Thư Mục Project
```text
Machine-Learning-Ecommerce-Sales-Prediction/
├── data/                      # Lưu trữ 7 file CSV dữ liệu thô (Đã bị .gitignore bỏ qua)
├── docs/                      # Tài liệu thiết kế & Khai báo AI
│   ├── define_problem.md      # Định nghĩa bài toán & Tiêu chí đánh giá
│   ├── design.md              # Kiến trúc ML Pipeline & Chiến lược Time-series split
│   └── AI_USAGE.md            # Khai báo mức độ sử dụng AI (Gemini Notebook, Cursor, Claude Code)
├── models/                    # 3 mô hình trong bảng so sánh (.pkl), sinh ra khi chạy notebook (Đã bị .gitignore bỏ qua)
├── notebooks/                 # Jupyter Notebooks thực nghiệm
│   └── 01_store_sales_pipeline.ipynb
├── .gitignore                 # File bỏ qua dữ liệu nặng & file rác
├── README.md                  # Hướng dẫn & Báo cáo tổng quan dự án
└── requirements.txt           # Danh sách thư viện cần thiết
```

---

## 3. Hướng Dẫn Cài Đặt & Chạy Dự Án

### Bước 1: Clone Repository
```bash
git clone https://github.com/HuyMinh3110/Machine-Learning-Ecommerce-Sales-Prediction.git
cd Machine-Learning-Ecommerce-Sales-Prediction
```

### Bước 2: Tạo môi trường ảo & Cài đặt thư viện
Trên Windows (PowerShell):
```powershell
py -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

Trên Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Sau đó cài đặt thư viện:
```bash
pip install -r requirements.txt
```

### Bước 3: Chuẩn bị dữ liệu
1. Tải bộ dữ liệu **Store Sales - Time Series Forecasting** từ Kaggle: https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
2. Giải nén toàn bộ 7 file CSV vào thư mục `data/` ở thư mục gốc của project:
```text
data/
├── train.csv
├── test.csv
├── stores.csv
├── oil.csv
├── holidays_events.csv
├── transactions.csv
└── sample_submission.csv
```

### Bước 4: Mở notebook và chọn kernel
1. (Khuyến nghị) Đăng ký môi trường ảo thành kernel Jupyter, chỉ cần làm một lần:
```bash
python -m ipykernel install --user --name ml-lab02 --display-name "Python (ML Lab 02)"
```
2. Khởi động Jupyter từ thư mục gốc của project:
```bash
jupyter notebook
```
3. Mở `notebooks/01_store_sales_pipeline.ipynb`, chọn kernel **Python (ML Lab 02)** (hoặc kernel `.venv` nếu dùng VS Code/Cursor).
4. Chọn **Run All** để chạy toàn bộ pipeline. Notebook dùng đường dẫn tương đối `../data`, nên phải mở notebook từ thư mục `notebooks/`.

### Bước 5: Demo
Kết quả (bảng, biểu đồ) được lưu ngay trong file notebook, nên khi trình bày chỉ cần mở ra chiếu. Mỗi lần **Run All** là huấn luyện lại từ đầu, rồi Cell 9 lưu 3 mô hình có trong bảng so sánh vào `models/` (`ridge_baseline.pkl`, `lgbm_store_sales.pkl`, `lgbm_store_sales_full.pkl`), mỗi file kèm bộ mã hóa. `random_state = 42` cố định nên kết quả chạy lại không đổi.

Lưu ý: mô hình dự đoán trên thang `log1p(sales)`, nên kết quả phải đổi ngược bằng `expm1` (hàm `predict_sales` trong Cell 6 đã làm việc này).

---

## 4. Quy Trình Kỹ Thuật (ML Pipeline)
* **Time-Series Split**: Tách từ `train.csv` **trước khi EDA & Preprocessing**. Train đến 2017-07-14, Validation 16 ngày (2017-07-15 đến 2017-07-30), Test 16 ngày cuối (2017-07-31 đến 2017-08-15). Cả 3 tập đều có `sales` thật. Validation dùng để chọn siêu tham số; sau khi chốt, Validation được gộp vào Train để học lại LightGBM trước khi đoán Test. Không dùng `test.csv` Kaggle để chấm điểm vì file đó không có đáp án.
* **Fit/Transform strict rule**: `OrdinalEncoder` và `StandardScaler` (trong pipeline của Ridge) chỉ `fit` trên tập Train và `transform` sang Validation/Test.
* **Gộp dữ liệu**: Thông tin cửa hàng (`stores.csv`), giá dầu (`oil.csv`, điền khuyết rồi lùi 16 ngày) và cờ ngày lễ (`holidays_events.csv`). Ngày `Work Day` là ngày làm bù nên không gắn `is_holiday = 1`.
* **EDA (Cell 3A đến 3D, chỉ trên Train)**: chất lượng dữ liệu, nguồn gốc giá trị 0, ngoại lệ, xu hướng, mùa vụ, tự tương quan, quan hệ với khuyến mãi, loại cửa hàng và ngày lễ. Cuối phần có bảng tổng hợp nhận xét.
* **Kiểm tra tự động (Cell 5B)**: notebook dừng lại nếu ba tập chồng ngày, đặc trưng của Test thay đổi khi xóa `sales` của Test, giá dầu và số giao dịch không lùi đủ 16 ngày, hoặc bộ mã hóa học ngoài Train.
* **Feature Engineering**:
  * Đặc trưng lịch: `year`, `month`, `day`, `dayofweek`, `is_weekend`.
  * Đặc trưng độ trễ (Lag): doanh số cùng cửa hàng, cùng danh mục cách đây 16, 21, 28 ngày.
  * Trung bình trượt (Rolling): trung bình 7, 14, 28 ngày tính trên chuỗi doanh số đã lùi 16 ngày. Chọn cửa sổ 28 ngày vì tròn 4 tuần, mỗi thứ xuất hiện đúng 4 lần (so sánh với 14 và 56 ngày ở Cell 7).
  * Số giao dịch của cửa hàng cách đây 16 ngày (`transactions_lag_16`).
  * Mọi đặc trưng doanh số quá khứ lùi **tối thiểu 16 ngày** vì mỗi cửa sổ Validation/Test cần dự báo liền 16 ngày. `sales` thật của Test chỉ dùng sau khi dự đoán để so sánh, không dùng làm đặc trưng của chính ngày đang dự báo.
* **Biến mục tiêu**: Huấn luyện trên `log1p(sales)` để tối ưu trực tiếp RMSLE, đổi ngược bằng `expm1` khi dự đoán.
* **Mô hình thực nghiệm**:
  * Mô hình cơ sở (Baseline): Ridge Regression, siêu tham số `alpha = 1.0`, kèm `StandardScaler`.
  * Mô hình nâng cao (Advanced): LightGBM Regressor, một phương pháp Ensemble kiểu Boosting.
* **Tinh chỉnh siêu tham số**: Thử 4 tổ hợp `learning_rate` x `num_leaves` của LightGBM (giữ cố định `n_estimators = 300`, `max_depth = 10`), chọn tổ hợp có RMSLE thấp nhất trên tập Validation. Cell 6B phân tích thêm số cây và thử lại trên 4 đoạn 16 ngày liên tiếp.
* **Phân tích mô hình (Cell 8, 8B, 10B)**: gain và số lần chia, hệ số Ridge, bỏ từng nhóm đặc trưng, hình một cây, sai số theo mức doanh số, danh mục và ngày.
* **Học lại trên Train + Validation**: Sau khi chốt siêu tham số, LightGBM được huấn luyện lại trên Train + Validation (đến 2017-07-30) để học cả 16 ngày liền kề tập Test. Tập Test chấm cả mô hình chỉ học trên Train và mô hình học lại, không dùng Test để chọn giữa hai mô hình.
* **Tham số và siêu tham số**: Siêu tham số do người dùng đặt trước khi huấn luyện (`alpha`, `learning_rate`, `num_leaves`...); tham số mô hình do mô hình tự học khi `fit` (hệ số `coef_` của Ridge, ngưỡng chia nhánh và giá trị lá của các cây LightGBM).

---

## 5. Tiêu Chí Đánh Giá (Evaluation Metrics)
* **RMSLE (Root Mean Squared Logarithmic Error)** - Metric chính. Phù hợp với bài toán doanh số vì đo sai số theo tỷ lệ (doanh số các danh mục chênh nhau rất lớn) và phạt dự đoán thấp hơn thực tế nặng hơn, đồng thời là thước đo chuẩn của cuộc thi Kaggle Store Sales.
* **RMSE**, **MAE** và **$R^2$** - Metric bổ trợ, tính trên thang doanh số gốc.

## 6. Kết Quả Đánh Giá

So sánh trên Validation, dùng để chọn mô hình:

| Mô hình | RMSLE | RMSE | MAE | $R^2$ |
|---|---|---|---|---|
| Trung bình 28 ngày (mốc đơn giản) | 0.4736 | - | - | - |
| Cơ sở (Ridge) | 0.4473 | 493.17 | 104.09 | 0.8619 |
| Nâng cao (LightGBM) | **0.4058** | 247.49 | 66.24 | 0.9652 |

Tinh chỉnh LightGBM (`n_estimators = 300`, `max_depth = 10`), trên Validation và trung bình 4 đoạn thời gian liên tiếp:

| `learning_rate` | `num_leaves` | RMSLE Validation | RMSLE trung bình 4 đoạn |
|---|---|---|---|
| 0.05 | 31 | 0.4107 | 0.4106 |
| **0.05** | **63** | **0.4058** | 0.4050 |
| 0.10 | 31 | 0.4083 | 0.4070 |
| 0.10 | 63 | 0.4060 | **0.4028** |

Hai cấu hình 63 lá gần như ngang nhau. LightGBM tốt hơn Ridge ở cả 4 đoạn.

So sánh trên Test:

| Mô hình | RMSLE | RMSE | MAE | $R^2$ |
|---|---|---|---|---|
| Trung bình 28 ngày (mốc đơn giản) | 0.5502 | - | - | - |
| Cơ sở (Ridge) | 0.5397 | 383.93 | 87.30 | 0.9054 |
| Nâng cao (LightGBM), học trên Train | 0.4233 | 259.53 | 75.08 | 0.9568 |
| Nâng cao (LightGBM), học lại trên Train + Validation | 0.4157 | 253.90 | 72.91 | 0.9586 |

Nhận xét:
* **Doanh số gần đây quan trọng nhất**: `sales_roll_mean_7` và `sales_lag_21` chiếm khoảng 87% gain; bỏ toàn bộ lag/rolling thì RMSLE tăng 27%.
* **Khuyến mãi có ích**: bỏ đi thì RMSLE tăng 3.1%. Trong cùng cửa hàng, danh mục và năm, ngày có khuyến mãi bán cao hơn khoảng 1.20 lần (trung vị).
* **Khó đoán nhất là đồ dùng học tập** vì chỉ bán mạnh vào mùa tựu trường.

---

## 7. Hạn Chế
* **Test chỉ có một đoạn 16 ngày**: học lại trên Train + Validation giảm RMSLE 1.8%, nhưng mức này nhỏ và chỉ đo trên một đoạn, nên chưa kết luận bước này luôn có lợi.
* **Lưới tinh chỉnh nhỏ**: chỉ thử 4 tổ hợp, chưa dùng early stopping.
* **Độ trễ tối thiểu 16 ngày**: không rò rỉ nhưng bỏ qua doanh số 15 ngày gần nhất, nên không bắt kịp các đợt tăng đột ngột.
* **Ngày lễ đơn giản hóa**: một cờ `is_holiday` cho mọi loại lễ, chưa khớp theo thành phố của cửa hàng.
* **Dữ liệu**: không có thông tin khách hàng, giá bán, đánh giá sản phẩm hay chi phí quảng cáo, nên không tạo được các đặc trưng như customer lifetime value. Đây là dữ liệu chuỗi cửa hàng bán lẻ, không phải sàn thương mại điện tử.

## 8. Hướng Cải Tiến
* Tách ngày lễ theo cấp quốc gia, vùng, địa phương và khớp với thành phố của cửa hàng.
* Thêm doanh số cùng kỳ năm trước để bắt các danh mục theo mùa như đồ dùng học tập.
* Đánh giá việc học lại trên nhiều đoạn thời gian thay vì một đoạn Test.
* Thêm trung bình trượt 56 ngày (nhỉnh hơn khoảng 0.5% ở Cell 7).

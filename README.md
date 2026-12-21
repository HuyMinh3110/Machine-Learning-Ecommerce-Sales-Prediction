# E-Commerce & Retail Store Sales Prediction (ML Lab 02)

> **Môn học**: Machine Learning  
> **Bài toán**: Time-Series Regression (Dự đoán Doanh thu Bán hàng Chuỗi thời gian)  
> **Tập dữ liệu**: Kaggle Store Sales - Time Series Forecasting  

---

## 1. Tổng Quan Dự Án
Dự án nhằm xây dựng pipeline Machine Learning hoàn chỉnh theo đúng quy trình chuẩn để dự đoán số lượng/doanh số bán ra của các mặt hàng bán lẻ tại chuỗi siêu thị. Kết quả dự báo giúp tối ưu hóa quản lý tồn kho và lập kế hoạch Marketing.

---

## 2. Cấu Trúc Thư Mục Project
```text
Machine-Learning-Ecommerce-Sales-Prediction/
├── data/                      # Lưu trữ 7 file CSV dữ liệu thô (Đã bị .gitignore bỏ qua)
├── docs/                      # Tài liệu thiết kế & Khai báo AI
│   ├── define_problem.md      # Định nghĩa bài toán & Tiêu chí đánh giá
│   ├── design.md              # Kiến trúc ML Pipeline & Chiến lược Time-series split
│   └── AI_USAGE.md            # Khai báo mức độ sử dụng AI (Gemini Notebook, Cursor, Claude Code)
├── notebooks/                 # Jupyter Notebooks thực nghiệm
│   └── 01_store_sales_pipeline.ipynb
├── models/                    # Ridge, LightGBM, LightGBM học lại trên Train + Validation, bộ mã hóa và kết quả tinh chỉnh (.pkl), sinh ra khi chạy notebook (Đã bị .gitignore bỏ qua)
├── submissions/               # Không còn dùng trong bài lab; giữ trong .gitignore nếu còn file cũ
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

### Bước 5: Tái sử dụng mô hình đã lưu để demo
Lần chạy đầu tiên, notebook huấn luyện và sinh ra:
* `models/ridge_baseline.pkl`: mô hình cơ sở Ridge.
* `models/lgbm_store_sales.pkl`: mô hình nâng cao LightGBM (bộ siêu tham số tốt nhất sau tinh chỉnh).
* `models/ordinal_encoder.pkl`: bộ mã hóa biến phân loại, danh sách đặc trưng và mốc chia Train / Validation / Test.
* `models/lgbm_tuning_results.pkl`: bảng kết quả tinh chỉnh siêu tham số LightGBM.
* `models/lgbm_store_sales_full.pkl`: LightGBM cùng bộ siêu tham số tốt nhất, học lại trên Train + Validation (Cell 9).

Việc huấn luyện hay nạp lại được điều khiển bằng cờ `FORCE_RETRAIN` ở Cell 1:

| Đã có đủ file trong `models/`? | `FORCE_RETRAIN` | Hành vi ở Cell 6, Cell 7 và Cell 9 |
|---|---|---|
| Chưa | bất kỳ | Huấn luyện Ridge, LightGBM và LightGBM trên Train + Validation, rồi lưu ra file |
| Có | `False` (mặc định) | Cell 6 nạp 2 mô hình từ file. Cell 9 nạp mô hình Train + Validation nếu file còn khớp; nếu thiếu hoặc lệch thì học lại mô hình này |
| Có | `True` | Huấn luyện lại toàn bộ và ghi đè file cũ |

Khi nạp, notebook tự kiểm tra danh sách đặc trưng, cách mã hóa và mốc chia tập đã lưu có khớp với dữ liệu hiện tại không; nếu không khớp sẽ tự huấn luyện lại. Mô hình Train + Validation ở Cell 9 được huấn luyện lại mỗi khi Cell 6 huấn luyện lại, hoặc khi file `lgbm_store_sales_full.pkl` chưa có / không còn khớp. Khi demo chỉ cần để `FORCE_RETRAIN = False` và chọn **Run All**.

Lưu ý: mô hình dự đoán trên thang `log1p(sales)`, nên kết quả phải đổi ngược bằng `expm1` (hàm `predict_sales` trong Cell 6 đã làm việc này). Máy mới clone repo về chưa có thư mục `models/`, nên lần chạy đầu sẽ tự huấn luyện.

---

## 4. Quy Trình Kỹ Thuật (ML Pipeline)
* **Time-Series Split**: Tách từ `train.csv` **trước khi EDA & Preprocessing**. Train đến 2017-07-14, Validation 16 ngày (2017-07-15 đến 2017-07-30), Test 16 ngày cuối (2017-07-31 đến 2017-08-15). Cả 3 tập đều có `sales` thật. Validation dùng để chọn siêu tham số; sau khi chốt, Validation được gộp vào Train để học lại LightGBM trước khi đoán Test. Không dùng `test.csv` Kaggle để chấm điểm vì file đó không có đáp án.
* **Fit/Transform strict rule**: `OrdinalEncoder` và `StandardScaler` (trong pipeline của Ridge) chỉ `fit` trên tập Train và `transform` sang Validation/Test.
* **Gộp dữ liệu**: Thông tin cửa hàng (`stores.csv`), giá dầu (`oil.csv`, tự động tìm tên cột, điền khuyết bằng `.ffill().bfill()` trên lịch ngày liên tục) và cờ ngày lễ (`holidays_events.csv`). Ngày `Work Day` là ngày làm bù nên không gắn `is_holiday = 1`.
* **Feature Engineering**:
  * Đặc trưng lịch: `year`, `month`, `day`, `dayofweek`, `is_weekend`.
  * Đặc trưng độ trễ (Lag): doanh số cùng cửa hàng, cùng danh mục cách đây 16, 21, 28 ngày.
  * Trung bình trượt (Rolling): trung bình 7, 14, 28 ngày tính trên chuỗi doanh số đã lùi 16 ngày.
  * Số giao dịch của cửa hàng cách đây 16 ngày (`transactions_lag_16`).
  * Mọi đặc trưng doanh số quá khứ lùi **tối thiểu 16 ngày** vì mỗi cửa sổ Validation/Test cần dự báo liền 16 ngày. `sales` thật của Test chỉ dùng sau khi dự đoán để so sánh, không dùng làm đặc trưng của chính ngày đang dự báo.
* **Biến mục tiêu**: Huấn luyện trên `log1p(sales)` để tối ưu trực tiếp RMSLE, đổi ngược bằng `expm1` khi dự đoán.
* **Mô hình thực nghiệm**:
  * Mô hình cơ sở (Baseline): Ridge Regression, siêu tham số `alpha = 1.0`, kèm `StandardScaler`.
  * Mô hình nâng cao (Advanced): LightGBM Regressor, một phương pháp Ensemble kiểu Boosting.
* **Tinh chỉnh siêu tham số**: Thử 4 tổ hợp `learning_rate` x `num_leaves` của LightGBM (giữ cố định `n_estimators = 300`, `max_depth = 10`), chọn tổ hợp có RMSLE thấp nhất trên tập Validation.
* **Học lại trên Train + Validation**: Sau khi chốt siêu tham số, LightGBM được huấn luyện lại trên Train + Validation (đến 2017-07-30) để học cả 16 ngày liền kề tập Test. Tập Test chấm cả mô hình chỉ học trên Train và mô hình học lại, không dùng Test để chọn giữa hai mô hình.
* **Tham số và siêu tham số**: Siêu tham số do người dùng đặt trước khi huấn luyện (`alpha`, `learning_rate`, `num_leaves`...); tham số mô hình do mô hình tự học khi `fit` (hệ số `coef_` của Ridge, ngưỡng chia nhánh và giá trị lá của các cây LightGBM).

---

## 5. Tiêu Chí Đánh Giá (Evaluation Metrics)
* **RMSLE (Root Mean Squared Logarithmic Error)** - Metric chính. Phù hợp với bài toán doanh số vì đo sai số theo tỷ lệ (doanh số các danh mục chênh nhau rất lớn) và phạt dự đoán thấp hơn thực tế nặng hơn, đồng thời là thước đo chuẩn của cuộc thi Kaggle Store Sales.
* **RMSE**, **MAE** và **$R^2$** - Metric bổ trợ, tính trên thang doanh số gốc.

## 6. Kết Quả Đánh Giá

Tinh chỉnh siêu tham số LightGBM trên Validation (`n_estimators = 300`, `max_depth = 10`):

| `learning_rate` | `num_leaves` | RMSLE Validation |
|---|---|---|
| 0.05 | 31 | 0.4101 |
| 0.05 | 63 | 0.4058 |
| 0.10 | 31 | 0.4062 |
| **0.10** | **63** | **0.4026** |

So sánh trên Validation, dùng để chọn mô hình:

| Mô hình | RMSLE | RMSE | MAE | $R^2$ |
|---|---|---|---|---|
| Cơ sở (Ridge) | 0.4472 | 493.06 | 104.04 | 0.8619 |
| Nâng cao (LightGBM) | 0.4026 | 238.34 | 64.33 | 0.9677 |

So sánh cuối trên Test, đối chiếu dự đoán với `sales` thật:

| Mô hình | RMSLE | RMSE | MAE | $R^2$ |
|---|---|---|---|---|
| Cơ sở (Ridge) | 0.5396 | 383.95 | 87.22 | 0.9054 |
| Nâng cao (LightGBM), học trên Train | 0.4175 | 258.19 | 73.02 | 0.9572 |
| Nâng cao (LightGBM), học lại trên Train + Validation | 0.4365 | 268.54 | 76.59 | 0.9537 |

LightGBM tốt hơn Ridge trên cả Validation và Test. Học lại trên Train + Validation **không cải thiện** kết quả Test (RMSLE 0.4175 lên 0.4365, tăng khoảng 4.6%). 16 ngày Validation chỉ chiếm khoảng 1% dữ liệu huấn luyện, nên tác động của việc học thêm vốn nhỏ; mức chênh này vẫn chỉ đo trên một cửa sổ Test. Notebook giữ cả hai mô hình để báo cáo, không đổi lựa chọn mô hình dựa trên kết quả Test. Cell 6 vẽ biểu đồ dự đoán so với thực tế trên Validation. Cell 10 vẽ biểu đồ tương ứng trên Test.

---

## 7. Hạn Chế
* **Tập Test chỉ dùng để chấm điểm cuối**: Siêu tham số vẫn được chọn theo RMSLE trên Validation. Kết quả Test độc lập hơn Validation, nhưng chưa dùng time-series cross-validation.
* **Lưới tinh chỉnh nhỏ**: Chỉ thử 4 tổ hợp siêu tham số để giữ thời gian chạy ngắn, chưa dùng early stopping hay tìm kiếm rộng hơn.
* **Học lại trên Train + Validation chưa có lợi**: Chỉ đo trên một cửa sổ Test 16 ngày, RMSLE tăng từ 0.4175 lên 0.4365. Cần kiểm định chéo theo thời gian (nhiều cửa sổ) để kết luận chắc chắn.
* **Độ trễ tối thiểu 16 ngày**: Đảm bảo không rò rỉ dữ liệu nhưng bỏ qua thông tin của 15 ngày gần nhất, vốn thường có giá trị dự báo cao.
* **Ngày lễ đơn giản hóa**: Chỉ dùng một cờ `is_holiday` theo ngày, chưa phân biệt ngày lễ quốc gia, vùng hay địa phương và chưa khớp theo thành phố của cửa hàng.

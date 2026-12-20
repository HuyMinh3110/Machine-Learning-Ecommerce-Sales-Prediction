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
│   └── AI_USAGE.md            # Khai báo mức độ sử dụng AI (Gemini Notebook, Cursor)
├── notebooks/                 # Jupyter Notebooks thực nghiệm
│   └── 01_store_sales_pipeline.ipynb
├── models/                    # 2 mô hình, bộ mã hóa và kết quả tinh chỉnh (.pkl), sinh ra khi chạy notebook (Đã bị .gitignore bỏ qua)
├── submissions/               # File dự đoán tập Test theo định dạng Kaggle, sinh ra khi chạy notebook (Đã bị .gitignore bỏ qua)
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
* `models/ordinal_encoder.pkl`: bộ mã hóa biến phân loại và danh sách đặc trưng dùng khi huấn luyện.
* `models/lgbm_tuning_results.pkl`: bảng kết quả tinh chỉnh siêu tham số LightGBM.
* `submissions/submission.csv`: dự đoán 16 ngày của tập Test theo định dạng `sample_submission.csv`.

Việc huấn luyện hay nạp lại được điều khiển bằng cờ `FORCE_RETRAIN` ở Cell 1:

| Đã có đủ file trong `models/`? | `FORCE_RETRAIN` | Hành vi ở Cell 6 và Cell 7 |
|---|---|---|
| Chưa | bất kỳ | Huấn luyện 2 mô hình và lưu ra file |
| Có | `False` (mặc định) | Nạp 2 mô hình từ file, không huấn luyện, không ghi đè |
| Có | `True` | Huấn luyện lại và ghi đè file cũ |

Khi nạp, notebook tự kiểm tra danh sách đặc trưng và cách mã hóa đã lưu có khớp với dữ liệu hiện tại không; nếu không khớp sẽ tự huấn luyện lại. Khi demo chỉ cần để `FORCE_RETRAIN = False` và chọn **Run All** (khoảng 12 giây, so với khoảng 50 giây khi huấn luyện).

Lưu ý: mô hình dự đoán trên thang `log1p(sales)`, nên kết quả phải đổi ngược bằng `expm1` (hàm `predict_sales` trong Cell 6 đã làm việc này). Máy mới clone repo về chưa có thư mục `models/`, nên lần chạy đầu sẽ tự huấn luyện.

---

## 4. Quy Trình Kỹ Thuật (ML Pipeline)
* **Time-Series Split**: Chốt mốc $T$ = 2017-07-31, lấy 16 ngày cuối (2017-07-31 đến 2017-08-15) làm Validation **trước khi EDA & Preprocessing** để chống **Data Leakage**.
* **Fit/Transform strict rule**: `OrdinalEncoder` và `StandardScaler` (trong pipeline của Ridge) chỉ `fit` trên tập Train và `transform` sang Validation/Test.
* **Gộp dữ liệu**: Thông tin cửa hàng (`stores.csv`), giá dầu (`oil.csv`, tự động tìm tên cột, điền khuyết bằng `.ffill().bfill()` trên lịch ngày liên tục) và cờ ngày lễ (`holidays_events.csv`).
* **Feature Engineering**:
  * Đặc trưng lịch: `year`, `month`, `day`, `dayofweek`, `is_weekend`.
  * Đặc trưng độ trễ (Lag): doanh số cùng cửa hàng, cùng danh mục cách đây 16, 21, 28 ngày.
  * Trung bình trượt (Rolling): trung bình 7, 14, 28 ngày tính trên chuỗi doanh số đã lùi 16 ngày.
  * Số giao dịch của cửa hàng cách đây 16 ngày (`transactions_lag_16`).
  * Mọi đặc trưng doanh số quá khứ lùi **tối thiểu 16 ngày** vì tập Test cần dự báo liền 16 ngày mà không có doanh số thực tế.
* **Biến mục tiêu**: Huấn luyện trên `log1p(sales)` để tối ưu trực tiếp RMSLE, đổi ngược bằng `expm1` khi dự đoán.
* **Mô hình thực nghiệm**:
  * Mô hình cơ sở (Baseline): Ridge Regression, siêu tham số `alpha = 1.0`, kèm `StandardScaler`.
  * Mô hình nâng cao (Advanced): LightGBM Regressor, một phương pháp Ensemble kiểu Boosting.
* **Tinh chỉnh siêu tham số**: Thử 4 tổ hợp `learning_rate` x `num_leaves` của LightGBM (giữ cố định `n_estimators = 300`, `max_depth = 10`), chọn tổ hợp có RMSLE thấp nhất trên tập Validation.
* **Tham số và siêu tham số**: Siêu tham số do người dùng đặt trước khi huấn luyện (`alpha`, `learning_rate`, `num_leaves`...); tham số mô hình do mô hình tự học khi `fit` (hệ số `coef_` của Ridge, ngưỡng chia nhánh và giá trị lá của các cây LightGBM).

---

## 5. Tiêu Chí Đánh Giá (Evaluation Metrics)
* **RMSLE (Root Mean Squared Logarithmic Error)** - Metric chính. Phù hợp với bài toán doanh số vì đo sai số theo tỷ lệ (doanh số các danh mục chênh nhau rất lớn) và phạt dự đoán thấp hơn thực tế nặng hơn, đồng thời là thước đo chuẩn của cuộc thi Kaggle Store Sales.
* **RMSE**, **MAE** và **$R^2$** - Metric bổ trợ, tính trên thang doanh số gốc.

## 6. Kết Quả Trên Tập Validation

Tinh chỉnh siêu tham số LightGBM (`n_estimators = 300`, `max_depth = 10`):

| `learning_rate` | `num_leaves` | RMSLE Validation |
|---|---|---|
| 0.05 | 31 | 0.4304 |
| 0.05 | 63 | 0.4254 |
| **0.10** | **31** | **0.4244** |
| 0.10 | 63 | 0.4348 |

So sánh mô hình cơ sở với mô hình nâng cao:

| Mô hình | RMSLE | RMSE | MAE | $R^2$ |
|---|---|---|---|---|
| Cơ sở (Ridge) | 0.5396 | 380.40 | 86.93 | 0.9071 |
| Nâng cao (LightGBM) | 0.4244 | 256.23 | 75.19 | 0.9579 |

LightGBM tốt hơn Ridge trên cả 4 chỉ số, RMSLE giảm khoảng 21%.

---

## 7. Hạn Chế
* **Tinh chỉnh và đánh giá trên cùng tập Validation**: Bộ siêu tham số được chọn theo RMSLE trên Validation, nên kết quả LightGBM trên Validation có phần lạc quan. Chưa có tập kiểm tra độc lập thứ ba hoặc kiểm định chéo theo thời gian (time-series cross-validation).
* **Lưới tinh chỉnh nhỏ**: Chỉ thử 4 tổ hợp siêu tham số để giữ thời gian chạy ngắn, chưa dùng early stopping hay tìm kiếm rộng hơn.
* **Mô hình dự đoán tập Test chỉ học trên tập Train**: Chưa huấn luyện lại trên Train cộng Validation trước khi dự đoán Test, nên chưa tận dụng 16 ngày dữ liệu mới nhất.
* **Độ trễ tối thiểu 16 ngày**: Đảm bảo không rò rỉ dữ liệu nhưng bỏ qua thông tin của 15 ngày gần nhất, vốn thường có giá trị dự báo cao.
* **Ngày lễ đơn giản hóa**: Chỉ dùng một cờ `is_holiday` theo ngày, chưa phân biệt ngày lễ quốc gia, vùng hay địa phương và chưa khớp theo thành phố của cửa hàng.
* **Chưa nộp lên Kaggle**: File `submission.csv` đã đúng định dạng nhưng chưa có điểm số chính thức trên bảng xếp hạng.

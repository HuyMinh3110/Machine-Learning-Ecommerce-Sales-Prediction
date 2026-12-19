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
ml-lab02-ecommerce-sales-prediction/
├── data/                      # Lưu trữ 7 file CSV dữ liệu thô (Đã bị .gitignore bỏ qua)
├── docs/                      # Tài liệu thiết kế & Khai báo AI
│   ├── define_problem.md      # Định nghĩa bài toán & Tiêu chí đánh giá
│   ├── design.md              # Kiến trúc ML Pipeline & Chiến lược Time-series split
│   └── AI_USAGE.md            # Khai báo mức độ sử dụng AI (Gemini Notebook)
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
1. Tải bộ dữ liệu **Store Sales - Time Series Forecasting** từ Kaggle.
2. Giải nén toàn bộ 7 file CSV vào thư mục `data/`.

---

## 4. Quy Trình Kỹ Thuật (ML Pipeline)
* **Time-Series Split**: Chia dữ liệu theo mốc thời gian $T$ **trước khi EDA & Preprocessing** để tuyệt đối chống hiện tượng **Data Leakage**.
* **Fit/Transform strict rule**: Bộ chuẩn hóa (`Scaler`, `Encoder`) chỉ `fit` trên tập Train và `transform` sang Validation/Test.
* **Feature Engineering**: Tạo đặc trưng độ trễ (Lag features), trung bình trượt (Rolling windows), biến mốc thời gian và thông tin ngày lễ/giá dầu.
* **Mô hình thực nghiệm**: Linear/Ridge Baseline, tiếp đến Decision Tree / Random Forest, sau đó XGBoost / LightGBM.

---

## 5. Tiêu Chí Đánh Giá (Evaluation Metrics)
* **RMSLE (Root Mean Squared Logarithmic Error)** - Metric chính.
* **RMSE** & **MAE** - Metric bổ trợ.

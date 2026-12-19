# Thiết Kế Hệ Thống & Machine Learning Pipeline (System Design)

## 1. Kiến trúc Pipeline Chuỗi Thời Gian (Time-Series Pipeline Architecture)

Dòng chảy dữ liệu tuân thủ nghiêm ngặt quy trình chuẩn:

```text
[Raw Data (7 CSVs)]
       │
       ▼
[1. Time-Series Data Split] ── (Chốt mốc T: Train / Validation)
       │
       ├──► [2. EDA (Train set only)]
       │
       ▼
[3. Data Merging & Integration] ── (Gộp stores, oil, holidays)
       │
       ▼
[4. Preprocessing & Encoding] ── (Fit on Train ──► Transform on Val/Test)
       │
       ▼
[5. Time-Series Feature Engineering] ── (Lag Features, Rolling Windows, Date Features)
       │
       ▼
[6. Model Training & Tuning] ── (Baseline: Ridge/Lasso ──► Advanced: XGBoost/LightGBM)
       │
       ▼
[7. Model Evaluation & Explainability]
```

---

## 2. Chiến lược Chia Dữ liệu (Time-Series Split Strategy)
* Không sử dụng Random Split (`train_test_split` ngẫu nhiên).
* Chọn mốc thời gian $T$ cắt theo chuỗi thời gian thực tế:
  * **Train Set**: Toàn bộ dữ liệu trước ngày $T$.
  * **Validation Set**: Khung thời gian liền kề sau ngày $T$ (dùng để kiểm thử siêu tham số và đánh giá mô hình).
  * **Test Set**: Khung thời gian dự báo tương lai.

---

## 3. Các Mô hình Đề xuất Thực nghiệm
1. **Baseline Model**: Linear Regression / Ridge Regression.
2. **Tree-based Models**: Decision Tree, Random Forest, XGBoost / LightGBM.

---

## 4. Cấu trúc Thư mục Dự án Local
```text
.
├── data/                      # Lưu trữ 7 file CSV (Được thêm vào .gitignore)
├── docs/                      # Tài liệu báo cáo Markdown
│   ├── define_problem.md      # Định nghĩa bài toán & Tiêu chí đánh giá
│   ├── design.md              # Kiến trúc ML Pipeline & Chiến lược Time-series split
│   └── AI_USAGE.md            # Khai báo mức độ sử dụng AI (Gemini Notebook)
├── notebooks/                 # Jupyter Notebooks thực nghiệm
│   └── 01_store_sales_pipeline.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

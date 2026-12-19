# Khai Báo Sử Dụng AI (AI Usage Declaration)

## 1. Công cụ AI Sử dụng
* **Gemini Notebook**:
  * Hỗ trợ tư vấn quy trình chuẩn Machine Learning Pipeline theo yêu cầu của bài giảng.
  * Hỗ trợ thiết kế cấu trúc thư mục project, khởi tạo các tài liệu chuẩn Markdown (`define_problem.md`, `design.md`, `AI_USAGE.md`).
  * Gợi ý cú pháp Python (Pandas, Scikit-learn, XGBoost/LightGBM) cho các bước xử lý dữ liệu và mô hình hóa.

---

## 2. Phân Định Trách Nhiệm & Đóng Góp
* **Phần sinh viên tự thực hiện**:
  * Đọc hiểu và phân tích yêu cầu bài Lab từ video giảng dạy của cô.
  * Tự tải và quản lý tập dữ liệu chuẩn từ Kaggle (*Store Sales - Time Series Forecasting*).
  * Lựa chọn mốc chia dữ liệu Time-Series Split để chống Data Leakage.
  * Chạy thực nghiệm, kiểm thử 100% code trên môi trường local (Jupyter / VS Code).
  * Trả lời vấn đáp và giải thích logic thuật toán (Explainability) trong 15 phút thuyết trình.
* **Phần AI (Gemini Notebook) hỗ trợ**:
  * Khởi tạo khung tài liệu `define_problem.md`, `design.md`, `AI_USAGE.md`.
  * Gợi ý cấu trúc code gộp dữ liệu (`merge`) và tạo đặc trưng chuỗi thời gian (`shift`, `rolling`).

---

## 3. Tuân thủ 6 Nguyên tắc Prompting Rules từ Giảng viên
1. **Understand before query**: Nhóm đã hiểu bản chất bài toán Time-Series Regression trước khi trao đổi với AI.
2. **Plans before implementation**: Lập kế hoạch thiết kế pipeline (`design.md`) trước khi viết code.
3. **Small prompt chains**: Chia nhỏ từng câu hỏi tương ứng với từng bước trong pipeline.
4. **Run & verify changes**: Tự tay chạy và kiểm thử 100% code trên máy local.
5. **Explain your code**: Nắm rõ ý nghĩa từng dòng code để sẵn sàng trả lời vấn đáp với giảng viên.
6. **No confidential data**: Không ném API key, thông tin bảo mật hay tài khoản vào prompt.

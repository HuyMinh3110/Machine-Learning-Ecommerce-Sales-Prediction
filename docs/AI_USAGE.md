# Khai Báo Sử Dụng AI (AI Usage Declaration)

## 1. Tool usage (Tên công cụ AI đã sử dụng)
- **Công cụ AI chính:** Gemini Notebook – Trợ lý AI chính dùng để tư vấn kiến trúc Machine Learning Pipeline, thiết lập khung mã nguồn ban đầu cho Jupyter Notebook (`01_store_sales_pipeline.ipynb`), xây dựng cấu trúc các file tài liệu báo cáo (`define_problem.md`, `design.md`), và định hướng giải quyết các bài toán kỹ thuật theo đúng chuẩn yêu cầu bài giảng.
- **Công cụ AI hỗ trợ:** Cursor – Trợ lý AI tích hợp trong trình soạn thảo code (IDE), dùng ở giai đoạn rà soát đối chiếu với yêu cầu bài giảng, sửa lỗi, viết bổ sung code và hoàn thiện các file tài liệu.
- **Công cụ AI hỗ trợ:** Claude Code – Trợ lý AI dòng lệnh, dùng để cài đặt môi trường, rà soát code (review) sau khi kéo commit mới, gộp code đánh giá bị lặp và thêm bước học lại LightGBM trên Train + Validation, cập nhật tài liệu tương ứng; đối chiếu bài với yêu cầu của giảng viên và viết phần phân tích số liệu (Cell 3A-3D, 5B, 6B, 8, 8B, 10B).

---

## 2. Purpose (Mục đích sử dụng AI trong bài toán)
* Trợ giúp xây dựng và chuẩn hóa cấu trúc khung cho Machine Learning Pipeline trong Jupyter Notebook (`01_store_sales_pipeline.ipynb`).
* Hỗ trợ tra cứu, phân tích nguyên nhân và định hướng phương án sửa các lỗi kỹ thuật phát sinh
* Hỗ trợ xây dựng cấu trúc các file tài liệu báo cáo (`.md`) chuẩn hóa theo yêu cầu dự án.
* Hỗ trợ rà soát chéo giữa tài liệu và mã nguồn, chuẩn hóa chú thích và nội dung in ra màn hình.

---

## 3. Student contribution (Đóng góp thực tế của sinh viên)
* **Kiểm soát kiến trúc Machine Learning và chống Data Leakage:** Tách Train / Validation / Test từ `train.csv` ngay ở Cell 2, trước mọi bước EDA và tiền xử lý. Cả 3 tập đều có `sales` thật: Train đến 2017-07-14, Validation 2017-07-15 đến 2017-07-30, Test 2017-07-31 đến 2017-08-15.
* **Kiểm soát quy tắc Fit/Transform:** Yêu cầu bộ mã hóa biến phân loại chỉ được `fit` trên tập Train, sau đó `transform` sang Validation và Test.
* **Phát hiện và khắc phục lỗi kỹ thuật:** Trực tiếp kiểm thử code trên môi trường local, phát hiện các lỗi phát sinh (lỗi ép kiểu ngày tháng `to_datetime` tại Cell 1, lỗi hardcode tên cột giá dầu tại Cell 4) và yêu cầu sửa sang logic lấy tên cột động.
* **Quyết định cách lưu kết quả:** Chỉ lưu 3 mô hình có trong bảng so sánh; bảng và biểu đồ nằm sẵn trong file notebook để trình bày.
* **Quản lý mã nguồn và bảo mật:** Trực tiếp cấu hình file `.gitignore` để loại bỏ toàn bộ dữ liệu thô (`data/`), mô hình đã huấn luyện (`models/`), file rác và môi trường ảo khỏi repository Git.

---

## 4. AI generated & Student modification (Phần AI sinh ra và chỉnh sửa của nhóm)

### Phần AI sinh ra (AI Generated)
* Khung mã nguồn nạp 7 file dữ liệu CSV thô từ thư mục `../data`.
* Hàm gộp dữ liệu (`merge_data`) nối thông tin cửa hàng (`stores`), giá dầu (`oil`) và ngày lễ (`holidays_events`). Ngày `Work Day` bị loại khỏi cờ `is_holiday` vì đó là ngày làm bù, không phải ngày nghỉ.
* Code khởi tạo và huấn luyện 2 mô hình thực nghiệm: **Ridge Regression (Baseline)** và **LightGBM Regressor (Advanced)**.
* Code tạo đặc trưng độ trễ (`shift`) và trung bình trượt (`rolling`) theo từng chuỗi cửa hàng - danh mục, đặc trưng `transactions_lag_16`.
* Code tinh chỉnh siêu tham số LightGBM (4 tổ hợp `learning_rate` x `num_leaves`), tính thêm chỉ số $R^2$.
* Khung các file tài liệu `define_problem.md`, `design.md`, `AI_USAGE.md`.
* Code học lại LightGBM trên Train + Validation (Cell 9), gộp hàm đánh giá và bỏ biểu đồ Validation bị lặp (Cell 6, Cell 10), do Claude Code viết theo yêu cầu của nhóm.
* Code và nhận xét của phần phân tích: EDA (Cell 3A-3D), kiểm tra tự động chống rò rỉ (Cell 5B), phân tích siêu tham số và thử trên nhiều đoạn thời gian (Cell 6B), giải thích mô hình (Cell 8, 8B), phân tích sai số (Cell 10B), do Claude Code viết theo yêu cầu của nhóm.

### Mục đích của các prompt chính với Claude Code
* Đối chiếu source code và kịch bản với yêu cầu trong buổi học và đề Practice 2, tìm điểm chưa đạt.
* Giải thích cách lấy cửa sổ thời gian, cách chia tập và lý do chọn 16 ngày, 28 ngày.
* Vá các điểm yếu, tập trung vào phân tích số liệu và tham số thay vì chỉ so sánh kết quả.
* Trình bày kết quả bằng biểu đồ và bảng, chú thích tiếng Việt theo từng phần.

### Phần nhóm rà soát và chỉnh sửa (Student Modification)
* **Thay đổi thứ tự thực thi:** Buộc cắt tập Validation **trước** bước EDA và tiền xử lý (AI ban đầu xử lý tiền xử lý trên toàn bộ dataset trước khi tách tập).
* **Sửa xử lý cột giá dầu:** Thay logic hardcode tên cột sang cơ chế nhận diện tên cột động:
  ```python
  oil_col = [col for col in oil_df.columns if col != 'date'][0]
  ```
* **Sửa cách điền khuyết giá dầu:** Tạo lịch ngày liên tục phủ cả Train, Validation và Test rồi mới `.ffill().bfill()`, để ngày đầu của tập Validation/Test vẫn lấy được giá dầu gần nhất từ giai đoạn trước, thay vì điền khuyết riêng lẻ trong từng tập.
* **Đơn giản hóa mã hóa biến phân loại:** Thay vòng lặp `LabelEncoder` có chỉnh sửa thủ công `classes_` bằng `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)`, chỉ `fit` trên tập Train, giúp code dễ giải thích hơn khi vấn đáp.
* **Bổ sung giải thích dữ liệu và EDA:** In kích thước và vài dòng đầu của 7 bảng dữ liệu ở Cell 1; bổ sung tỷ lệ `sales = 0`, biểu đồ xu hướng doanh số theo ngày và doanh số trung bình theo thứ trong tuần ở phần EDA (Cell 3A-3D), chỉ trên tập Train.
* **Đồng bộ mã nguồn với tài liệu:** Rà soát để `README.md` và `design.md` mô tả đúng những gì notebook thực sự làm (Lag, Rolling, 2 mô hình, tinh chỉnh, $R^2$, hạn chế và rủi ro kỹ thuật).
* **Chia lại tập cho bài lab:** Không dùng `test.csv` Kaggle để chấm điểm vì file đó không có `sales`. Lùi Train và Validation thêm 16 ngày, lấy 16 ngày cuối của `train.csv` làm Test có đáp án.
* **Ràng buộc độ trễ tối thiểu 16 ngày cho đặc trưng Lag/Rolling:** Mỗi cửa sổ Validation và Test dự báo liền 16 ngày, nên mọi đặc trưng doanh số quá khứ phải lùi ít nhất 16 ngày; `sales` cùng ngày không dùng làm đặc trưng của chính ngày đang dự báo. `sales` Validation được dùng làm nhãn khi học lại LightGBM ở Cell 9; `sales` Test chỉ dùng sau khi dự đoán để so sánh.
* **Giá dầu:** Dùng giá cách đây 16 ngày (`oil_price_lag_16`), vì lúc dự báo chưa biết giá của các ngày đó.
* **Xử lý `transactions.csv`:** Không dùng số giao dịch cùng ngày; chỉ dùng số giao dịch cách đây 16 ngày.
* **Cell 6:** Chọn siêu tham số và chọn mô hình trên Validation; vẽ bảng mẫu và biểu đồ dự đoán so với thực tế ngay tại bước này.
* **Cell 10:** So sánh dự đoán với thực tế trên Test; không xuất `submission.csv`. Hàm đánh giá dùng chung là `evaluate_on_split`; hàm vẽ biểu đồ dùng chung là `plot_pred_vs_actual`.
* **Cell 9 - học lại trên Train + Validation:** Sau khi chốt siêu tham số trên Validation, học lại LightGBM trên Train + Validation và chấm cạnh mô hình chỉ học trên Train ở tập Test. Giữ cả hai trong báo cáo, không dùng Test để đổi lựa chọn mô hình. Mức cải thiện 1.8% chỉ đo trên một đoạn Test nên không kết luận học lại luôn có lợi.
* **Huấn luyện trên `log1p(sales)`:** Đồng bộ biến mục tiêu với metric chính RMSLE; đưa các đặc trưng doanh số quá khứ về cùng thang `log1p` sau khi phát hiện mô hình Ridge ngoại suy sai trên thang gốc.
* **Cell 7:** So sánh độ dài cửa sổ 14, 28, 56 ngày; dùng 28 ngày vì tròn 4 tuần.
* **Chuẩn hóa văn bản:** Loại bỏ emoji trong mã nguồn, câu lệnh `print()` và chú thích; chuyển toàn bộ chú thích và nội dung in ra màn hình sang tiếng Việt có dấu.

---

## 5. Validation methods (Phương pháp kiểm thử lại kết quả của AI)
* **Thử nghiệm thực tế trên máy local (Local Execution):** Khởi chạy toàn bộ các cell code trong môi trường Python 3.12 (VS Code / Jupyter) trên máy cá nhân, đảm bảo không có cell nào báo lỗi hay treo.
* **Kiểm tra tính đúng của Time-Series Split:** Đối chiếu output Cell 2 để xác nhận Train kết thúc ngày 2017-07-14, Validation gồm 16 ngày (2017-07-15 đến 2017-07-30), Test gồm 16 ngày (2017-07-31 đến 2017-08-15), không chồng lấn, cả 3 tập đều có `sales`.
* **Kiểm tra dữ liệu sau khi gộp:** Xác nhận cột giá dầu không còn giá trị khuyết ở cả 3 tập Train, Validation và Test; xác nhận `sales = 0` được giữ nguyên, không bị xử lý như giá trị thiếu.
* **Kiểm tra đặc trưng chuỗi thời gian:** Xác nhận tập Validation và Test không còn giá trị khuyết ở các cột lag/rolling, và mọi độ trễ đều lùi tối thiểu 16 ngày.
* **Kiểm tra tự động trong notebook (Cell 5B):** xóa `sales` của Test rồi tính lại đặc trưng, kết quả phải không đổi; giá dầu và số giao dịch phải bằng đúng giá trị của 16 ngày trước; bộ mã hóa chỉ học từ Train.
* **Kiểm tra logic và chỉ số đánh giá (Metrics Audit):** Kiểm tra bảng so sánh (**RMSLE, RMSE, MAE, $R^2$**) giữa Ridge và LightGBM trên Validation và trên Test; LightGBM phải tốt hơn Baseline. Cell 6 phải có biểu đồ dự đoán so với thực tế trên Validation. Cell 10 phải có biểu đồ tương ứng trên Test.
* **Kiểm tra khả năng chạy lại:** Chạy toàn bộ notebook từ đầu, các bảng kết quả phải giống nhau giữa các lần chạy.
* **Kiểm tra đánh giá Test:** Xác nhận Cell 10 so sánh được dự đoán với `sales` thật trên Test, không thiếu dự đoán và không có doanh số âm.
* **Rà soát bảo mật và quy định Git (Security & Compliance Check):** Kiểm tra thư mục Git trước khi commit để đảm bảo không chứa file `.env`, API key, token cá nhân, dữ liệu thô hoặc file mô hình `.pkl` (`models/` nằm trong `.gitignore`).

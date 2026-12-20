# Khai Báo Sử Dụng AI (AI Usage Declaration)

## 1. Tool usage (Tên công cụ AI đã sử dụng)
- **Công cụ AI chính:** Gemini Notebook – Trợ lý AI chính dùng để tư vấn kiến trúc Machine Learning Pipeline, thiết lập khung mã nguồn ban đầu cho Jupyter Notebook (`01_store_sales_pipeline.ipynb`), xây dựng cấu trúc các file tài liệu báo cáo (`define_problem.md`, `design.md`), và định hướng giải quyết các bài toán kỹ thuật theo đúng chuẩn yêu cầu bài giảng.
- **Công cụ AI hỗ trợ:** Cursor – Trợ lý AI tích hợp trong trình soạn thảo code (IDE), dùng ở giai đoạn rà soát đối chiếu với yêu cầu bài giảng, sửa lỗi, viết bổ sung code (đặc trưng Lag/Rolling, tinh chỉnh siêu tham số, cờ nạp lại mô hình, xuất file dự đoán), chạy thử notebook trên máy local và hoàn thiện các file tài liệu.

---

## 2. Purpose (Mục đích sử dụng AI trong bài toán)
* Trợ giúp xây dựng và chuẩn hóa cấu trúc khung cho Machine Learning Pipeline trong Jupyter Notebook (`01_store_sales_pipeline.ipynb`).
* Hỗ trợ tra cứu, phân tích nguyên nhân và định hướng phương án sửa các lỗi kỹ thuật phát sinh khi xử lý dữ liệu chuỗi thời gian (như lỗi ép kiểu Datetime tại Cell 1, lỗi `KeyError: 'dpoi'` khi gộp bảng giá dầu ở Cell 4 do file `oil.csv` thực tế dùng cột `dcoilwtico`).
* Hỗ trợ xây dựng cấu trúc các file tài liệu báo cáo (`.md`) chuẩn hóa theo yêu cầu dự án.
* Hỗ trợ rà soát chéo giữa tài liệu và mã nguồn, chuẩn hóa chú thích và nội dung in ra màn hình sang tiếng Việt có dấu.

---

## 3. Student contribution (Đóng góp thực tế của sinh viên)
* **Kiểm soát kiến trúc Machine Learning và chống Data Leakage:** Trực tiếp yêu cầu và kiểm soát việc chốt mốc thời gian `T = 2017-07-31` để tách tập Validation (16 ngày cuối, từ 2017-07-31 đến 2017-08-15) ngay ở Cell 2, trước mọi bước EDA và tiền xử lý, nhằm tránh hoàn toàn hiện tượng rò rỉ dữ liệu.
* **Kiểm soát quy tắc Fit/Transform:** Yêu cầu bộ mã hóa biến phân loại chỉ được `fit` trên tập Train, sau đó `transform` sang Validation và Test.
* **Phát hiện và khắc phục lỗi kỹ thuật:** Trực tiếp kiểm thử code trên môi trường local, phát hiện các lỗi phát sinh (lỗi ép kiểu ngày tháng `to_datetime` tại Cell 1, lỗi hardcode tên cột giá dầu tại Cell 4) và yêu cầu sửa sang logic lấy tên cột động.
* **Tối ưu hóa phục vụ vấn đáp và demo:** Đưa thêm thư viện `joblib` vào pipeline để lưu cả 2 mô hình (Ridge và LightGBM) cùng bộ mã hóa ra thư mục `../models/`, và yêu cầu cờ `FORCE_RETRAIN`: đã có mô hình thì nạp lại, chưa có thì huấn luyện, nhờ đó khi báo cáo không cần huấn luyện lại.
* **Quản lý mã nguồn và bảo mật:** Trực tiếp cấu hình file `.gitignore` để loại bỏ toàn bộ dữ liệu thô (`data/`), mô hình đã huấn luyện (`models/`), file rác và môi trường ảo khỏi repository Git.

---

## 4. AI generated & Student modification (Phần AI sinh ra và chỉnh sửa của nhóm)

### Phần AI sinh ra (AI Generated)
* Khung mã nguồn nạp 7 file dữ liệu CSV thô từ thư mục `../data`.
* Hàm gộp dữ liệu (`merge_data`) nối thông tin cửa hàng (`stores`), giá dầu (`oil`) và ngày lễ (`holidays_events`).
* Code khởi tạo và huấn luyện 2 mô hình thực nghiệm ban đầu: **Ridge Regression (Baseline)** và **LightGBM Regressor (Advanced)**.
* Code tạo đặc trưng độ trễ (`shift`) và trung bình trượt (`rolling`) theo từng chuỗi cửa hàng - danh mục, đặc trưng `transactions_lag_16`.
* Code tinh chỉnh siêu tham số LightGBM (4 tổ hợp `learning_rate` x `num_leaves`), tính thêm chỉ số $R^2$, cờ `FORCE_RETRAIN` để nạp lại mô hình đã lưu, và bước dự đoán tập Test, xuất `submission.csv`.
* Khung các file tài liệu `define_problem.md`, `design.md`, `AI_USAGE.md`.

### Phần nhóm rà soát và chỉnh sửa (Student Modification)
* **Thay đổi thứ tự thực thi:** Buộc cắt tập Validation **trước** bước EDA và tiền xử lý (AI ban đầu xử lý tiền xử lý trên toàn bộ dataset trước khi tách tập).
* **Sửa xử lý cột giá dầu:** Thay logic hardcode tên cột sang cơ chế nhận diện tên cột động:
  ```python
  oil_col = [col for col in oil_df.columns if col != 'date'][0]
  ```
* **Sửa cách điền khuyết giá dầu:** Tạo lịch ngày liên tục phủ cả Train, Validation và Test rồi mới `.ffill().bfill()`, để ngày đầu của tập Validation/Test vẫn lấy được giá dầu gần nhất từ giai đoạn trước, thay vì điền khuyết riêng lẻ trong từng tập.
* **Đơn giản hóa mã hóa biến phân loại:** Thay vòng lặp `LabelEncoder` có chỉnh sửa thủ công `classes_` bằng `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)`, chỉ `fit` trên tập Train, giúp code dễ giải thích hơn khi vấn đáp.
* **Bổ sung giải thích dữ liệu và EDA:** In kích thước và vài dòng đầu của 7 bảng dữ liệu ở Cell 1; bổ sung tỷ lệ `sales = 0`, biểu đồ xu hướng doanh số theo ngày và doanh số trung bình theo thứ trong tuần ở Cell 3 (chỉ trên tập Train).
* **Giới hạn phạm vi mô hình theo đúng yêu cầu bài giảng:** AI từng mở rộng sang 5 mô hình (thêm Decision Tree, Random Forest, XGBoost); nhóm rà soát lại yêu cầu (tối thiểu 1 Baseline và 1 Advanced) và quyết định quay về 2 mô hình Ridge và LightGBM để làm ít nhưng chuẩn chỉnh, đồng thời bổ sung bước tinh chỉnh siêu tham số cho LightGBM.
* **Đồng bộ mã nguồn với tài liệu:** Rà soát để `README.md` và `design.md` mô tả đúng những gì notebook thực sự làm (Lag, Rolling, 2 mô hình, tinh chỉnh, $R^2$, hạn chế và rủi ro kỹ thuật).
* **Ràng buộc độ trễ tối thiểu 16 ngày cho đặc trưng Lag/Rolling:** Tập Test cần dự báo liền 16 ngày mà không có doanh số thực tế, nên mọi đặc trưng doanh số quá khứ phải lùi ít nhất 16 ngày; loại bỏ lựa chọn lag 1/lag 7 vì gây rò rỉ dữ liệu.
* **Xử lý `transactions.csv`:** Không dùng số giao dịch cùng ngày vì dữ liệu chỉ có đến 2017-08-15, không phủ giai đoạn Test; chỉ dùng số giao dịch cách đây 16 ngày.
* **Huấn luyện trên `log1p(sales)`:** Đồng bộ biến mục tiêu với metric chính RMSLE; đưa các đặc trưng doanh số quá khứ về cùng thang `log1p` sau khi phát hiện mô hình Ridge ngoại suy sai trên thang gốc.
* **Lưu kèm bộ mã hóa và danh sách đặc trưng cùng mô hình:** Khi nạp lại, notebook so sánh với dữ liệu hiện tại và tự huấn luyện lại nếu không khớp; thêm `joblib` vào `requirements.txt`.
* **Chuẩn hóa văn bản:** Loại bỏ 100% Emoji trong mã nguồn, câu lệnh `print()` và chú thích; chuyển toàn bộ chú thích và nội dung in ra màn hình sang tiếng Việt có dấu.

---

## 5. Validation methods (Phương pháp kiểm thử lại kết quả của AI)
* **Thử nghiệm thực tế trên máy local (Local Execution):** Khởi chạy toàn bộ 9 cell code trong môi trường Python 3.12 (VS Code / Jupyter) trên máy cá nhân, đảm bảo không có cell nào báo lỗi hay treo.
* **Kiểm tra tính đúng của Time-Series Split:** Đối chiếu output Cell 2 để xác nhận tập Train kết thúc ngày 2017-07-30 và tập Validation gồm đúng 16 ngày (2017-07-31 đến 2017-08-15), không có ngày nào bị chồng lấn.
* **Kiểm tra dữ liệu sau khi gộp:** Xác nhận cột giá dầu không còn giá trị khuyết ở cả 3 tập Train, Validation và Test; xác nhận `sales = 0` được giữ nguyên, không bị xử lý như giá trị thiếu.
* **Kiểm tra đặc trưng chuỗi thời gian:** Xác nhận tập Validation và Test không còn giá trị khuyết ở các cột lag/rolling, và mọi độ trễ đều lùi tối thiểu 16 ngày.
* **Kiểm tra logic và chỉ số đánh giá (Metrics Audit):** Kiểm tra tính hợp lý của bảng so sánh (**RMSLE, RMSE, MAE, $R^2$**) giữa Ridge và LightGBM trên tập Validation; LightGBM phải tốt hơn Baseline. Kết quả bất thường (Ridge cho RMSE hàng chục triệu ở lần chạy đầu) được truy nguyên và sửa trước khi chấp nhận.
* **Kiểm tra cơ chế tái sử dụng mô hình:** Chạy thử đủ 3 trường hợp: chưa có thư mục `models/` (tự huấn luyện và lưu), đã có mô hình với `FORCE_RETRAIN = False` (nạp từ file, file không bị ghi đè, bảng so sánh giống hệt lần huấn luyện), và `FORCE_RETRAIN = True` (huấn luyện lại và ghi đè).
* **Kiểm tra mô hình đã lưu và file nộp bài:** Nạp lại mô hình từ file `.pkl` và dự đoán thử trên Validation; xác nhận `submission.csv` đủ 28.512 dòng như `sample_submission.csv`, không thiếu dự đoán và không có doanh số âm.
* **Rà soát bảo mật và quy định Git (Security & Compliance Check):** Kiểm tra thư mục Git trước khi commit để đảm bảo không chứa file `.env`, API key, token cá nhân, dữ liệu thô, file mô hình `.pkl` hay file dự đoán (`models/`, `submissions/` đều nằm trong `.gitignore`).

# Định Nghĩa Bài Toán

## 1. Tổng quan & Ngữ cảnh Nghiệp vụ
* **Tên dự án**: E-Commerce & Retail Store Sales Prediction (Machine Learning Lab 02)
* **Lĩnh vực**: Thương mại điện tử / Quản lý chuỗi bán lẻ.
* **Người dùng mục tiêu**: Quản lý cửa hàng, bộ phận nhập hàng và bộ phận marketing của chuỗi bán lẻ.
* **Mục tiêu nghiệp vụ**: Dự đoán số lượng/doanh số bán hàng của các dòng sản phẩm tại các điểm bán. Hỗ trợ lập kế hoạch nhập hàng, quản lý kho bãi (tránh tồn kho quá hạn hoặc hết hàng) và hỗ trợ lập chiến dịch Marketing.

---

## 2. Loại bài toán Machine Learning
* **Dạng bài toán**: Hồi quy chuỗi thời gian (**Time-Series Regression**).
* **Đầu vào (Input)**:
  * Lịch sử giao dịch bán hàng theo mốc thời gian (`date`, `store_nbr`, `family`, `onpromotion`).
  * Thông tin đặc trưng cửa hàng (`city`, `state`, `type`, `cluster`).
  * Các biến vĩ mô & Sự kiện (`oil` - giá dầu cách đây 16 ngày, `holidays_events` - ngày lễ/sự kiện).
  * Lịch sử doanh số và số giao dịch (`transactions`) của chính cửa hàng/danh mục, lùi tối thiểu 16 ngày so với ngày cần dự báo.
* **Đầu ra (Target Variable `y`)**: `sales` (Doanh số bán ra - biến số liên tục / Numerical Variable).
* **Chia tập cho bài lab**: Train, Validation và Test đều lấy từ `train.csv`, nên cả 3 tập đều có `sales` thật. `test.csv` của cuộc thi Kaggle không có đáp án, không dùng để chấm điểm lab.
* **Vai trò từng tập**:
  * Train: mô hình học ở bước chọn siêu tham số.
  * Validation: kiểm chứng và chọn siêu tham số. Sau khi đã chốt, 16 ngày này được gộp vào Train để học lại LightGBM, giúp chuỗi học liền tới sát tập Test.
  * Test: tập giữ lại cuối cùng, chỉ dùng để so dự đoán với `sales` thật.

---

## 3. Tiêu chí Đánh giá
Đánh giá độ chính xác của mô hình hồi quy dựa trên các chỉ số chuẩn:
1. **RMSLE (Root Mean Squared Logarithmic Error)**: Chỉ số chính (dùng theo chuẩn cuộc thi Kaggle Store Sales).
2. **RMSE (Root Mean Squared Error)**: Đo lường mức độ lệch tuyệt đối của doanh số.
3. **MAE (Mean Absolute Error)**: Độ lỗi trung bình tuyệt đối dễ giải thích nghiệp vụ.
4. **$R^2$ Score**: Mức độ giải thích sự thay đổi dữ liệu của mô hình.

---

## 4. Ràng buộc Kỹ thuật
* **Chống rò rỉ dữ liệu (Data Leakage)**: Bắt buộc chia Train/Validation/Test theo mốc thời gian **TRƯỚC** khi tiến hành EDA và Preprocessing. Ở bước chọn mô hình, `sales` của Validation chỉ dùng để chấm điểm và chọn siêu tham số. Sau khi đã chốt, `sales` Validation được dùng làm nhãn khi học lại LightGBM trên Train + Validation. `sales` của Test chỉ dùng để chấm điểm sau khi dự đoán, không tham gia huấn luyện.
* **Quy tắc Fit/Transform**: Mọi phép chuẩn hóa (`Scaler`, `Encoder`, `Imputer`) chỉ được `fit` trên tập Train, sau đó áp dụng `transform` sang tập Validation và Test.
* **Phân biệt Zero và Null**: Giá trị `sales = 0` được tính là dữ liệu bán hàng hợp lệ (ngày đó không bán được hàng), không xử lý như giá trị thiếu (`Null/Missing`).

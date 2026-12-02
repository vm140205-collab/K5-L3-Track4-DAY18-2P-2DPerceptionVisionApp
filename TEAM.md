# Thành viên nhóm

Điền file này khi làm nhóm. Mỗi thành viên tự nộp cùng link repo trên LMS.

| Họ và tên | MSSV | Vai trò | Phần việc |
|---|---|---|---|
| Nguyễn Văn Minh | `2A202604114` | Dữ liệu và đánh giá | Tái tạo dataset, rà ảnh và nhãn test, kiểm tra các phiên không giao nhau, đối chiếu log và giải thích lỗi trong mục 2 và 4 của báo cáo. |
| Trần Tùng Lâm | `2A202603893` | Mô hình và app | Tái chạy hai cấu hình trên val, kiểm trọng số và ba trạng thái CLI, tái tạo demo, kiểm lệnh cài/chạy trong mục 3, 5 và 8 của báo cáo. Thêm cảnh báo vượt phạm vi và trang web. |

Đây là **phân công đề xuất**, không phải xác nhận đã hoàn thành. Trước khi nộp, người phụ trách dữ liệu chạy CLI từ README; người phụ trách app đối chiếu độc lập bốn ảnh lỗi với log test. Cả hai cùng đọc báo cáo, thử các đường dẫn và chạy `python verify.py`.

## Kiểm tra trước khi nộp

- **Đã có bằng chứng kỹ thuật:** [bảng rà nhãn có AI hỗ trợ](docs/test-label-audit.csv) khớp 60/60 ảnh; các tập không chung mã phiên hoặc pixel trùng hệt; chạy lại trên mô hình đã chốt cho cùng log test và cùng bốn ảnh lỗi.
- **Minh đã xác nhận:** tự tái tạo dữ liệu, rà nhãn test, đối chiếu bốn ảnh đếm sai và chạy CLI.
- **Lâm đã ghi nhận:** chạy lại train, đo test, thử CLI với ba mục tiêu và mở trang web. Chưa ghi nhận lượt đối chiếu độc lập bốn ảnh lỗi.
- **Chưa chốt bản nộp:** chỉ chốt sau khi cả hai xác nhận và kiểm tra lại repo công khai.

## Đóng góp cá nhân (INDIVIDUAL)

Mỗi người điền phần mình thực sự hoàn thành và một điều đã học trước khi nộp.

### NguyenVanMinh-2A202604114

**Phần đã làm.** Tôi tự tái tạo bộ dữ liệu tổng hợp, rà nhãn test và đối chiếu bốn ảnh đếm sai với kết quả trong báo cáo. Tôi cũng chạy CLI trên ảnh mẫu để kiểm tra cách app báo kết quả.

**Điều rút ra.** Hai vòng chạm nhau có thể bị gộp thành một vùng, còn một vòng lớn có thể làm mô hình đếm dư. Xem từng ảnh sai giúp phân biệt hai kiểu lỗi này; chỉ nhìn độ chính xác chung thì không thấy được.

### TranTungLam-2A202603893

Tôi phụ trách mô hình và app. Bản đầu tiên trong repo đã có mô hình và CLI, nên tôi chọn bổ sung hai thứ người đóng bộ linh kiện sẽ cần.

**Cảnh báo khay quá nhiều vòng.** App cũ báo "đủ" cho khay sáu vòng khi mục tiêu là 4, vì số đếm bị chặn ở 4. Bản mới trả `review` để người dùng kiểm tay. Luật này bắt được 60/60 ảnh sáu vòng nhưng chỉ 44/60 ảnh năm vòng, do hai vòng dính nhau bị tính thành một vùng. Tôi giữ nguyên mô hình vì đã xem lỗi test, chỉnh tiếp rồi đo lại trên tập đó sẽ không còn trung thực.

**Phần tự chạy lại.** Sinh dữ liệu, train hai cấu hình, đo test, thử CLI với ba mục tiêu trên ảnh mẫu và mở trang web.

**Điều học được.** Điểm test cao chỉ nói về loại ảnh có trong tập test. Mô hình đếm đúng 56/60 ảnh, nhưng tập đó không có khay nào quá bốn vòng nên lỗi báo "đủ" cho khay sáu vòng không hề lộ ra. Với app, tôi cần thử cả đầu vào nằm ngoài phạm vi đã học.

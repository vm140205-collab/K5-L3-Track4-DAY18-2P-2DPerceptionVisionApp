# Kiểm khay — đếm vòng đệm và báo thiếu

## 1. Ý tưởng

Trước khi đóng một bộ linh kiện, người chuẩn bị chụp khay từ trên xuống, nhập số vòng đệm cần có và xem còn thiếu hay thừa bao nhiêu. Bản thử nghiệm nhận 0–4 vòng đệm tối trên nền sáng. Hai mốc tham chiếu cho test tổng hợp: sai số tuyệt đối trung bình không quá 0,5 vòng/ảnh và bắt được ít nhất 85% ảnh thiếu khi mục tiêu là ba vòng.

## 2. Dữ liệu (data card)

Toàn bộ 280 ảnh xám 128×128 do bộ sinh trong [`src/tray.py`](src/tray.py) tạo cho bài này; không tải dữ liệu ngoài, không dùng ảnh người hay dữ liệu cá nhân, chưa công bố giấy phép riêng cho ảnh. Mỗi ảnh có nhãn 0–4 lấy từ số vòng thực sự được vẽ. Vòng có kích thước biến đổi và đôi khi chạm hoặc chồng nhẹ; ảnh có nhiễu sáng và đốm nhỏ trên nền.

Mỗi phiên mô phỏng có màu nền, gradient sáng, cỡ vòng trung bình và seed riêng. Chia theo phiên trước khi sinh ảnh: train 160 ảnh/8 phiên, val 60 ảnh/3 phiên, test 60 ảnh/3 phiên. Mỗi phiên có 20 ảnh, bốn ảnh cho mỗi số vòng; không augmentation. Các manifest `runs/data/{train,val,test}.csv` lưu đường dẫn ảnh, mã phiên và nhãn. Kiểm tra SHA-256 cho cả tệp PNG và mảng pixel đã giải mã: không có ảnh trùng trong từng tập hay giữa các tập; mã phiên cũng không giao nhau. Ở lượt rà bổ sung, trợ lý AI đếm vòng trên 60 ảnh đã xáo thứ tự, không hiển thị nhãn hay dự đoán, rồi mới so với manifest: 60/60 khớp. Xem [bảng đối chiếu từng ảnh](docs/test-label-audit.csv). Khi rà thủ công, nên đếm trên ảnh ẩn nhãn trước rồi mới mở bảng `runs/test-audit.png` để đối chiếu, tránh bị số có sẵn dẫn dắt. Lượt rà có AI không thay cho lần kiểm tra của thành viên nhóm.

## 3. Model và train

Dùng hồi quy ridge có ba đầu vào: diện tích vùng tối, số vùng tối đủ lớn và diện tích vùng lớn nhất. Ảnh được đưa về ảnh xám 128×128; pixel tối hơn trung vị ít nhất khoảng 65 mức được gom theo liên thông bốn hướng. Các vùng dưới 45 pixel không tính vào hai đặc trưng liên thông. Chuẩn hóa theo train rồi học trọng số bằng NumPy với hệ số phạt 0,1; đầu ra được làm tròn và giới hạn về 0–4. Đây là mô hình được fit trên bộ ảnh sinh, không dùng pretrained hay GPU.

Train và chọn mô hình trên CPU (WSL, Python 3.12), lệnh train chạy khoảng 3,4 giây theo đồng hồ hệ thống ở lượt ghi log. Ưu tiên MAE val thấp hơn; nếu bằng nhau, ưu tiên recall thiếu cao hơn, tỷ lệ báo thiếu nhầm thấp hơn rồi ít đặc trưng hơn. [`docs/train-log.csv`](docs/train-log.csv) chứa cấu hình và số đo val; mô hình đã chốt ở [`models/tray.json`](models/tray.json).

Tái chạy trên Windows, Python 3.10 với đúng phiên bản trong `requirements.txt` cho cùng log train và cùng mô hình được chọn. Trọng số chỉ lệch ở các chữ số làm tròn cuối, nên so `tray.json` từng byte giữa hai máy có thể báo khác.

## 4. Đo trung thực

Kết quả test: Exact accuracy = 0.933333

Mô hình đã lưu đếm đúng 56/60 ảnh từ 3 phiên test chưa dùng để train/chọn cấu hình. MAE là 0,0667 vòng/ảnh. Với mục tiêu 3 vòng, recall cảnh báo thiếu là 36/36, tỷ lệ báo thiếu nhầm là 0/24. Bốn lỗi đếm đều sai một vòng và không đổi quyết định thiếu hay không thiếu ở đúng mục tiêu 3. Số liệu và mã ảnh nằm trong [`docs/test-metrics.txt`](docs/test-metrics.txt).

![Bốn trường hợp đếm sai trên test](docs/test-errors.png)

| Ảnh test | Đúng → dự đoán | Quan sát |
|---|---:|---|
| `test-01/04.png` | 1 → 2 | Chỉ có một vùng lớn, nhưng 548 pixel tối trong vùng đó làm đặc trưng diện tích kéo dự đoán lên. |
| `test-02/07.png` | 2 → 1 | Hai vòng nhỏ chạm nhau bên phải; bộ trích đặc trưng gom cả hai thành một vùng. |
| `test-02/09.png` | 4 → 3 | Hai vòng trên bên phải dính nhau; bốn vòng chỉ tạo ba vùng lớn, tổng diện tích tối cũng nhỏ. |
| `test-03/02.png` | 1 → 2 | Một vòng cỡ lớn và các đốm nền cho 610 pixel tối tổng cộng. Model dự đoán hai mặc dù chỉ có một vùng lớn. |

Tập test cân bằng số vòng và chỉ có ba phiên sinh từ cùng một bộ dựng ảnh. Recall 100% ở mục tiêu 3 không chứng minh rằng app đạt kết quả tương tự với số mục tiêu khác hay ảnh chụp thật.

## 5. App

CLI nhận một ảnh và số vòng mục tiêu từ 1 đến 4. Nó đọc trọng số đã lưu, đếm vòng, rồi trả số dự đoán và một trong bốn trạng thái: `short` (thiếu), `ok` (đủ), `extra` (thừa), `review` (cần kiểm tay). `difference` là số vòng đang thiếu hoặc thừa. Demo dùng ảnh validation đếm được 2 vòng và báo thiếu 1 khi mục tiêu là 3.

Mô hình chỉ học khay có 0–4 vòng nên số đếm bị chặn ở 4. Trước khi có `review`, khay sáu vòng với mục tiêu 4 sẽ bị báo `ok`. Giờ app xem số vùng tối đủ lớn trước: nếu hơn 4 thì không đưa ra số đếm mà yêu cầu người dùng kiểm tay. Giới hạn 4 lấy từ phạm vi nhãn train, không chỉnh theo lỗi test. Trọng số và số đo ở mục 4 không đổi.

Thử luật này trên ảnh sinh mới, dùng cấu hình ánh sáng của các phiên val: bắt được 44/60 ảnh năm vòng và 60/60 ảnh sáu vòng, báo nhầm 0/60 ảnh val có 0–4 vòng. Log ở [`docs/overflow-check.txt`](docs/overflow-check.txt). Những ảnh năm vòng bị sót có hai vòng dính nhau, chỉ còn bốn vùng tối. Với mục tiêu 4, các ảnh này vẫn có thể bị báo `ok`, nên `review` giảm rủi ro chứ chưa loại bỏ hết.

Trang web ở [`src/web.py`](src/web.py) và [`src/web.html`](src/web.html) dùng cùng hàm `check` với CLI. Người dùng chọn ảnh và số vòng cần có, trang hiện kết luận kèm một hàng vòng: vòng đậm là đã đếm được, nét đứt là còn thiếu, màu cam là thừa. Máy chủ chỉ nghe trên `127.0.0.1` và không lưu ảnh tải lên.

![Trang web báo thiếu một vòng](docs/demo/web-short.png)

![Trang web yêu cầu kiểm tay khi khay có sáu vòng](docs/demo/web-review.png)

Demo: docs/demo/result.png

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh hai mô hình ridge có cùng dữ liệu train và cùng 60 ảnh val. Chỉ dùng diện tích vùng tối: MAE 0,2167, recall thiếu 94,44%, báo thiếu nhầm 16,67%. Thêm số vùng lớn và diện tích vùng lớn nhất: MAE 0,0500, recall thiếu 100%, báo thiếu nhầm 8,33%. Chọn phương án thứ hai dựa trên val; không đo test cho phương án đã loại.

## 7. Hạn chế và bước tiếp

Ảnh chụp nghiêng, kim loại phản sáng, nền tối và các vòng xếp chồng nhiều đều có thể làm model đếm sai. Bộ sinh cũng không mô phỏng bóng đổ thật hay vật tròn dễ nhầm. Bước tiếp theo là chụp vài phiên ảnh thật với khay, cỡ vòng và ánh sáng khác nhau, kiểm tra nhãn bằng đếm tay và đánh giá trên một tập holdout ảnh thật mới. Không chỉnh theo bốn lỗi của test hiện tại rồi báo lại trên chính tập đó.

## 8. Cách chạy lại

Dùng Python 3.10–3.12. Chạy từ gốc repo; có thể chạy demo bằng model và ảnh đi kèm mà không cần sinh dữ liệu hay train lại.

```sh
python -m pip install -r requirements.txt
python -m src.tray check models/tray.json docs/demo/input.png --target 3
python -m src.web
```

Lệnh cuối mở trang web ở `http://127.0.0.1:8018`. Nhấn Ctrl+C để dừng, thêm `--port` nếu cổng đã bị dùng.

Để tái tạo dữ liệu, log, model và ảnh lỗi mà không ghi đè bản nộp:

```sh
python -m src.tray generate runs/data
python -m src.tray train runs/data runs/tray.json runs/train-log.csv
python -m src.tray evaluate runs/data runs/tray.json runs/test-metrics.txt runs/test-errors.png runs/test-audit.png
python -m src.tray check runs/tray.json docs/demo/input.png --target 3 --demo runs/demo.png
python -m src.tray overflow runs/data runs/tray.json runs/overflow-check.txt
python -m unittest discover -s tests
python verify.py
```

`runs/` bị Git bỏ qua; không cần tải dữ liệu ở nơi khác. Không có ngưỡng confidence cần tải. `--target` là số lượng vòng cần cho một bộ, mặc định 3, không phải tham số học từ test.

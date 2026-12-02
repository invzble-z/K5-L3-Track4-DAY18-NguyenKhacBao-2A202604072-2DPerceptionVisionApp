# PostureGuard · Cảnh báo ngồi sai tư thế qua webcam laptop

Nguyễn Khắc Bào · 2A202604072 · K5 · Track 4 · Day 18 (làm cá nhân)

<!-- TODO(sáng mai): thay mọi chỗ "TODO" bằng số thật từ docs/*.txt rồi xoá các comment này. -->

## 1. Ý tưởng
PostureGuard dành cho sinh viên và người làm việc ngồi lâu trước laptop. App đọc webcam, phân loại mỗi frame thành `upright` (ngồi thẳng), `slouch` (cúi sát màn hình / gù lưng) hoặc `away` (rời ghế). Khi thấy `slouch` liên tiếp N frame, app bật cảnh báo kèm tiếng bíp, rồi tắt sau M frame ngồi đúng để không nhấp nháy. App cũng tính tỷ lệ thời gian ngồi đúng trong phiên. Tiêu chí "dùng được": trên tập test tự chụp, **recall lớp slouch ≥ 0.85** (không bỏ sót việc ngồi sai) và **precision ≥ 0.75** (không làm phiền người dùng).

## 2. Dữ liệu (data card)
- **Tự chụp (toàn bộ val và test, một phần train):** webcam tích hợp của laptop, chụp bằng `python -m src.capture_dataset`. Có 4 phiên: `src01_desk_front` và `src02_angle_shift` vào train, `src03_val_lighting` vào val, `src04_test_heldout` vào test. Mỗi phiên quay riêng ba lớp. Số ảnh: TODO train / TODO val / TODO test.
- **Tải về (chỉ train):** TODO tên dataset, URL, license (xem `dataset/SOURCES.md`). Ảnh nhập bằng `python -m src.import_public`. Lớp `good` đổi thành `upright`, lớp `bad` đổi thành `slouch`, lớp không rõ nghĩa bị bỏ. Số ảnh: TODO. Dataset công khai không có lớp `away`, nên `away` chỉ có ảnh tự chụp và loss được đánh trọng số theo lớp.
- **Gán nhãn:** nhãn theo phiên chụp (mỗi lần chụp chỉ có một tư thế). Sau đó tôi xem lại từng ảnh test và val, chuyển ảnh sai tư thế sang đúng thư mục hoặc xoá. TODO số ảnh đã sửa, thời gian soát.
- **Chống rò rỉ:** chia theo phiên chụp trước khi augmentation. Các frame liền nhau của cùng phiên không bao giờ nằm ở hai split khác nhau. Ảnh public chỉ vào train. `src/evaluate.py` dừng nếu val hoặc test có file `pub_*`.
- **Riêng tư:** chỉ có ảnh của chính tôi. Khuôn mặt được làm mờ trước khi ghi ra đĩa: dùng YuNet nếu có file model, nếu không thì làm mờ cố định vùng nửa trên giữa khung hình.

## 3. Model và train
Bài toán phân loại ảnh 3 lớp. Tôi fine-tune `MobileNetV3-Small` pretrained ImageNet ở ảnh 224×224. Lý do chọn: máy chỉ có CPU (i7-1355U, không GPU rời), app phải chạy realtime, và model nhỏ đủ cho tín hiệu toàn thân. Cấu hình: AdamW lr 1e-3, cosine, batch 16, TODO epoch, CrossEntropy có trọng số lớp. Augmentation: RandomResizedCrop (0.7–1.0), lật ngang, ColorJitter, xoay ±8°. Không lật dọc và không xoay mạnh vì sẽ làm đổi nghĩa tư thế. Checkpoint được chọn theo macro-F1 trên val. Train trên laptop, mất TODO phút. Log: `docs/train-log.csv`. Weights: `models/final.pt`.

## 4. Đo trung thực
Ngưỡng `P(slouch)` được chọn trên val: ngưỡng có precision cao nhất mà vẫn giữ recall slouch ≥ 0.85 (`docs/val-threshold.txt`, `models/conf.txt` = TODO). Sau đó tôi chạy test đúng một lần với model và ngưỡng đã chốt.

Kết quả test: Recall = TODO

<!-- Ghi đủ: accuracy, slouch_precision, latency, số ảnh test, từ docs/test-metrics.txt -->

Phân tích lỗi (ảnh trong `docs/errors/`):
1. TODO ![lỗi 1](docs/errors/err01_TODO.jpg) — vì sao sai.
2. TODO
3. TODO

Giới hạn của phép đo: test chỉ có một người, một bàn, một phiên ánh sáng, nên kết quả chưa đại diện cho người khác hay phòng khác.

## 5. App
`python -m src.app` đọc webcam và gọi model trên từng frame. Xác suất được đưa vào `PostureAlertEngine` (`src/posture_logic.py`). Engine áp ngưỡng slouch đã chọn trên val, chỉ bật cảnh báo sau 4 frame slouch liên tiếp và tắt sau 3 frame không slouch. Khi bật cảnh báo, app viền đỏ khung hình, phát tiếng bíp và in lời khuyên. App cũng hiển thị tỷ lệ ngồi đúng trong phiên, FPS và tạm dừng đếm khi người dùng rời ghế. Khuôn mặt được làm mờ cả trên màn hình lẫn video ghi lại.

Demo: docs/demo.mp4

## 6. Thử nghiệm thêm (tuỳ chọn)
TODO (tuỳ chọn): so sánh train chỉ bằng ảnh tự chụp với train có thêm dataset public, cùng val, cùng test.

## 7. Hạn chế và bước tiếp
Model chỉ học từ một người và một góc webcam, nên sẽ kém khi đổi ghế, đổi góc laptop, khi ngồi ngược sáng hoặc có nhiều người trong khung hình. Phân loại theo từng frame không biết thời gian ngồi sai thực sự bao lâu ngoài bộ đếm N frame. Nếu có thêm một tuần, tôi sẽ thu dữ liệu từ nhiều người và nhiều phòng, thử pose keypoint (vai, tai, mũi) để tính góc cổ thay vì phân loại cả ảnh, rồi so sánh công bằng trên cùng tập test.

## 8. Cách chạy lại
Từ gốc repo, Python 3.11, chỉ cần CPU:

```powershell
uv venv --seed "$env:TEMP\ai20k-day18"
$Py = "$env:TEMP\ai20k-day18\Scripts\python.exe"
uv pip install --python $Py torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python $Py -r requirements.txt

& $Py -m src.capture_dataset                                   # chụp dataset/{train,val,test}
& $Py -m src.import_public --src <export.zip> --name <tag> --url <URL> --license "CC BY 4.0"
& $Py -m src.train --epochs 15                                 # -> models/final.pt, docs/train-log.csv
& $Py -m src.evaluate --split val                              # -> models/conf.txt
& $Py -m src.evaluate --split test                             # -> docs/test-metrics.txt, docs/errors/
& $Py -m src.app --record docs/demo.mp4                        # q để thoát
```

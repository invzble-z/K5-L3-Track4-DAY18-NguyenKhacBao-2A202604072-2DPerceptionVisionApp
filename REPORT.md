# PostureGuard · Cảnh báo ngồi sai tư thế

Nguyễn Khắc Bào · 2A202604072 · K5 · L3 · Track 4 · Day 18 (làm cá nhân)

## 1. Ý tưởng
PostureGuard dành cho sinh viên và dân văn phòng ngồi lâu trước máy tính. App nhận ảnh hoặc luồng camera, phân loại tư thế ngồi thành `upright` (ngồi thẳng) hoặc `slouch` (gù lưng, cúi người, ngả sai). Khi `slouch` kéo dài N frame liên tiếp, app mới bật cảnh báo. App cũng tính tỷ lệ thời gian ngồi đúng trong phiên. Vì đây là công cụ nhắc nhở, báo nhầm sẽ làm người dùng tắt app, còn bỏ sót thì app vô dụng. Tiêu chí "dùng được" trên tập test chưa thấy: **recall lớp slouch ≥ 0.85 và precision lớp slouch ≥ 0.85**.

## 2. Dữ liệu (data card)
- **Nguồn (tải về toàn bộ):** [Sitting Posture Classification v1](https://universe.roboflow.com/khaldas-workspace/sitting-posture-classification-ccvao-e9i4p) trên Roboflow Universe (khaldas-workspace), license **CC BY 4.0**. Bản export dạng folder có 6,469 ảnh: train 5,913, valid 182, test 92, gồm các lớp `good_posture`, `bad_posture` và `Unlabeled`. Ảnh chụp người ngồi từ bên cạnh, nhiều bối cảnh, có cả ảnh minh hoạ. Không có ảnh tự chụp trong bài nộp.
- **Vấn đề phát hiện khi soát:** Roboflow đã augment ×3 cả ba split bằng lật dọc, xoay 90/180/270°, shear và mirror padding. Rất nhiều ảnh bị lộn ngược hoặc xoay ngang, kể cả trong valid và test. Dùng nguyên vẹn thì model sẽ học tư thế lộn ngược, còn phép đo test lại chấm trên ảnh vô nghĩa.
- **Phần tôi tự làm** (`src/prepare_public.py`, log ở `docs/curation-log.txt`):
  1. Đổi nhãn `good_posture` → `upright`, `bad_posture` → `slouch`. Bỏ lớp `Unlabeled`.
  2. **Rà tay toàn bộ 92 ảnh test và 182 ảnh val** bằng contact sheet. Loại 26 ảnh test và 33 ảnh val bị xoay, lật hoặc méo. Sửa 1 nhãn test từ good thành slouch (chống cằm, thân đổ về trước). Danh sách loại và sửa có kèm lý do ở `dataset_review.csv`, script đọc file này nên chạy lại ra cùng kết quả.
  3. Val và test chỉ giữ **1 ảnh cho mỗi ảnh gốc** (gom theo tên file gốc trước `.rf.`), để ba bản augment của cùng một ảnh không làm phồng số liệu.
  4. **Sửa hướng ảnh train:** train một model nhỏ phân loại góc xoay (MobileNetV3-Small, 4 lớp 0/90/180/270°) theo kiểu tự giám sát. Model này chỉ học trên ảnh val đã lọc, tự xoay ảnh để tạo nhãn góc, không dùng nhãn tư thế và không dùng ảnh test. Sau đó xoay ngược từng ảnh train về đúng chiều. Kết quả: 3,177 ảnh đã đúng chiều, 686 xoay 90°, 941 xoay 180°, 689 xoay 270°. Loại 420 ảnh mà model hướng có độ tin cậy dưới 0.8. Rà ngẫu nhiên 48 ảnh sau khi sửa: khoảng 42 ảnh đúng chiều, vẫn còn vài ảnh lộn ngược hoặc méo, coi là nhiễu còn sót.
  5. Train giữ 1 bản cho mỗi ảnh gốc (bản có độ tin cậy về hướng cao nhất), còn 657 ảnh.
  6. Loại 33 ảnh train gần trùng với val hoặc test (dHash, khoảng cách Hamming ≤ 6) để chống rò rỉ.
- **Số lượng cuối:** train 624 (slouch 306 / upright 318), val 149 (72 / 77), test 66 (31 / 35).
- **Chia và chống rò rỉ:** giữ nguyên cách chia theo ảnh gốc của Roboflow. Đã kiểm tra không có tên ảnh gốc nào xuất hiện ở hai split. Sau đó lọc thêm ảnh gần trùng như bước 6. Hạn chế còn lại: cùng một người hoặc cùng một phòng có thể xuất hiện ở cả train và test, vì dataset không có metadata về người.
- **Riêng tư và license:** ảnh công khai theo CC BY 4.0, ghi nguồn ở trên. Thư mục `dataset/` không đưa lên Git; chạy lại script từ file ZIP để tái tạo.

## 3. Model và train
Bài toán phân loại ảnh 2 lớp. Tôi fine-tune `MobileNetV3-Small` pretrained ImageNet ở ảnh 224×224 (`src/train.py`). Lý do: máy chỉ có CPU (i7-1355U, không GPU rời), app cần chạy realtime trên laptop, và model nhỏ (6 MB) hợp với dataset vài trăm ảnh. Cấu hình: AdamW lr 1e-3, weight decay 1e-4, cosine schedule, batch 16, 15 epoch, CrossEntropy có trọng số lớp, seed 0. Augmentation: RandomResizedCrop (0.7–1.0), lật ngang, ColorJitter, xoay ±8°. Không lật dọc và không xoay mạnh, vì chính lỗi augment đó của bản gốc đã phá dữ liệu. Checkpoint được chọn theo macro-F1 trên val: tốt nhất ở epoch 10, val macro-F1 = 0.953. Train trên laptop CPU, khoảng 9 phút. Log từng epoch ở `docs/train-log.csv`. Weights ở `models/final.pt`.

## 4. Đo trung thực
Ngưỡng `P(slouch)` được chọn **chỉ trên val** (`src/evaluate.py --split val`), theo quy tắc đặt trước: ngưỡng có precision cao nhất mà vẫn giữ recall slouch ≥ 0.85. Kết quả là 0.90 (val: precision 0.959, recall 0.986), lưu ở `models/conf.txt`, bảng quét ngưỡng ở `docs/val-threshold.txt`. Sau đó tôi chạy test **một lần** với model và ngưỡng đã chốt. Toàn bộ đầu ra ở `docs/test-metrics.txt`.

Kết quả test: Recall = 0.9032 (lớp slouch, 66 ảnh test, ngưỡng 0.90)

- Precision slouch = 1.0000, Accuracy = 0.9545, macro-F1 = 0.954. Độ trễ khoảng 48 ms/ảnh trên CPU.
- Ma trận nhầm lẫn: slouch → slouch 28, slouch → upright 3, upright → upright 35, upright → slouch 0.
- Cả hai tiêu chí ở mục 1 (recall ≥ 0.85, precision ≥ 0.85) đều đạt.

Test có **3 lỗi**, cả ba đều là slouch bị đoán thành upright. Ảnh lỗi ở `docs/errors/`:

1. ![err01](docs/errors/err01_slouch_as_upright.jpg)
   Cô gái chống cằm, thân hơi đổ về bàn. Đây là ảnh tôi đã **sửa nhãn** từ good thành slouch khi rà test. Model tin chắc là upright (P = 1.00) vì lưng và cổ gần thẳng, chỉ có tay chống cằm. Lỗi này cho thấy ranh giới giữa hai lớp mơ hồ, và nhãn gốc của Roboflow cũng coi kiểu ngồi này là good.
2. ![err02](docs/errors/err02_slouch_as_upright.jpg)
   Ảnh bị cắt mất phần đầu, người hơi ngả ra sau, tay chống cằm. Thiếu vùng đầu và cổ, là tín hiệu chính để nhận ra cúi hoặc gù, nên model đoán upright (P(upright) = 0.82). Model dựa nhiều vào tư thế đầu–cổ.
3. ![err03](docs/errors/err03_slouch_as_upright.jpg)
   Người đàn ông ngồi khom, ảnh đã tách nền và không có ghế. Model cho P(slouch) = 0.83, đúng hướng nhưng thấp hơn ngưỡng 0.90 nên bị tính là upright. Đây là cái giá của ngưỡng cao để giữ precision: với ngưỡng 0.5 thì ảnh này đúng, nhưng ngưỡng phải chọn trên val chứ không được chỉnh theo test.

**Giới hạn của phép đo:** test chỉ có 66 ảnh, nên mỗi lỗi làm recall thay đổi khoảng 3 điểm phần trăm. Ảnh test là ảnh chụp ngang của dataset công khai, không phải góc chính diện của webcam laptop. Vì vậy con số này **chưa** phản ánh độ chính xác khi chạy webcam thật. Người và phòng có thể trùng giữa các split. Ngưỡng 0.90 nằm ở mép trên của dải quét (0.10–0.90), nên ngưỡng tối ưu thật có thể còn cao hơn.

## 5. App
`python -m src.app` mở webcam (hoặc file video qua `--source`) và gọi model trên từng frame. Xác suất được đưa vào `PostureAlertEngine` (`src/posture_logic.py`):
- áp ngưỡng slouch chọn trên val (`models/conf.txt`);
- chỉ **bật cảnh báo sau 4 frame slouch liên tiếp** và **tắt sau 3 frame không slouch**, để không nhấp nháy;
- khi bật cảnh báo thì viền đỏ khung hình, hiện "SIT UP STRAIGHT!", phát tiếng bíp (Windows) và in lời khuyên tiếng Việt kèm tỷ lệ ngồi đúng của phiên;
- luôn hiển thị P(slouch), ngưỡng, chuỗi frame slouch hiện tại, % thời gian ngồi đúng và FPS;
- làm mờ vùng mặt trước khi hiển thị hoặc ghi video (`--record`).

Demo (`src/make_demo.py`): phát 15 ảnh test như một luồng video, mỗi ảnh giữ 3 frame, xen kẽ các khối upright và slouch, đi qua đúng predictor và engine của app. Trong video, cảnh báo bật ở frame thứ 4 của khối slouch và tắt sau 3 frame upright.

Demo: docs/demo.gif (bản video: docs/demo.mp4)

## 6. Thử nghiệm thêm (tuỳ chọn)
Không chạy thêm thí nghiệm so sánh. Phần bổ sung chính là quy trình sửa dataset ở mục 2: model nhận diện hướng ảnh và rà tay val/test.

## 7. Hạn chế và bước tiếp
- **Lệch miền:** dữ liệu là ảnh chụp ngang toàn thân, trong khi webcam laptop nhìn chính diện nửa người. App chạy webcam thật sẽ kém hơn số trên test. Đây là rủi ro lớn nhất.
- Không có lớp "rời ghế" hoặc "không có người": khi bàn trống, app vẫn phải chọn giữa upright và slouch.
- Train còn sót một ít ảnh lộn ngược hoặc méo, vì model nhận diện hướng không hoàn hảo.
- Nhãn good/bad của dataset gốc có chỗ mơ hồ, ví dụ chống cằm hay ngả lưng nhẹ.
- Nếu có thêm một tuần: thu ảnh webcam chính diện từ nhiều người làm tập test thứ hai, đúng miền triển khai. Thử pose keypoint (tai–vai–hông) để đo góc cổ, thay vì phân loại cả ảnh. So sánh có/không sửa hướng ảnh train trên cùng val/test. Mở rộng dải quét ngưỡng lên trên 0.90.

## 8. Cách chạy lại
Từ gốc repo, Python 3.11, chỉ cần CPU. Tải ZIP **Folder Structure** của dataset ở link trong mục 2 (cần tài khoản Roboflow miễn phí), đặt ở đâu cũng được rồi truyền đường dẫn vào `--zip`.

```powershell
uv venv --seed "$env:TEMP\ai20k-day18"
$Py = "$env:TEMP\ai20k-day18\Scripts\python.exe"
uv pip install --python $Py torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python $Py -r requirements.txt

& $Py -m src.prepare_public --zip "Sitting Posture Classification.v1-1.folder.zip"   # -> dataset/, docs/curation-log.txt
& $Py -m src.train --epochs 15                  # -> models/final.pt, docs/train-log.csv
& $Py -m src.evaluate --split val               # -> models/conf.txt, docs/val-threshold.txt
& $Py -m src.evaluate --split test              # -> docs/test-metrics.txt, docs/errors/
& $Py -m src.make_demo                          # -> docs/demo.gif, docs/demo.mp4
& $Py -m src.app                                # webcam, nhấn q để thoát
```

Weights đã train có sẵn ở `models/final.pt`, ngưỡng ở `models/conf.txt`. Chỉ muốn chạy app thì cài thư viện rồi chạy dòng cuối.

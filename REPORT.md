# SafeSite PPE Guard — Hệ thống giám sát an toàn đồ bảo hộ công trường

## 1. Ý tưởng

**SafeSite PPE Guard** là ứng dụng thị giác máy tính hỗ trợ **kỹ sư an toàn lao động (HSE) và quản lý công trường / kho bãi** tự động kiểm tra việc tuân thủ đồ bảo hộ cá nhân (PPE) qua ảnh chụp hoặc video camera giám sát. Thay vì chỉ vẽ khung bao (bounding box), hệ thống tự động phân tách nhóm đồ bảo hộ đạt chuẩn (`helmet`, `vest`, `gloves`, `boots`, `goggles`) và nhóm vi phạm (`no_helmet`, `no_vest`, `no_goggle`, `no_gloves`, `no_boots`), tính **Điểm tuân thủ an toàn (0–100%)**, bật mức cảnh báo (`AN TOÀN` / `CẢNH BÁO` / `NGUY HIỂM`), đưa ra khuyến nghị xử lý và xuất báo cáo kiểm tra dạng CSV.

**Mục tiêu chất lượng trên tập test chưa từng thấy:** Vì đây là bài toán an toàn lao động (bỏ sót người thiếu bảo hộ nguy hiểm hơn báo nhầm), app được coi là dùng được khi đạt **mAP50 ≥ 0.70** trên toàn bộ 12 lớp và **Image-level Violation Recall ≥ 0.90** (phát hiện được tối thiểu 90% khung hình có vi phạm để bật cảnh báo kịp thời).

## 2. Dữ liệu (data card)

- **Nguồn & License:** Sử dụng bộ dữ liệu công khai **Ultralytics Construction-PPE** ([docs.ultralytics.com/datasets/detect/construction-ppe](https://docs.ultralytics.com/datasets/detect/construction-ppe/)), phân phối theo giấy phép **AGPL-3.0**. Toàn bộ ảnh và nhãn được tải tự động qua pipeline `src/prepare_data.py`; không tự chụp thêm ảnh mới trong khuôn khổ 2 giờ trên lớp (đã ghi rõ nguồn trung thực theo hướng dẫn của Coach).
- **Quy mô & Lớp nhãn:** Tổng cộng **1,000 ảnh** với **14,863 bounding boxes** (không có ảnh rỗng) thuộc **12 lớp**: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `forklift`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `no_vest`. Thống kê chi tiết từng lớp được lưu tự động tại `docs/dataset-summary.json`.
- **Cách chia `train / val / test` và chống rò rỉ dữ liệu:** Bộ gốc của Ultralytics chỉ có 2 tập `train` (800 ảnh) và `val` (200 ảnh). Script `src/prepare_data.py` giữ nguyên tập `train` gốc (800 ảnh, 11,902 boxes) và **chia tập `val` gốc theo nhóm tiền tố nguồn (`source_group_key`, `seed=42`)** trước khi train để các ảnh cùng chuỗi/buổi chụp không bị tách sang cả `val` và `test`. Kết quả thu được:
  - `train`: **800 ảnh** (11,902 boxes) — chỉ dùng để học tham số.
  - `val`: **37 ảnh** (778 boxes) — dùng để chọn mô hình tốt nhất và quét ngưỡng `conf`.
  - `test`: **163 ảnh** (2,183 boxes) — giữ tách riêng hoàn toàn cho tới lượt đánh giá cuối cùng.
- **Riêng tư:** Toàn bộ dữ liệu đến từ tập chuẩn công khai của Ultralytics, không thu thập ảnh cá nhân mới của người lạ.

## 3. Model và train

- **Bài toán & Mô hình:** Object Detection 12 lớp, fine-tune từ trọng số pretrained COCO của **Ultralytics YOLO11s (`yolo11s.pt`)**. Chọn `yolo11s` thay vì các mô hình nặng hơn vì dung lượng checkpoint chỉ **18.3 MB** (chạy mượt thời gian thực và lưu trực tiếp trong repo dưới giới hạn 50 MB), nhưng có độ chính xác cao hơn bản `yolo11n` đối với các vật thể nhỏ như găng tay, kính và mũ bảo hộ ở xa.
- **Cấu hình train:** `epochs=50`, `imgsz=640`, `batch=16`, `seed=42`, augmentation mặc định của Ultralytics (mosaic, flip, HSV).
- **Môi trường & Thời gian:** Train trên **Google Colab (GPU NVIDIA T4)** thông qua notebook `notebooks/train_colab_t4.ipynb`. Tổng thời gian train cho 50 epochs của mô hình được chốt là **1,156.7 giây (~19.3 phút)**; đạt đỉnh trên tập `val` tại epoch 38 với `mAP50 = 0.6575`, `mAP50-95 = 0.3989`, `Precision = 0.8600`, `Recall = 0.5889`.
- **Chọn ngưỡng trên `val`:** Dùng `src/tune_threshold.py` quét ngưỡng `conf` từ `0.15` đến `0.70` (bước `0.05`) chỉ trên tập `val`, tối ưu **F2-score** cho nhóm lớp vi phạm an toàn (ưu tiên Recall gấp đôi Precision). Ngưỡng chốt là **`conf = 0.20`** (đạt `Violation F2 = 0.5049`, `All F1 = 0.6866` trên `val`), lưu tại `models/conf.txt` và bảng quét đầy đủ tại `docs/val-threshold-sweep.csv`.
- **Log & Trọng số:** Log train lưu tại `docs/train-log.csv`; trọng số chốt lưu tại `models/final.pt`.

## 4. Đo trung thực

Đánh giá **1 lần duy nhất** trên tập `test` tách riêng (**163 ảnh**, chưa từng dùng trong quá trình train hay chọn ngưỡng) bằng `src/evaluate_test.py` với `models/final.pt` và ngưỡng đã chốt `conf = 0.20` (`models/conf.txt`). Toàn bộ log đo lưu tại `docs/test-metrics.txt`.

Kết quả test: mAP50 = 0.7863

| Chỉ số trên tập test (163 ảnh, `conf = 0.20`) | Giá trị | Ghi chú |
|---|---:|---|
| **mAP50 (All 12 classes)** | **0.7863** | Vượt mục tiêu ≥ 0.70 |
| mAP50-95 (All 12 classes) | 0.5964 | Đo chuẩn Ultralytics `split="test"` |
| Precision / Recall (All, YOLO val) | 0.8886 / 0.7757 | Toàn bộ 12 lớp |
| Violation Precision / Recall (@IoU=0.50) | 0.7327 / 0.7504 | Nhóm lỗi `no_*` (TP=433, FP=158, FN=144, F2=0.7468) |
| **Image-level Violation Recall** | **0.9627** | Cảnh báo đúng **129/134** ảnh có vi phạm (bỏ sót 5 ảnh) |
| **Image-level Violation Precision** | **0.9847** | Chỉ báo nhầm **2** ảnh trong số 29 ảnh an toàn |

### Phân tích 3 lỗi thật trên tập test

1. **Lỗi 1 — Cảnh đông người & che khuất vật thể nhỏ (`ultralytics-ppe-nov2026-022.jpg`):**
   Mô hình bỏ sót 4 trường hợp `no_goggle` và 3 trường hợp `no_gloves`, đồng thời phát sinh một số box trùng lặp (`no_helmet`, `no_vest`) ở cụm công nhân đứng chồng lên nhau phía sau và nhận nhầm `goggles (0.35)` ở góc phải. Nguyên nhân là vùng kính/găng tay rất nhỏ ở `imgsz=640`, người đứng che khuất nhau và ngưỡng thấp `0.20` làm tăng nhẹ báo nhầm ở vùng dày đặc.

   ![Lỗi 1: Đông người và vật thể nhỏ bị che khuất](docs/errors/error_1.jpg)

2. **Lỗi 2 — Camera góc cao từ xa và khung cabin che khuất (`source-c2db5b6bf60550cfcd7f562460c9e273.jpg`):**
   Trong khung cảnh kho bãi quay từ trên cao, mô hình bỏ sót `no_helmet`, `no_vest` của tài xế ngồi trong khung sắt xe nâng (`forklift`) và một số chi tiết nhỏ (`no_gloves`, `no_boots`) của công nhân ở xa; hai công nhân ở góc trên phải bị nhận nhầm sang `helmet`. Nguyên nhân là đối tượng ở xa chỉ chiếm vài pixel và khung bảo vệ của xe nâng che khuất một phần thân người.

   ![Lỗi 2: Góc camera từ trên cao và khung xe nâng che khuất](docs/errors/error_3.jpg)

3. **Lỗi 3 — Ngược sáng cửa kho & nhầm màu áo thường với áo phản quang (`source-56088ecf75821c1b93f4015a2bc0a071.jpg`):**
   Công nhân đứng ở cửa kho phía trên bên trái thực tế đội mũ bảo hộ (`helmet`) nhưng bị nhận nhầm thành `no_helmet (0.21)` do ngược sáng mạnh từ cửa mở; toàn bộ `no_gloves` bị bỏ sót và một công nhân mặc áo sáng màu ở giữa-phải bị nhận nhầm thành `vest (0.39)`. Nguyên nhân là thiếu tương phản ở vùng ngược sáng và áo thường màu sáng dễ giống áo phản quang.

   ![Lỗi 3: Ngược sáng cửa kho và nhầm áo sáng màu với áo phản quang](docs/errors/error_5.jpg)

**Giới hạn của phép đo:** Tập `val` sau khi tách theo nhóm nguồn chỉ có 37 ảnh nên ước lượng ngưỡng tối ưu có thể còn dao động nhẹ; tập `test` lấy từ cùng nguồn Ultralytics Construction-PPE nên chưa đánh giá được độ suy giảm khi chuyển sang camera công trường thực tế tại Việt Nam (ánh sáng ban đêm, mưa, mũ/áo đặc thù địa phương).

## 5. App

Ứng dụng web **SafeSite PPE Guard** được viết bằng Streamlit (`src/app.py`) kết hợp module nghiệp vụ an toàn (`src/ppe_logic.py`):
- **Tính điểm tuân thủ an toàn (0–100%) có trọng số:** Gán trọng số nặng hơn cho các lỗi nguy hiểm cao (`no_helmet` trọng số 2.0, `no_vest` trọng số 1.5, các lỗi khác 1.0–1.2) để phân loại khung hình thành **AN TOÀN**, **CẢNH BÁO**, hoặc **NGUY HIỂM** kèm danh sách khuyến nghị xử lý bằng tiếng Việt.
- **Kiểm tra hàng loạt & xuất báo cáo:** Cho phép tải nhiều ảnh cùng lúc, hiển thị bảng tổng hợp mức độ tuân thủ từng khu vực và tải báo cáo dạng CSV (`ppe_safety_audit.csv`).
- **Giám sát video chống chớp nháy (Temporal Debounce):** Class `TemporalAlertFilter` chỉ kích hoạt cảnh báo đỏ khi vi phạm xuất hiện liên tiếp ít nhất `N` frame (mặc định `N=5`, chỉnh được trên thanh bên), tránh tình trạng còi báo kêu liên tục do nhiễu 1–2 frame đơn lẻ.

Demo: `docs/demo/demo_1.jpg`, `docs/demo/demo_2.jpg`, `docs/demo/demo_3.jpg`

![Demo 1 - Cảnh báo vi phạm trên công trường](docs/demo/demo_1.jpg)

## 6. Thử nghiệm thêm (tuỳ chọn)

Trong `notebooks/train_colab_t4.ipynb`, đã thực hiện thí nghiệm so sánh công bằng giữa hai kiến trúc **`yolo11n`** và **`yolo11s`** trên cùng tập `train` (800 ảnh), cùng cấu hình (`epochs=50`, `imgsz=640`, `batch=16`, `seed=42`) và so sánh trên cùng tập `val` (37 ảnh) trước khi đụng tập `test`. Kết quả trên `val` cho thấy `yolo11s` đạt đỉnh `mAP50 = 0.6575` cao hơn bản `yolo11n`, nên `yolo11s` được chốt làm `models/final.pt` để đem đi quét ngưỡng và đo 1 lần duy nhất trên `test`.

## 7. Hạn chế và bước tiếp

- **Nơi app dễ hỏng ngoài đời thực:** Camera CCTV lắp quá cao khiến vùng găng tay, kính bảo hộ và giày quá nhỏ; điều kiện ngược sáng mạnh ở cửa kho/ngoài trời hoặc ánh sáng yếu ban đêm; công nhân mặc áo phông màu vàng/xanh lá sáng dễ bị nhầm với áo phản quang (`vest`).
- **Nếu có thêm một tuần:** (1) Tự thu thập và gán nhãn thêm ~200 ảnh từ camera công trường/xưởng thực tế tại Việt Nam làm tập mở rộng và tập test ngoài miền (out-of-domain); (2) Thử tăng độ phân giải suy luận lên `imgsz=800` hoặc dùng kỹ thuật cắt lát SAHI cho góc camera rộng từ trên cao; (3) Kết hợp tracking (ByteTrack) để gán lỗi vi phạm trực tiếp theo từng ID công nhân thay vì chỉ đếm tổng box trên khung hình.

## 8. Cách chạy lại

Tất cả các lệnh bên dưới chạy từ **thư mục gốc của repo** (Python 3.10+):

```powershell
# 1. Cài đặt thư viện (nên tạo venv ở đường dẫn ngắn trên Windows, ví dụ $env:TEMP\ai20k-day18)
pip install -r requirements.txt

# 2. Tải dataset Construction-PPE và tạo split train/val/test cố định (seed=42)
python src/prepare_data.py --seed 42

# 3. Train mô hình (hoặc chạy trọn gói trên Google Colab GPU T4 bằng notebooks/train_colab_t4.ipynb)
yolo detect train model=yolo11s.pt data=data/ppe_data.yaml epochs=50 imgsz=640 batch=16 seed=42

# 4. Quét ngưỡng confidence trên tập val (xuất models/conf.txt và docs/val-threshold-sweep.csv)
python src/tune_threshold.py --weights models/final.pt --data data/ppe_data.yaml

# 5. Đo 1 lần trên tập test (xuất docs/test-metrics.txt và ảnh lỗi tại docs/errors/)
python src/evaluate_test.py --weights models/final.pt --conf-file models/conf.txt --data data/ppe_data.yaml

# 6. Chạy ứng dụng Web Streamlit (dùng sẵn models/final.pt và models/conf.txt đã lưu trong repo)
streamlit run src/app.py

# 7. Hoặc chạy nhanh CLI tạo ảnh demo vào docs/demo/
python src/run_demo.py --weights models/final.pt --conf-file models/conf.txt --data data/ppe_data.yaml --limit 3
```

**Đường dẫn chính trong repo:**
- Trọng số đã chốt: `models/final.pt` (18.3 MB)
- Ngưỡng đã chốt trên `val`: `models/conf.txt` (`0.20`)
- Log train & đo test: `docs/train-log.csv`, `docs/val-threshold-sweep.csv`, `docs/test-metrics.txt`
- Ảnh lỗi & ảnh demo: `docs/errors/`, `docs/demo/`

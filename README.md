# Phân Loại Rác Thải — nhận diện bằng YOLO

**Đề tài:** Nghiên cứu và xây dựng mô hình phát hiện, phân đoạn và phân loại rác thải thông minh dựa trên học sâu.

**Môn:** Học máy · **Mô hình mặc định:** YOLO11n · **Ứng dụng:** web FastAPI (webcam, ảnh, video)

> **Phạm vi thực hiện.** Hệ thống hiện thực hóa bài toán **phát hiện đối tượng (object detection)**
> kết hợp **phân loại** 5 nhóm rác: mỗi vật thể được khoanh bằng hộp giới hạn (bounding box) và gán nhãn lớp.
> Mô hình phân đoạn có giám sát chưa được huấn luyện vì dữ liệu chỉ có nhãn hộp. Thay vào đó,
> `src/segment.py` tạo mặt nạ bán tự động từ hộp YOLO bằng GrabCut (`python -m src.segment`);
> mặt nạ chưa có nhãn chuẩn để đo IoU nên chỉ dùng để minh họa. Xem thêm mục
> [Hạn chế và hướng phát triển](#7-hạn-chế-và-hướng-phát-triển).

---

## Mục lục

1. [Giới thiệu bài toán](#1-giới-thiệu-bài-toán)
2. [Tập dữ liệu](#2-tập-dữ-liệu)
3. [Phương pháp](#3-phương-pháp)
4. [Cấu hình huấn luyện](#4-cấu-hình-huấn-luyện)
5. [Kết quả thực nghiệm](#5-kết-quả-thực-nghiệm)
6. [Ứng dụng web](#6-ứng-dụng-web)
7. [Hạn chế và hướng phát triển](#7-hạn-chế-và-hướng-phát-triển)
8. [Cấu trúc thư mục](#8-cấu-trúc-thư-mục)
9. [Hướng dẫn cài đặt và chạy](#9-hướng-dẫn-cài-đặt-và-chạy)
10. [Tái lập thực nghiệm](#10-tái-lập-thực-nghiệm)
11. [Tài liệu tham khảo](#11-tài-liệu-tham-khảo)

---

## 1. Giới thiệu bài toán

Phân loại rác tại nguồn là bước quan trọng để tái chế, nhưng phụ thuộc nhiều vào ý thức và kiến thức của người dùng.
Đề tài xây dựng hệ thống dùng học sâu để **tự động tìm vị trí và nhận biết loại rác** trong ảnh, video hoặc luồng webcam.

- **Đầu vào:** ảnh, video hoặc khung hình webcam.
- **Đầu ra:** danh sách vật thể gồm hộp giới hạn, nhãn lớp và độ tin cậy.
- **5 lớp:** `BIODEGRADABLE` (rác hữu cơ/dễ phân hủy), `GLASS` (thủy tinh), `METAL` (kim loại), `PAPER` (giấy), `PLASTIC` (nhựa).

Mục tiêu của đề tài:

1. Xây dựng và chuẩn hóa tập dữ liệu phát hiện rác thải 5 lớp.
2. Huấn luyện và so sánh ba mô hình YOLO gọn nhẹ (YOLO11n, YOLOv5nu, YOLOv8n) trên cùng tập kiểm tra.
3. Đóng gói mô hình thành ứng dụng web dùng được trên webcam, ảnh và video.

## 2. Tập dữ liệu

Dữ liệu được gán nhãn và quản lý trên Roboflow (định dạng YOLO), dataset `PhanLoaiRac_5Class`, phiên bản 5, giấy phép CC BY 4.0.

| Tập | Số ảnh |
|---|---|
| Train | 6 678 |
| Validation | 1 919 |
| Test | 954 |
| **Tổng** | **9 551** |

Số đối tượng được gán nhãn theo lớp (theo `project.yaml`):

| Lớp | Số đối tượng |
|---|---|
| BIODEGRADABLE | 7 843 |
| GLASS | 7 614 |
| PAPER | 6 803 |
| PLASTIC | 5 763 |
| METAL | 5 736 |
| **Tổng** | **33 759** |

Phân bố lớp tương đối cân bằng (lớp nhiều nhất gấp khoảng 1,4 lần lớp ít nhất), nên không cần xử lý mất cân bằng riêng.
Tập Test gồm 954 ảnh với 3 226 đối tượng, dùng chung cho cả ba mô hình.

![Mẫu dữ liệu](results/figures/dataset_sample.png)

Thống kê nhãn của lần huấn luyện YOLO11n (phân bố lớp và kích thước hộp):

![Phân bố nhãn](results/figures/PhanLoaiRac_5Class_v2/labels.jpg)

> Dữ liệu không được đưa lên Git do dung lượng. Tải bằng `src/utils/download_roboflow.py` (xem mục 10).

## 3. Phương pháp

Dùng họ mô hình **YOLO** (You Only Look Once) của thư viện Ultralytics: phát hiện một giai đoạn,
dự đoán đồng thời hộp giới hạn và lớp trong một lần lan truyền xuôi, phù hợp xử lý thời gian thực.

Ba kiến trúc bản nhỏ nhất (nano) được chọn để chạy được trên CPU và thiết bị cấu hình thấp:

| Mô hình | Ghi chú |
|---|---|
| **YOLO11n** | Mô hình mặc định của ứng dụng, khởi tạo từ `yolo11n.pt` |
| **YOLOv5nu** | Biến thể YOLOv5 của Ultralytics (đầu dự đoán không neo), khởi tạo từ `yolov5nu.pt` |
| **YOLOv8n** | Khởi tạo từ `yolov8n.pt` |

Cả ba dùng **học chuyển giao (transfer learning)**: bắt đầu từ trọng số tiền huấn luyện rồi tinh chỉnh (fine-tune) trên tập rác thải 5 lớp.

**Quy trình:** gán nhãn (Roboflow) → kiểm tra nhãn (`src/utils/check_labels.py`) → huấn luyện (`src/train.py`)
→ đánh giá trên Test (`src/evaluate.py`, `src/benchmark.py`) → triển khai web (`app/server.py`).

**Chỉ số đánh giá:**

- **Precision:** trong các dự đoán, tỷ lệ đúng.
- **Recall:** trong các vật thể thật, tỷ lệ được phát hiện.
- **mAP@0.5:** độ chính xác trung bình, hộp đúng khi IoU ≥ 0,5.
- **mAP@0.5:0.95:** trung bình mAP trên các ngưỡng IoU từ 0,5 đến 0,95 (khắt khe hơn, chỉ số chính để so sánh).

## 4. Cấu hình huấn luyện

Cả ba mô hình dùng cùng siêu tham số (nguồn: `project.yaml`, `args.yaml` của từng lần chạy):

| Tham số | Giá trị |
|---|---|
| Số epoch | 50 |
| Kích thước ảnh | 640 × 640 |
| Batch size | 4 |
| Optimizer | `auto` (Ultralytics tự chọn) |
| Learning rate ban đầu (`lr0`) | 0,01 |
| Tiền huấn luyện | Có (`pretrained: true`) |
| Độ chính xác hỗn hợp (AMP) | Bật |
| `close_mosaic` | 10 epoch cuối tắt augmentation mosaic |
| Seed | 0 (`deterministic: true`) |
| Phần cứng huấn luyện YOLO11n | NVIDIA GeForce RTX 3050 |

Tăng cường dữ liệu dùng cấu hình mặc định của Ultralytics trong lúc huấn luyện: mosaic = 1,0, lật ngang xác suất 0,5,
dịch chuyển 0,1, co giãn 0,5, biến đổi màu HSV (H = 0,015, S = 0,7, V = 0,4).

## 5. Kết quả thực nghiệm

### 5.1. So sánh ba mô hình trên tập Test

Cùng 954 ảnh Test, PyTorch FP32 trên CPU, `imgsz=640`, `batch=1`, `conf=0.001`, `iou=0.7`, `max_det=300`, không augmentation.
Số liệu lấy từ `experiments/*/test/test_metrics.json` (benchmark ID `20261115T033255Z_b1682b70`).

| Mô hình | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Tham số | Dung lượng (MB) | Suy luận (ms/ảnh, CPU) |
|---|---|---|---|---|---|---|---|
| **YOLO11n** | **0.812** | **0.656** | **0.755** | **0.581** | 2.61M | 5.25 | 77.1 |
| YOLOv5nu | 0.799 | 0.654 | 0.751 | 0.567 | 2.64M | 5.27 | **56.1** |
| YOLOv8n | 0.810 | 0.648 | 0.749 | 0.578 | 3.14M | 6.21 | 62.0 |

**Nhận xét:**

- YOLO11n đạt mAP@0.5:0.95 cao nhất (0,581) với số tham số ít nhất (2,61 triệu), nên được chọn làm mô hình mặc định.
- Chênh lệch giữa ba mô hình nhỏ (mAP@0.5:0.95 chênh tối đa khoảng 0,014). Mỗi mô hình chỉ huấn luyện một lần (seed 0), chưa lặp nhiều lần nên chưa đủ cơ sở kết luận khác biệt có ý nghĩa thống kê.
- YOLOv5nu suy luận nhanh nhất trên CPU (56,1 ms/ảnh) nhưng độ chính xác thấp hơn một chút.
- Tốc độ chỉ là kết quả một lần đo trên một máy CPU, mang tính tham khảo.

### 5.2. Kết quả trên tập Validation

Epoch có mAP@0.5:0.95 cao nhất trong `results.csv` của từng lần huấn luyện:

| Mô hình | Epoch tốt nhất | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| YOLO11n | 47 / 50 | 0.806 | 0.644 | 0.740 | 0.558 |
| YOLOv5nu | 50 / 50 | 0.793 | 0.631 | 0.724 | 0.534 |
| YOLOv8n | 47 / 50 | 0.808 | 0.629 | 0.729 | 0.548 |

Chỉ số Test cao hơn Validation một chút ở cả ba mô hình, không có dấu hiệu quá khớp rõ rệt.
YOLOv5nu đạt tốt nhất ở epoch cuối (50/50), cho thấy mô hình này có thể còn cải thiện nếu huấn luyện thêm.

### 5.3. Kết quả theo từng lớp (YOLO11n, tập Test)

| Lớp | Số đối tượng (Test) | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| BIODEGRADABLE | 776 | 0.852 | 0.625 | 0.750 | 0.562 |
| GLASS | 596 | 0.832 | 0.750 | 0.837 | 0.663 |
| METAL | 507 | 0.804 | 0.712 | 0.784 | 0.612 |
| PAPER | 755 | 0.840 | 0.599 | 0.714 | 0.584 |
| PLASTIC | 592 | 0.733 | 0.593 | 0.688 | 0.486 |

So sánh mAP@0.5:0.95 theo lớp giữa ba mô hình:

| Lớp | YOLO11n | YOLOv5nu | YOLOv8n |
|---|---|---|---|
| BIODEGRADABLE | 0.562 | 0.552 | 0.568 |
| GLASS | 0.663 | 0.650 | 0.665 |
| METAL | 0.612 | 0.600 | 0.607 |
| PAPER | 0.584 | 0.560 | 0.582 |
| PLASTIC | 0.486 | 0.472 | 0.470 |

**Nhận xét:**

- `GLASS` nhận diện tốt nhất (mAP@0.5 = 0,837), `PLASTIC` kém nhất (mAP@0.5 = 0,688, precision 0,733).
- Thứ tự khó/dễ giữa các lớp nhất quán ở cả ba mô hình, cho thấy nguyên nhân nằm ở dữ liệu (nhựa có hình dạng, màu sắc và độ trong suốt rất đa dạng, dễ nhầm với thủy tinh và các vật khác) hơn là ở kiến trúc.
- Recall (0,656 tổng thể) thấp hơn Precision (0,812): mô hình thận trọng, bỏ sót một phần vật thể thay vì dự đoán thừa.

### 5.4. Đồ thị huấn luyện và ma trận nhầm lẫn (YOLO11n)

Quá trình huấn luyện (loss, Precision, Recall, mAP theo epoch):

![Đồ thị huấn luyện](results/figures/PhanLoaiRac_5Class_v2/results.png)

Ma trận nhầm lẫn chuẩn hóa:

![Ma trận nhầm lẫn](results/figures/PhanLoaiRac_5Class_v2/confusion_matrix_normalized.png)

Đường cong Precision–Recall:

![Đường cong PR](results/figures/PhanLoaiRac_5Class_v2/BoxPR_curve.png)

Đồ thị của YOLOv5nu và YOLOv8n nằm trong `experiments/<model>/train/` và `experiments/<model>/test/`.

## 6. Ứng dụng web

Backend FastAPI (`app/server.py`) nạp mô hình YOLO, giao diện HTML/CSS/JS nằm trong `app/templates` và `app/static`.

| Tab | Chức năng |
|---|---|
| **Webcam** | Nhận diện thời gian thực, hiển thị hộp, nhãn, độ tin cậy và biểu đồ tổng quan |
| **Ảnh** | Tải ảnh lên, nhận diện, xem từng đối tượng, tải ảnh đã chú thích |
| **Video** | Tải video lên, nhận diện theo từng khung hình, phát đồng bộ video gốc và video đã chú thích |
| **Thống kê** | Chỉ số Test/Validation và đồ thị của từng mô hình |
| **So sánh** | Bảng và biểu đồ mAP của ba mô hình, nhận diện cùng một ảnh bằng cả ba |

**Ngưỡng suy luận** (`project.yaml`, mục `inference`):

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `webcam_confidence` | 0.35 | Ngưỡng tin cậy tối thiểu khi chạy webcam |
| `candidate_confidence` | 0.25 | Ngưỡng tin cậy tối thiểu để một đối tượng xuất hiện khi nhận diện ảnh và video |
| `confirmed_confidence` | 0.50 | Từ ngưỡng này đối tượng được tính là "đã xác nhận"; thấp hơn thì vào nhóm "cần kiểm tra" |
| `iou` | 0.50 | Ngưỡng IoU cho NMS |
| `imgsz` / `video_imgsz` | 640 | Kích thước ảnh đầu vào |
| `video_inference_fps` | 15 | Số khung hình/giây khi suy luận video |
| `video_max_mb` | 100 | Dung lượng video tối đa |

**Kiểm tra và sửa nhãn trên ảnh:** rê chuột lên một dự đoán để xem vùng tương ứng, bấm **Gán nhãn** để chọn lại một trong 5 lớp
hoặc xác nhận nhãn hiện tại. Nhãn sửa được đánh dấu **thủ công**, và danh sách, biểu đồ, ảnh tải về cập nhật theo.
Thao tác này chỉ có hiệu lực trong kết quả đang mở, không ghi vào dataset và không huấn luyện lại mô hình.

Mỗi tab webcam, ảnh, video có ô **Mô hình nhận diện** để chọn YOLO11n, YOLOv5nu hoặc YOLOv8n (mặc định YOLO11n).

## 7. Hạn chế và hướng phát triển

**Hạn chế:**

1. **Chưa có phân đoạn.** Mô hình trả về hộp giới hạn, chưa có mặt nạ theo điểm ảnh như đề bài nêu.
2. **Lớp PLASTIC còn yếu** (mAP@0.5:0.95 = 0,486), và Recall tổng thể mới đạt 0,656, tức vẫn bỏ sót khoảng một phần ba vật thể.
3. **Mỗi mô hình huấn luyện một lần**, chưa lặp nhiều seed nên chưa đánh giá được độ dao động của kết quả.
4. **Chưa kiểm tra trùng lặp giữa các tập:** chưa có bước xác minh ảnh gần giống nhau không đồng thời nằm ở Train và Test; nếu có thì chỉ số Test sẽ lạc quan hơn thực tế.
5. **Chỉ có 5 lớp.** Các loại như pin, rác điện tử, rác y tế chưa được hỗ trợ.
6. **Tốc độ đo trên CPU một máy**, chưa đo trên GPU hoặc thiết bị nhúng.
7. Các checkpoint có lịch sử huấn luyện riêng, chưa chứng minh điều kiện và phần cứng huấn luyện hoàn toàn giống nhau.

**Hướng phát triển:**

1. Chuyển sang mô hình phân đoạn thể hiện (ví dụ `yolo11n-seg`) và gán nhãn lại bằng đa giác để đạt đúng yêu cầu "phân đoạn".
2. Bổ sung dữ liệu cho lớp PLASTIC và các cảnh nhiều vật chồng lấp, rà soát nhãn sai bằng `src/utils/check_labels.py`.
3. Huấn luyện nhiều seed, thử mô hình lớn hơn (small/medium) và so sánh sự đánh đổi giữa độ chính xác và tốc độ.
4. Xuất mô hình sang ONNX hoặc TensorRT để chạy nhanh hơn trên thiết bị biên.
5. Mở rộng số lớp và gắn hướng dẫn thùng rác tương ứng cho từng loại.

## 8. Cấu trúc thư mục

```text
app/                          # FastAPI, giao diện, ảnh mẫu
configs/models.yaml           # Registry tên, checkpoint gốc, đường dẫn từng mô hình
project.yaml                  # Mô hình mặc định, dataset, huấn luyện, suy luận, benchmark
project_config.py             # Đọc cấu hình và tra cứu mô hình dùng chung
src/
  train.py                    # Huấn luyện một mô hình, giữ run mới riêng
  inference.py                # Nhận diện bằng một mô hình
  evaluate.py                 # Đánh giá một mô hình trên Test
  evaluation.py               # Đánh giá chung, dấu vân tay dataset/checkpoint
  benchmark.py                # Đánh giá nhiều mô hình, xuất bảng JSON/CSV
  comparison.py               # Đọc lịch sử và kết quả cho web/notebook
  utils/                      # Tải và kiểm tra dataset
notebooks/                    # EDA và phân tích benchmark
tests/                        # Kiểm tra cấu hình, benchmark và API
results/figures/PhanLoaiRac_5Class_v2/   # Artifacts huấn luyện YOLO11n (kèm best.pt mặc định)
experiments/<model>/{train,test}/        # Artifacts huấn luyện và chỉ số Test của YOLOv5nu, YOLOv8n, YOLO11n
results/benchmarks/           # latest.json và từng lần benchmark có ID riêng
data/dataset/                 # train, valid, test, data.yaml (không lên Git)
```

Repo chỉ chứa trọng số `best.pt` của YOLO11n (mô hình mặc định). Trọng số YOLOv5nu và YOLOv8n không được đưa lên Git;
chỉ số của hai mô hình này vẫn có trong `experiments/` và `results/benchmarks/`.

## 9. Hướng dẫn cài đặt và chạy

Yêu cầu: Python 3.11 trở lên (đã chạy thử trên Python 3.14).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Mở `http://localhost:8000`, hoặc chạy `run.bat` trên Windows.

Mặc định chỉ có trọng số YOLO11n; chọn YOLOv5nu hoặc YOLOv8n trên giao diện cần có checkpoint tương ứng
trong `experiments/<model>/train/weights/best.pt` (huấn luyện lại theo mục 10).
Đổi mô hình mặc định bằng `project.default_model` trong `project.yaml` rồi khởi động lại server.

Kiểm thử:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 10. Tái lập thực nghiệm

**Tải dữ liệu** (cần khóa API Roboflow của riêng bạn, truyền qua tham số, không ghi vào mã hay đưa lên Git):

```powershell
.venv\Scripts\python.exe -m src.utils.download_roboflow --api-key <ROBOFLOW_API_KEY>
.venv\Scripts\python.exe -m src.utils.check_labels
```

**Huấn luyện:**

```powershell
.venv\Scripts\python.exe -m src.train --model yolo11n --device 0 --epochs 50
.venv\Scripts\python.exe -m src.train --model yolov5nu --device 0 --epochs 50
.venv\Scripts\python.exe -m src.train --model yolov8n --device 0 --epochs 50
```

Run mới lưu tại `results/train/`, không tự ghi đè trọng số đang phục vụ web.

**Đánh giá và so sánh:**

```powershell
.venv\Scripts\python.exe -m src.benchmark --device cpu --imgsz 640 --batch 1 --workers 0
.venv\Scripts\python.exe -m src.evaluate --model yolov5nu --device cpu
.venv\Scripts\python.exe -m src.inference --model yolo11n --source app/static/test6class/plastic.jpg
```

`src.benchmark` chạy tuần tự cả ba mô hình trên cùng 954 ảnh Test và chỉ công bố `results/benchmarks/latest.json`
khi tất cả thành công. CSV gồm Precision, Recall, mAP, ms suy luận/ảnh, số tham số và dung lượng trọng số;
JSON còn chứa chỉ số từng lớp, phiên bản thư viện, thiết bị, cấu hình và SHA256 của ảnh, nhãn, checkpoint.
Không chạy tác vụ nặng khác trong lúc đo tốc độ.

## 11. Tài liệu tham khảo

1. Redmon J., Divvala S., Girshick R., Farhadi A. *You Only Look Once: Unified, Real-Time Object Detection*. CVPR, 2016.
2. Jocher G., Qiu J. *Ultralytics YOLO11*. https://docs.ultralytics.com/models/yolo11/
3. Ultralytics. *YOLOv8* và *YOLOv5u*. https://docs.ultralytics.com/models/
4. Roboflow. *Roboflow Universe và công cụ gán nhãn dữ liệu*. https://roboflow.com
5. Lin T.-Y. et al. *Microsoft COCO: Common Objects in Context*. ECCV, 2014 (cách tính mAP).

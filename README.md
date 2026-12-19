# Phân Loại Rác Thải — nhận diện bằng YOLO

Web FastAPI nhận diện ảnh, video và webcam bằng **YOLO11n** mặc định.
Ba checkpoint đã train được quản lý chung để so sánh **YOLO11n, YOLOv5nu, YOLOv8n**
trên 5 lớp: BIODEGRADABLE, GLASS, METAL, PAPER, PLASTIC.

Model trong thư mục cũ `PhanLoaiRac_5Class_YOLOv5n` được train từ
`yolov5nu.pt` theo `args.yaml`. Đây là biến thể YOLOv5u của Ultralytics;
[tài liệu YOLOv5u](https://docs.ultralytics.com/models/yolov5/) giải thích khác biệt
và khả năng tương thích. Khi báo cáo, dùng tên YOLOv5nu cho checkpoint này.

## Cấu trúc thư mục

```text
app/                          # FastAPI, giao diện, ảnh mẫu
configs/models.yaml           # Registry tên, checkpoint gốc, đường dẫn từng model
project.yaml                  # Model mặc định, dataset, train/inference/benchmark
project_config.py             # Đọc cấu hình và tra cứu model dùng chung
src/
  train.py                    # Train một model, giữ run mới riêng
  inference.py                # Nhận diện bằng một model
  evaluate.py                 # Đánh giá một model trên Test
  evaluation.py               # Đánh giá chung, fingerprint dataset/checkpoint
  benchmark.py                # Đánh giá nhiều model, xuất bảng JSON/CSV
  comparison.py               # Đọc lịch sử và kết quả cho web/notebook
  utils/                      # Tải và kiểm tra dataset
results/figures/PhanLoaiRac_5Class_v2/  # Giữ nguyên train artifacts YOLO11n của Backup
experiments/
  yolo11n/test/               # Kết quả Test chuẩn hóa cho YOLO11n
  yolov5nu/{train,test}/       # Cùng cấu trúc
  yolov8n/{train,test}/        # Cùng cấu trúc
data/dataset/                 # train, valid, test, data.yaml (không lên Git)
results/
  benchmarks/                 # latest.json và từng lần benchmark có ID riêng
  train/                      # Run mới; không ghi đè checkpoint trong registry
  predictions/<model_id>/     # Kết quả chạy src.inference
  figures/                    # Hình EDA chung cho dataset
notebooks/                    # EDA và phân tích benchmark
tests/                        # Kiểm tra cấu hình, benchmark và API
```

YOLO11n tiếp tục dùng artifacts sẵn có trong `results/figures/PhanLoaiRac_5Class_v2/`.
Hai model đối chiếu và kết quả Test chung được bổ sung từ bản Deploy vào `experiments/`.
`args.yaml` gốc giữ đường dẫn/hyperparameters của máy đã train để truy xuất nguồn gốc.
Chỉ số Test cũ của YOLO11 vẫn ở `results/figures/PhanLoaiRac_5Class_v2/test_metrics.json` để tham khảo lịch sử;
kết quả mới ở `experiments/yolo11n/test/test_metrics.json` và được ưu tiên trên web.
`NHATKY.MD` là nhật ký lịch sử, có cả thực nghiệm model khác; xem registry và
báo cáo mới để biết ba checkpoint hiện tại.

## Chạy trên Windows

Sử dụng môi trường `.venv` hiện có hoặc tạo mới:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Mở `http://localhost:8000` hoặc chạy `run.bat`.
Tab **So Sánh 3 Mô Hình** có bảng Test/Validation, biểu đồ mAP và nhận diện cùng ảnh.
Tab **Thống Kê Mô Hình** cho chọn model để xem lịch sử và biểu đồ riêng.
Mỗi tab webcam, ảnh, video có ô **Mô hình nhận diện** để chọn YOLO11n, YOLOv5nu hoặc YOLOv8n.
Mặc định là YOLO11n. Video giữ cấu hình của Backup: `video_imgsz=640`,
`video_inference_fps=15`; có thể điều chỉnh trong `project.yaml`. Webcam đổi model trực tiếp; ảnh dùng model đã chọn khi nhấn **Phân Loại Ngay**.
Video giữ nguyên model trong suốt một job. Để thử model khác với cùng video, đổi model rồi nhấn **Chạy lại video**.
Tên model thực sự đã chạy hiển thị cùng kết quả; lựa chọn ở mỗi tab độc lập.
Các model so sánh chỉ nạp khi người dùng gửi ảnh so sánh.

## So sánh toàn bộ tập Test

Chạy tại thư mục gốc project:

```powershell
.venv\Scripts\python.exe -m src.benchmark --device cpu --imgsz 640 --batch 1 --workers 0
```

Lệnh chạy tuần tự cả ba model trên cùng 954 ảnh Test, dùng PyTorch FP32,
`conf=0.001`, `iou=0.7`, `max_det=300`, ảnh vuông 640, không augmentation.
Chỉ công bố `results/benchmarks/latest.json` sau khi tất cả model chạy thành công.
Mỗi lần chạy giữ `comparison.json`, `comparison.csv` và chỉ số từng model ở thư mục riêng.
CSV gồm Precision, Recall, mAP@0.5, mAP@0.5:0.95, ms suy luận/ảnh, số tham số và MB trọng số.
JSON còn chứa chỉ số từng lớp, phiên bản thư viện, thiết bị, settings và SHA256 ảnh/nhãn/checkpoint.
Không chạy tác vụ suy luận nặng khác trong lúc benchmark tốc độ.

Web chỉ đánh dấu Test cùng điều kiện khi kết quả có cùng benchmark ID,
dataset, settings, phần cứng và khớp trọng số hiện tại.
Validation lấy epoch có mAP@0.5:0.95 cao nhất từ `results.csv`; không trộn với Test.
Độ tin cậy box và tốc độ trên một ảnh upload chỉ để tham khảo.
Benchmark chuẩn hóa phần đánh giá; các checkpoint có lịch sử train riêng,
chưa chứng minh điều kiện và phần cứng huấn luyện hoàn toàn giống nhau.

Đánh giá hoặc nhận diện riêng:

```powershell
.venv\Scripts\python.exe -m src.evaluate --model yolov5nu --device cpu
.venv\Scripts\python.exe -m src.inference --model yolov8n --samples 5
.venv\Scripts\python.exe -m src.inference --model yolo11n --source app/static/test6class/plastic.jpg
```

`--model` nhận `yolo11n`, `yolov5nu`, `yolov8n`; bỏ qua sẽ dùng model mặc định.
Đánh giá riêng cập nhật chỉ số Test của model đó và không được đánh dấu là cùng lần
benchmark với các model khác. Chạy lại `src.benchmark` để có bảng thống nhất.

## Huấn luyện thêm

```powershell
.venv\Scripts\python.exe -m src.train --model yolov5nu --device 0 --epochs 50
.venv\Scripts\python.exe -m src.train --model yolov8n --device 0 --epochs 50
.venv\Scripts\python.exe -m src.train --model yolo11n --device 0 --epochs 50
```

Các model dùng chung hyperparameters trong `project.yaml` và khởi tạo bằng checkpoint
pretrained trong registry. Run mới lưu tại `results/train/`; không tự ghi đè trọng số
đang phục vụ web. Sau khi chọn run mới, lưu trữ bộ cũ rồi cập nhật `artifact_dir`
của model trong registry và chạy lại benchmark. `--publish` chỉ xuất vào registry khi
thư mục artifacts đích chưa tồn tại.

Đổi mặc định bằng `project.default_model` trong `project.yaml` rồi khởi động lại server.
Các biến `ECOVISION_ARTIFACT_DIR`, `ECOVISION_MODEL_PATH` của deployment vẫn hỗ trợ
model chính; so sánh luôn dùng checkpoint trong registry. Khởi động lại server khi thay trọng số
để nạp lại cache. Deploy cần kèm `configs/`, `project.yaml`, `project_config.py`, `src/`
và checkpoint/artifacts trong registry. Git cho phép lưu ba `best.pt`, bỏ qua `last.pt`.

## Kiểm tra

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Kiểm tra và sửa nhãn trên ảnh

Rê chuột lên một dự đoán để xem nhanh vùng tương ứng; bấm để giữ vùng được chọn.
Nút **Gán nhãn** cho phép chọn lại một trong 5 lớp hoặc xác nhận nhãn hiện tại.
Ứng viên cần kiểm tra được chuyển vào danh sách đã kiểm tra sau thao tác thủ công.
Danh sách, tổng quan, biểu đồ và ảnh tải về cập nhật theo nhãn đã sửa.
Điểm tin cậy gốc không được tính lại; nhãn sửa được đánh dấu **thủ công**.

Sửa nhãn chỉ có hiệu lực trong kết quả đang mở ở trình duyệt. Ảnh tải xuống chứa
chú thích đã sửa; thao tác này không ghi vào dataset, không thay trọng số và không
huấn luyện lại mô hình. Chạy nhận diện lại sẽ tạo kết quả mới từ mô hình đã chọn.

## Nguồn kết quả so sánh

Các checkpoint YOLOv5nu, YOLOv8n và báo cáo benchmark được chuyển nguyên trạng từ
bản Deploy. Đây là kết quả đánh giá đã lưu của môi trường ghi trong JSON, không phải
phép đo tốc độ mới trên bản Backup. Để công bố benchmark mới, chạy `src.benchmark`.

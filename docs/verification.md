# Hồ sơ xác minh

Ngày thực hiện: **2026-11-25**. Phạm vi hiện tại ưu tiên pipeline; không xây Gradio/UI.

Đây là hồ sơ kiểm chứng ban đầu, trước khi chạy Kaggle. Model mặc định hiện đã đổi sang 4B; xem [`model_stack.md`](model_stack.md) và [`kaggle_runtime_notes.md`](kaggle_runtime_notes.md) cho các lần chạy thực tế và bản sửa sau đó.

## Phase 1 — Parser và dữ liệu

Đã tải bản annotation công khai:

```text
https://github.com/ndcuong91/MC_OCR/blob/master/mc_ocr/data/mcocr_train_df_filtered.csv
SHA256: 923cbddda58b629f2d6a4676b56e05e73616b616e13ed15f3523645cc6a632e5
```

Parser đọc thành công **1.090/1.090 dòng**. Đây là kiểm tra định dạng dữ liệu thật, không phải kết quả đánh giá trích xuất. CSV được giữ ngoài source tree; chỉ lưu nguồn và checksum trong `annotation_audit.json`.

Điểm phát hiện từ dữ liệu: `anno_polygons` có nhiều segment và số đỉnh thay đổi; `anno_labels` có lặp trường; tên địa chỉ thực là `ADDRESS`. Parser giữ annotation gốc theo thứ tự, chuẩn hóa tên trường và nối giá trị lặp bằng newline.

Kiểm thử split dùng ảnh/nhãn tổng hợp để chứng minh tính ổn định khi đổi thứ tự CSV, nhóm cùng seller/địa chỉ, ngăn overlap và từ chối ghi đè. **Chưa tạo train/validation/test MC-OCR thực vì chưa có ảnh.**

## Phase 2 — PaddleOCR thật trên CPU

Môi trường: Python 3.11.18, PaddleOCR 3.3.2, PaddlePaddle 3.2.2, PaddleX 3.3.13. Các pretrained models được tải từ nguồn của Paddle, không thay bằng stub trong smoke test này.

Lệnh đã chạy:

```bash
python scripts/check_ocr.py --font /usr/share/fonts/noto/NotoSans-Regular.ttf
```

Ảnh có sáu dòng tiếng Việt được vẽ bằng Noto Sans. Kết quả thực:

| Góc xoay ảnh đầu vào, ngược chiều kim đồng hồ | Góc Paddle báo | Số dòng OCR | Kích thước ảnh cuối |
|---|---:|---:|---|
| 0° | 0° | 8 | 800×1108 |
| 90° | 270° | 8 | 800×1108 |
| 180° | 180° | 8 | 800×1108 |

Mỗi ảnh được đọc lại từ cache và kiểm tra bằng kết quả lần đầu. Số dòng OCR không nhất thiết bằng dòng được vẽ vì detector có thể tách vùng. Không sử dụng kết quả này làm điểm OCR trên MC-OCR.

Artifacts cục bộ: `artifacts/smoke/ocr/check.json` và ảnh/OCR cache bên cạnh; thư mục `artifacts/` được bỏ qua khi commit.

## Phase 3 — Qwen/LoRA trên CPU

Môi trường: torch 2.8.0+cpu, torchvision 0.23.0+cpu, Transformers 4.57.6, PEFT 0.18.0, Accelerate 1.12.0.

Đã tải **processor/tokenizer chính thức** Qwen3-VL-2B-Instruct, revision `89644892e4d85e24eaac8bacfd4f463576704203`. Sau đó:

```bash
python scripts/check_vlm.py --processor artifacts/smoke/processor
```

Đã xác minh:

- Processor nhận ảnh và OCR qua chat template dùng trong pipeline.
- Mô hình Qwen3-VL nhỏ, khởi tạo ngẫu nhiên, thực hiện forward, loss hữu hạn, backward và một bước optimizer LoRA.
- Regex dùng chung với training tìm đúng tám module attention của language model hai layer thử nghiệm.
- Chuỗi có **327 tokens**, trong đó **27 tokens chịu loss**. Prompt, OCR và image tokens được mask `-100`.
- Adapter được save rồi reload bằng PEFT và forward lại có loss hữu hạn.

Đây không phải mô hình 2B đã huấn luyện. **Chưa kiểm chứng CUDA, kernels 4-bit, distributed training hai T4, VRAM, hiệu quả pretrained hoặc chất lượng adapter MC-OCR.** Không xuất loss ngẫu nhiên thành bằng chứng chất lượng.

## Phase 4–6 — Kiểm thử chức năng

```bash
pytest -q
ruff check src tests scripts
ruff format --check src tests scripts
python -m compileall -q src scripts
uv lock --check --offline
receipt-ie --help
python -m receipt_ie.training --help
```

**46 kiểm thử đạt.** Có kiểm tra chuẩn hóa tiền/ngày, JSON lỗi/khóa trùng, hallucination so với OCR, evidence nhiều dòng, confidence thấp, metrics, chống test trùng dữ liệu adapter, chặn metrics khi toàn bộ inference thất bại, giới hạn upload/pixel, HTTP errors, SQLite giữ nguyên dự đoán và chống sửa đè phiên bản.

HTTP/pipeline tests dùng OCR và VLM stub có khai báo rõ trong test code. Chúng kiểm tra luồng ứng dụng, không chứng minh chất lượng extraction. TestClient trong sandbox bị treo ở event loop; chạy ngoài sandbox thì bộ kiểm thử đạt. Không sửa code ứng dụng để che giới hạn môi trường.

Lệnh inference trên ảnh smoke với OCR cache thật đã được thử: từ chối rõ khi không có CUDA và không ghi prediction giả. `uv.lock` kiểm tra được offline; Ruff và compileall đạt.

## Phần chưa hoàn thành bằng tài nguyên thật

1. Ảnh MC-OCR được cấp quyền và kiểm tra source/contributor leakage thủ công.
2. Split MC-OCR thực, cache OCR toàn bộ dữ liệu và kiểm tra ảnh khó.
3. Fine-tune pretrained 2B bằng QLoRA trên Kaggle 2×T4; đo VRAM và kiểm tra loss.
4. Reload adapter đã huấn luyện và chạy full pipeline trên ảnh thật.
5. Field/Document EM, CER, JSON Validity và latency trên holdout MC-OCR thật. **Không có báo cáo benchmark thật trong repo.**
6. Build/run Docker GPU. `docker info` hiện trả `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`.
7. Gradio/UI được hoãn theo yêu cầu người dùng.

Các bước GPU và dữ liệu thật phải hoàn thành trước khi coi đây là mô hình Document AI đã được đánh giá hoặc sẵn sàng vận hành sản xuất.

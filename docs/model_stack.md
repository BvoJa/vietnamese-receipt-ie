# Model và công cụ sử dụng

## Model mặc định

**Qwen/Qwen3-VL-4B-Instruct**, revision cố định `ebb281ec70b05090aa6165b016eac8ec08e71b17`.

CLI, FastAPI, `QwenExtractor` và cấu hình training mặc định đều dùng model 4B. Baseline trên Kaggle nhận **ảnh đã preprocessing và OCR text có boxes**, chạy FP16 không lượng tử hóa, SDPA, greedy decoding. **Không tải adapter và không thực hiện training.** NF4 là tùy chọn; không dùng trong baseline chính sau khi lần thử NF4 gặp native SIGSEGV.

Nguồn: [model card chính thức](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). Dữ liệu và tokenizer của checkpoint được cố định bằng revision trên.

## Các model OCR

PaddleOCR `3.3.2`, `lang="vi"`, `ocr_version="PP-OCRv5"`, PaddlePaddle CPU `3.2.2`:

| Công việc | Model |
|---|---|
| Phát hiện vùng chữ | `PP-OCRv5_server_det` |
| Nhận dạng chữ Latin/tiếng Việt | `latin_PP-OCRv5_mobile_rec` |
| Sửa hướng tài liệu 0/90/180/270° | `PP-LCNet_x1_0_doc_ori` |
| Sửa hướng dòng chữ | `PP-LCNet_x1_0_textline_ori` |

Đây là các model được PaddleOCR thực tế chọn trong smoke test, không phải một OCR baseline khác. OCR chạy CPU trong cấu hình hiện tại; Qwen chạy `cuda:0`.

## Thư viện và hạ tầng

| Thành phần | Công cụ | Vai trò |
|---|---|---|
| Runtime | Python 3.11, uv, `uv.lock` | Cài đặt và khóa dependency |
| Xử lý ảnh | Pillow, NumPy | EXIF, crop bảo thủ, deskew, resize |
| OCR | PaddleOCR 3.3.2, PaddlePaddle 3.2.2 | Text, confidence, polygons, orientation |
| VLM | Transformers 4.57.6, PyTorch 2.8.0, torchvision 0.23.0 | Processor và inference Qwen |
| GPU placement | Accelerate 1.12.0 | Nạp model lên GPU |
| Lượng tử hóa tùy chọn | bitsandbytes 0.48.2 | Có trong dependencies cho NF4/QLoRA; không dùng trong baseline FP16 |
| Fine-tuning về sau | PEFT 0.18.0, QLoRA | Đã có mã; không dùng adapter trong baseline |
| Kiểm tra kết quả | Pydantic 2.x, Python `Decimal`/`datetime` | Schema, tiền/ngày và OCR evidence |
| Đánh giá | Mã Python trong `evaluation.py` | Field/Document EM, CER, JSON validity, latency |
| Dataset | MC-OCR 2021 qua `tuananh35/mc-ocr-2021` trên Kaggle | Chỉ dùng ảnh có ground truth; holdout theo nhóm |
| Chạy từ xa | Kaggle GPU T4, Kaggle CLI | Notebook riêng tư và tải kết quả |
| API/lưu trữ | FastAPI, SQLite | Inference và lịch sử chỉnh sửa; không cần để chấm baseline |
| Đóng gói | Dockerfile | Có mã đóng gói; chưa kiểm chứng Docker runtime |
| Kiểm thử | pytest, Ruff | Kiểm thử chức năng và kiểm tra code |

Không có Gradio/UI trong phạm vi hiện tại. Không gọi dịch vụ LLM bên ngoài để trích xuất hóa đơn. Báo cáo baseline phải ghi phiên bản GPU/runtime thực từ `environment.json`; cấu hình dự kiến không thay thế bằng chứng job đã chạy.

## Thay đổi mặc định và bằng chứng cũ

Các smoke test processor ban đầu trong `docs/verification.md` dùng Qwen 2B. Đó là hồ sơ lịch sử, không phải model mặc định hiện nay và không chứng minh chất lượng model 4B. Kết quả MC-OCR chỉ được công bố sau khi notebook Kaggle hoàn tất.

## OCR cho pipeline V4

Paddle PP-OCRv5_server_det giữ detection và các orientation classifiers hiện có; VieSVTR v7 ONNX đảm nhiệm recognition. Wrapper chính thức được vendor nguyên trạng, pin commit `61bcfb92a1010a01b8d7ed59961419667abe655f`; ONNX Runtime CPU/GPU 1.20.1 dùng trong các môi trường riêng. Chi tiết, nguồn và giới hạn leakage/CC BY-NC 4.0: [VieSVTR](viesvtr.md). Qwen V4 vẫn là 2B, một epoch, không đổi LoRA.

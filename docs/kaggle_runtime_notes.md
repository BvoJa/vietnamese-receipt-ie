# Chẩn đoán log Kaggle

## Phiên bản 1

Dừng trước inference vì cùng SHA256 ảnh có annotation mâu thuẫn. Đã bổ sung audit độc lập với model: loại cả nhóm ảnh mâu thuẫn, bỏ bản ghi không nhãn và deduplicate ảnh có nhãn giống nhau. Kết quả: 1.091 ảnh hợp lệ, split 682/262/147.

## Phiên bản 2 và 3

Phiên bản 2 được người dùng dừng sau khi log không còn thông báo tiến độ. **Không đủ bằng chứng để kết luận model bị deadlock.** Nhận định ban đầu “treo warmup” là chưa chính xác.

Phiên bản 3 giữ nguyên model, prompt và thuật toán inference, bổ sung stack dump định kỳ và `nvidia-smi`. Log sau đó cho thấy:

- Stack chính đã ở `evaluation.evaluate`, gọi `pipeline.extract` và `model.generate`, chứng minh warmup đã qua.
- Stack thay đổi giữa RMSNorm, SDPA attention và rotary embedding khi model đang tính toán.
- GPU 0 có lúc sử dụng 97–98%, VRAM 9.751 MiB; GPU 1 không thực hiện inference.
- `Timeout (0:02:00)!` do `faulthandler.dump_traceback_later(120, repeat=True)` của bản chẩn đoán. Nó chỉ in stack, không ném exception và không hủy job.

## Nguyên nhân mất tiến độ và bản sửa

Tái hiện với PaddleOCR thật: root logger trước OCR có level 20 (`INFO`), sau import/khởi tạo/predict đổi thành 30 (`WARNING`). Vì vậy các dòng INFO của VLM và evaluation bị ẩn, tạo cảm giác chương trình không chạy.

Hiện tượng cùng loại cũng được ghi nhận trong [issue PaddleOCR #17344](https://github.com/PaddlePaddle/PaddleOCR/issues/17344). Bằng chứng cho project này là lần tái hiện Linux và kiểm thử thực tế nêu trên.

`PaddleOCREngine.run` hiện giữ level của ứng dụng trước khi gọi thư viện, rồi khôi phục trong `finally`. Áp dụng cả khi constructor hoặc predict thất bại. Không ép ứng dụng sang INFO và không đổi model/prompt/metric.

Đã xác minh:

- Ba kiểm thử hồi quy: thành công, lỗi constructor, lỗi predict; cả ba giữ log tiến độ của ứng dụng.
- PaddleOCR thật chạy trên ảnh MC-OCR: INFO tiếp tục xuất hiện sau OCR.
- Toàn bộ **55 kiểm thử đạt**, Ruff đạt.

Bản source hiện tại đã bỏ stack dump định kỳ khỏi runner thông thường để tránh gây hiểu nhầm.

## Lỗi native mới ở phiên bản 3

Sau khi đã vào evaluation, subprocess chết với `SIGSEGV: 11`. Stack cuối được ghi có frame trong `bitsandbytes/backends/cuda/ops.py`, hàm `_dequantize_blockwise_impl`. Đây là bằng chứng lỗi native thật, khác với thông báo stack dump định kỳ. Frame cuối chưa đủ để chứng minh duy nhất một thư viện gây crash.

Baseline chạy lại bằng FP16 không lượng tử hóa để loại bitsandbytes khỏi đường inference, giữ nguyên model/checkpoint, prompt, dữ liệu và metric. FP16 cũng trở thành mặc định inference; NF4 chỉ bật khi yêu cầu rõ. QLoRA training vẫn cần kiểm chứng riêng trên stack GPU.

Evaluation đã được sửa để ghi và flush prediction sau từng ảnh. Nếu tiến trình bị ngắt, prediction đã hoàn tất còn trên đĩa; không xuất metrics cho tập chạy dở. Có kiểm thử mô phỏng ngắt sau ảnh đầu.

## Tối ưu OCR và LoRA 2B trên hai T4

Lần fine-tune cũ đã được người dùng dừng; Kaggle trả `CANCEL_ACKNOWLEDGED`. Bản mới chuyển OCR từ CPU tuần tự sang native multi-device dispatch của PaddleX (`gpu:0,1`), gửi 8 ảnh mỗi lượt, recognition batch 32. Detector vẫn batch 1 trên mỗi GPU. Giữ xử lý hướng, model tiếng Việt, boxes và cache theo cấu hình.

OCR chạy trong virtualenv Paddle GPU riêng, subprocess thoát trước `torchrun` để trả VRAM. Training FP16 LoRA dùng hai rank, microbatch 1, accumulation 8, effective batch 16, SDPA và gradient checkpointing. Chỉ tính logits ở vùng trả lời; kiểm thử Qwen nhỏ xác nhận loss bằng đường logits đầy đủ. Không dùng NF4 trong cấu hình 2B này.

Kiểm tra local: 63 tests đạt, Ruff lint/format đạt. TestClient cần chạy ngoài sandbox vì event-loop wakeup bị chặn trong sandbox hiện tại.

Notebook riêng tư `lhgbao/vietnamese-receipt-qwen3-vl-2b-gpu-smoke` được gửi lúc 13:13 UTC ngày 25/11/2026. Smoke gồm 4 ảnh mỗi split và 2 optimizer steps DDP. Tại lần kiểm tra sau đó, Kaggle vẫn trả `QUEUED`; chưa có bằng chứng runtime hai T4, VRAM hoặc số tăng tốc. Bundle đầy đủ nằm ở `artifacts/kaggle/kernel-train-2b-gpu`, chưa gửi chạy đủ epoch trước khi smoke đạt.

Evaluation mới đọc OCR cache nên latency không bao gồm cold OCR. `splits/ocr_timing.json` ghi thời gian OCR riêng để không báo tốc độ tăng giả khi so với baseline CPU chưa cache.

### Smoke GPU: tải wheel chậm

Log lần smoke đầu kết thúc ở bước cài Paddle GPU, chưa vào OCR hoặc Qwen. `uv` bắt đầu tải wheel 1,8 GiB ở giây 125 rồi tải lại ở giây 1054. Không thấy traceback model; trạng thái cuối `CANCEL_ACKNOWLEDGED`.

Kiểm tra mạng local cho thấy CDN tải khoảng 160 KB/s; mẫu 8 MiB từ máy chủ gốc chính thức đạt khoảng 3 MB/s. Đây là đo mạng local, không phải tốc độ Kaggle. Hai endpoint có cùng Content-Length 1.890.471.961 bytes và ETag `-ef40b325b89bd5469f86d710317d213a`.

Builder đã chuyển sang `paddle-whl.bj.bcebos.com`, dùng curl có resume/retry và giới hạn toàn bước tải 660 giây. Kiểm tra kích thước và CRC của ZIP trước khi cài. `uv export --quiet` bỏ hàng nghìn dòng hash không cần thiết khỏi log. Không đổi model, phiên bản Paddle hoặc cấu hình training.

# YouTube Vietnamese ASR Data Collection Pipeline (Lhotse / Zipformer)

Pipeline tự động tải âm thanh + phụ đề tiếng Việt từ YouTube, tách nhạc nền, cắt đoạn speech `< 20s`, đối chiếu chéo bằng `faster-whisper`, chuẩn hóa âm thanh & văn bản tiếng Việt, chia tập `speaker-disjoint` và xuất ra định dạng `Lhotse CutSet` (`cuts_train.jsonl.gz`, `cuts_dev.jsonl.gz`, `cuts_test.jsonl.gz`).

## Quy trình xử lý

1. **Tải đúng cặp ngôn ngữ gốc (`yt-dlp`)**: Chỉ lấy video có audio gốc tiếng Việt (`vi`), ưu tiên phụ đề thủ công (hoặc auto-caption gốc khi bật `--allow-auto-captions`), loại bỏ phụ đề dịch tự động (`tlang=`).
2. **Tách lời thoại (`Demucs`)**: Chạy `htdemucs --two-stems=vocals` để loại bỏ BGM & SFX, sau đó chuẩn hóa thành `.wav` **16kHz, 1 kênh (Mono), 16-bit PCM**.
3. **Căn chỉnh mốc thời gian & cắt `< 20s` (`Silero VAD`)**: Bám sát ranh giới tiếng nói, loại bỏ khoảng lặng thừa, gọt/tách các đoạn vượt quá `18–20s` tại điểm ngắt im lặng.
4. **Chuẩn hóa văn bản tiếng Việt & đối chiếu chéo (`faster-whisper`)**:
   - Làm sạch thẻ phụ đề `[âm nhạc]`, `[cười]`, `(vỗ tay)`, dấu `-` đổi người nói, HTML tags.
   - Chuyển chữ thường, đọc chữ số / ngày tháng / giờ phút / phần trăm / tiền tệ / đơn vị đo lường sang chữ tiếng Việt (ví dụ `2026` $\rightarrow$ `hai nghìn không trăm hai mươi sáu`), bỏ dấu câu, giữ dấu thanh và khoảng trắng đơn.
   - Đối chiếu chéo bằng `faster-whisper` (mặc định `large-v3-turbo`, có thể đổi sang model nhẹ hơn như `small` / `base` / `medium`) và chỉ giữ câu có `CER <= max_cer`.
5. **Chia tập `speaker-disjoint`**: Chia `train` / `dev` / `test` theo `channel_id` / `uploader_id` không trùng lặp người nói giữa các tập.
6. **Xuất `Lhotse CutSet`**: Tạo `cuts_train.jsonl.gz`, `cuts_dev.jsonl.gz`, `cuts_test.jsonl.gz` sẵn sàng đưa vào huấn luyện Zipformer / Icefall.

## Cài đặt môi trường

> **Lưu ý**: `demucs`, `torch`, `faster-whisper` và `lhotse` hoạt động ổn định nhất trên **Python 3.10 – 3.12** và yêu cầu `ffmpeg` đã có trong `PATH`.

```powershell
# Tạo môi trường ảo (khuyến nghị Python 3.11 hoặc 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt thư viện
pip install -r requirements.txt
```

Nếu có GPU NVIDIA, cài bản PyTorch hỗ trợ CUDA theo hướng dẫn tại pytorch.org trước khi cài các gói còn lại.

## Cách chạy

### 1. Chạy bằng giao diện đơn giản (GUI)

```powershell
python app_gui.py
```
*(Hoặc nhấn đúp vào file `run_gui.bat` trên Windows — dán link YouTube vào ô rồi bấm **Bắt đầu xử lý**.)*

### 2. Chạy bằng dòng lệnh (CLI)

```powershell
# Mặc định: verify bằng sherpa-onnx (Zipformer-30M-RNNT INT8 — tự tải model nếu chưa có, rất nhanh trên CPU)
python pipeline.py --urls-file urls.example.txt --output-dir dataset_out

# Dùng thư mục model sherpa-onnx Zipformer-30M-RNNT bạn đã tải sẵn
python pipeline.py --urls-file urls.example.txt --verifier-backend sherpa_onnx --sherpa-model-dir path/to/Zipformer-30M-RNNT --output-dir dataset_out

# Hoặc chuyển sang faster-whisper (large-v3-turbo / medium / small)
python pipeline.py --urls-file urls.example.txt --verifier-backend faster_whisper --whisper-model large-v3-turbo --output-dir dataset_out

# Chạy trực tiếp với 1 hoặc nhiều link, cho phép auto-caption tiếng Việt gốc
python pipeline.py --urls "https://www.youtube.com/watch?v=..." --allow-auto-captions --max-cer 0.15
```

## Cấu trúc thư mục đầu ra

```text
dataset_out/
├── 01_raw/          # Audio gốc + phụ đề + metadata từng video
├── 02_vocals/       # Vocals sau Demucs & file vocals_16k_mono.wav
├── 03_clips/        # Các đoạn speech <20s (.wav, 16kHz, Mono, 16-bit PCM)
├── 04_verified/     # Cache kết quả verify & danh sách clip bị loại theo CER
└── 05_lhotse/
    ├── cuts_train.jsonl.gz
    ├── cuts_dev.jsonl.gz
    ├── cuts_test.jsonl.gz
    ├── manifest_train.jsonl
    ├── manifest_dev.jsonl
    ├── manifest_test.jsonl
    └── dataset_summary.json
```

## Chạy kiểm thử đơn vị (Unit Tests)

```powershell
python -m unittest discover -s tests -v
```

# Tool Xóa Nền Video

Công cụ xóa nền video bằng AI **Robust Video Matting (RVM)** — nhanh, mượt theo thời gian, chuẩn cho video có người.

## Phân tích yêu cầu

| Yêu cầu | Giải pháp |
|---------|-----------|
| Xóa nền video (không chỉ ảnh) | RVM dùng RNN + bộ nhớ temporal → không nhấp nháy giữa các frame |
| Nhanh | MobileNetV3: HD ~100+ FPS (GPU), 4K ~70+ FPS |
| Chính xác | ResNet50 variant; auto downsample_ratio theo độ phân giải |
| Không cần trimap/ảnh nền gốc | RVM tự suy luận foreground + alpha |
| Đa định dạng xuất | WebM alpha, PNG sequence, green screen, ảnh nền tùy chọn |

### Giới hạn

- RVM tối ưu cho **video có người** (portrait, vlog, livestream).
- Vật thể tổng quát: cần model khác (SAM2, BiRefNet...) — có thể mở rộng sau.

## Cài đặt

### Xóa nền (RVM)

```powershell
cd e:\Tool_xoa_nen
.\install.bat
```

### Xóa vật thể (SAM 2 + LaMa) — thêm bước này

```powershell
.\scripts\install_object_removal.bat
```

Cần **Git** (`winget install Git.Git`). ProPainter là tùy chọn nâng cao.

Hoặc thủ công (dùng **Python 3.13 Windows**, không dùng MSYS Python):

```powershell
py -3.13 -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python scripts\setup_check.py
```

### FFmpeg (khuyến nghị)

Cần cho xuất **WebM trong suốt**:

```powershell
winget install Gyan.FFmpeg
```

App sẽ tự dò FFmpeg cài bằng WinGet, kể cả khi PowerShell hiện tại chưa nhận PATH mới.

### Enhancement sau khi xóa nền

Framework đã cài cho việc làm nét, giảm mờ và upscale ổn định trên Windows + Python 3.13:

```powershell
.\scripts\install_enhancement.bat
```

Hậu xử lý video sau khi xóa nền:

```powershell
python scripts\enhance_video.py output\video_no_bg.mp4 -o output\video_no_bg_enhanced.mp4 --preset balanced --scale 2 --gpu auto
```

Preset:

- `mild`: làm nét nhẹ, ít tạo viền giả.
- `balanced`: khuyến nghị cho video sau khi xóa nền.
- `strong`: nét hơn, dùng khi video đầu vào bị mềm/blur rõ.

`--gpu auto` sẽ ưu tiên NVIDIA NVENC cho bước encode nặng nếu FFmpeg/GPU hỗ trợ; nếu không có GPU hoặc encoder lỗi thì tự quay về CPU `libx264`. Dùng `--gpu off` để ép CPU, hoặc `--gpu on` nếu muốn bắt buộc GPU.

`--scale 2` hoặc `--scale 4` upscale bằng FFmpeg Lanczos. Real-ESRGAN/BasicSR chưa được cài vào venv Python 3.13 này vì BasicSR lỗi build metadata; nên dùng Python 3.10 + CUDA nếu muốn pipeline AI nặng như Restormer/Real-ESRGAN/ProPainter.

## Sử dụng

### Giao diện app desktop

```powershell
python app.py
```

Hoặc chạy trực tiếp:

```powershell
.\run_ui.bat
```

### Build app bấm là chạy

Chỉ cần bấm đúp hoặc chạy:

```powershell
.\build_app.bat
```

Script này sẽ tự tạo `venv` nếu thiếu, cài thư viện chính, cài enhancement, cài SAM 2/LaMa nếu có Git, build PyInstaller, copy `models` và tạo app tại:

```text
dist\ToolXoaNenVideo\ToolXoaNenVideo.exe
```

Sau khi build xong có thể bấm:

```text
dist\ToolXoaNenVideo\CHAY_TOOL.bat
```

Hoặc từ thư mục gốc bấm:

```text
CHAY_APP_DA_BUILD.bat
```

Trong cả hai chế độ xóa nền, ô đầu ra có thể chọn file/thư mục ở bất kỳ vị trí nào. Nếu không chọn, app tự tạo đường dẫn mặc định trong `output`.

### Dòng lệnh (CLI)

```powershell
# WebM nền trong suốt
python main.py input.mp4 -o output.webm --mode transparent_webm

# Nền xanh (chroma key)
python main.py input.mp4 -o output.mp4 --mode green_screen

# Ảnh nền tùy chọn
python main.py input.mp4 -o output.mp4 --mode custom_bg --bg background.jpg

# PNG sequence (chất lượng cao nhất)
python main.py input.mp4 -o frames/ --mode transparent_png

# Model chính xác hơn
python main.py input.mp4 -m resnet50 --mode green_screen

# Chất lượng sắc nét nhất (mặc định mới)
python main.py input.mp4 --mode green_screen --quality sharp
```

## Chất lượng và encode

- `--quality sharp` là mặc định: giữ nguyên độ phân giải đầu vào, tăng độ phân giải mask RVM và encode MP4/WebM bằng CRF chất lượng cao hơn.
- `--quality balanced` dùng khi cần tốc độ tốt hơn.
- `--quality fast` dùng cho máy yếu hoặc video dài.
- RVM/SAM 2/LaMa tự dùng CUDA khi PyTorch có GPU; nếu không có CUDA thì tự chạy CPU.
- FFmpeg rất khuyến nghị: cần cho WebM alpha và để ghép lại audio gốc vào MP4. Nếu chưa có FFmpeg, green screen/custom background vẫn xuất được bằng PyAV nhưng không copy audio.

## Cấu trúc project

```
Tool_xoa_nen/
├── main.py              # CLI
├── app.py               # Desktop UI (PySide6/Qt)
├── requirements.txt
├── scripts/setup_check.py
└── src/
    ├── config.py
    ├── model.py         # Tải RVM qua TorchHub
    └── processor.py     # Xử lý video
```

## Công nghệ

- [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) (ByteDance / UW)
- PyTorch + TorchHub
- PySide6/Qt, OpenCV, PyAV, FFmpeg

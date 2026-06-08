# 📖 Hướng Dẫn Sử Dụng — Tool Xóa Nền & Xóa Vật Thể Video

> **Phiên bản**: 1.0  
> **Hỗ trợ**: Windows 10/11 — GPU NVIDIA (khuyến nghị) hoặc CPU

---

## Mục Lục

1. [Cài đặt](#1-cài-đặt)
2. [Khởi chạy ứng dụng](#2-khởi-chạy-ứng-dụng)
3. [Tab 1: Xóa Nền (RVM)](#3-tab-1-xóa-nền-rvm)
4. [Tab 2: Xóa Vật Thể (SAM 2)](#4-tab-2-xóa-vật-thể-sam-2)
5. [Giải thích các tham số](#5-giải-thích-các-tham-số)
6. [Mẹo để có kết quả tốt nhất](#6-mẹo-để-có-kết-quả-tốt-nhất)
7. [Xử lý lỗi thường gặp](#7-xử-lý-lỗi-thường-gặp)
8. [Sử dụng dòng lệnh (CLI)](#8-sử-dụng-dòng-lệnh-cli)

---

## 1. Cài đặt

### Yêu cầu hệ thống

| Thành phần     | Tối thiểu              | Khuyến nghị             |
|----------------|------------------------|-------------------------|
| OS             | Windows 10 64-bit      | Windows 11              |
| RAM            | 8 GB                   | 16 GB+                  |
| GPU            | Không bắt buộc         | NVIDIA GTX 1060+ (CUDA) |
| Python         | 3.10+                  | 3.11                    |
| FFmpeg         | Không bắt buộc*        | Có                      |

> *FFmpeg cần thiết cho: xuất WebM alpha, ghép audio gốc, encode MP4 khi xóa vật thể.

### Bước cài đặt cơ bản

```powershell
# 1. Mở thư mục project
cd E:\Tool_xoa_nen

# 2. Chạy script cài đặt tự động
install.bat
```

Script `install.bat` sẽ:
- Tạo môi trường ảo Python (venv)
- Cài tất cả thư viện cần thiết (PyTorch, PySide6, OpenCV, v.v.)

### Cài thêm cho Xóa Vật Thể (tùy chọn)

```powershell
# Cài SAM 2 + LaMa inpainting
scripts\install_object_removal.bat
```

### Cài FFmpeg (khuyến nghị)

```powershell
winget install Gyan.FFmpeg
```

Sau khi cài, **khởi động lại Terminal** để PATH được cập nhật.

---

## 2. Khởi chạy ứng dụng

### Giao diện đồ họa (GUI)

```powershell
run_ui.bat
```

Hoặc:

```powershell
python app.py
```

### Dòng lệnh (CLI)

```powershell
run_cli.bat
```

Hoặc:

```powershell
python main.py <video_đầu_vào> [tùy chọn]
```

---

## 3. Tab 1: Xóa Nền (RVM)

Tab này dùng model **Robust Video Matting (RVM)** để tách người ra khỏi nền video. Giữ nguyên độ phân giải đầu vào.

### Quy trình sử dụng

```
1. Chọn video đầu vào  →  2. Chọn chế độ xuất  →  3. Tùy chỉnh  →  4. Nhấn "Xóa nền"
```

### Các trường nhập liệu

#### 📁 Tệp xử lý

| Trường          | Mô tả                                                              |
|-----------------|---------------------------------------------------------------------|
| Video đầu vào   | File video cần xóa nền (.mp4, .avi, .mov, .mkv, .webm, .m4v)      |
| Nơi lưu đầu ra  | Đường dẫn file/thư mục kết quả (tự động tạo nếu để trống)         |
| Ảnh nền          | Chỉ dùng khi chế độ xuất là "MP4 với ảnh nền tùy chọn"            |

#### ⚙️ Tùy chọn

| Tham số      | Giá trị                          | Mô tả                                             |
|--------------|-----------------------------------|----------------------------------------------------|
| Model AI     | `mobilenetv3` / `resnet50`       | mobilenetv3: nhanh hơn. resnet50: chính xác hơn    |
| Chất lượng   | `fast` / `balanced` / `sharp` / `ultra` | Độ chi tiết của mask (xem bảng bên dưới)     |
| Chế độ xuất  | 4 chế độ (xem bên dưới)          | Định dạng đầu ra                                   |
| Downsample   | 0.0 – 1.0 (hoặc để trống)       | Tỷ lệ co ảnh cho AI (nhỏ = nhanh, to = rõ hơn)   |

### 4 chế độ xuất

| Chế độ              | Kết quả                                 | Cần FFmpeg? |
|----------------------|------------------------------------------|-------------|
| WebM trong suốt      | Video .webm có nền trong suốt (alpha)   | ✅ Có       |
| PNG sequence RGBA    | Chuỗi ảnh PNG nền trong suốt            | ❌ Không    |
| MP4 nền xanh         | Video .mp4 nền xanh (chroma key)        | ❌ Không    |
| MP4 ảnh nền tùy chọn | Video .mp4 ghép với ảnh nền bạn chọn    | ❌ Không    |

### Bảng chất lượng

| Preset     | Tốc độ  | Viền cắt  | Độ phân giải mask | CRF MP4 | Ghi chú                  |
|------------|---------|-----------|---------------------|---------|--------------------------|
| `fast`     | ⚡ Nhanh | Mờ hơn   | 512px               | 20      | Xem nhanh, draft         |
| `balanced` | 🔄 Vừa  | Tốt      | 768px               | 18      | Cân bằng tốc độ & chất lượng |
| `sharp`    | 🐢 Chậm | Sắc nét  | 1024px              | 16      | Sản phẩm cuối            |
| `ultra`    | 🐌 Rất chậm | Rất sắc | 1536px            | 14      | Video HD/4K chất lượng cao nhất |

> **Mẹo**: Bắt đầu với `balanced` để kiểm tra, sau đó dùng `sharp` hoặc `ultra` cho bản cuối.

---

## 4. Tab 2: Xóa Vật Thể (SAM 2)

Tab này dùng **SAM 2 (Segment Anything Model 2)** + **LaMa/ProPainter** để xóa bất kỳ vật thể nào trong video.

### Quy trình sử dụng (quan trọng!)

```
1. Chọn video       →  Hệ thống hiện frame mẫu
2. Chọn vật thể     →  Vẽ box hoặc nhập tọa độ
3. Xem trước mask   →  Kiểm tra vùng sẽ bị xóa (đỏ)
4. Điều chỉnh       →  Thay đổi box/tham số nếu cần
5. Xác nhận & xóa   →  Hệ thống xử lý toàn bộ video
```

### Cách chọn vật thể

#### Cách 1: Vẽ box trên preview (khuyến nghị)

1. Chọn video đầu vào → hệ thống hiện frame đầu tiên
2. Dùng thanh trượt "Frame gợi ý" để chọn frame có vật thể rõ nhất
3. **Kéo chuột trái** trên preview để vẽ hình chữ nhật bao quanh vật thể
4. Box tọa độ tự động điền vào ô "Box (x1,y1,x2,y2)"

#### Cách 2: Nhập tọa độ thủ công

Nhập trực tiếp vào ô Box: `x1,y1,x2,y2`

Ví dụ: `150,200,400,500` (góc trên-trái: 150,200 → góc dưới-phải: 400,500)

### Các trường nhập liệu

#### 📁 Tệp

| Trường          | Mô tả                                    |
|-----------------|-------------------------------------------|
| Video đầu vào   | Video chứa vật thể cần xóa              |
| Video đầu ra    | Đường dẫn file MP4 kết quả              |

#### 🎯 Chọn vật thể

| Trường            | Mô tả                                                        |
|-------------------|---------------------------------------------------------------|
| Frame gợi ý       | Frame mà bạn chọn vật thể (slider hoặc ô số)               |
| Preview            | Hiển thị frame — kéo chuột để vẽ box                        |
| Box (x1,y1,x2,y2) | Tọa độ hình chữ nhật bao quanh vật thể                     |

#### ⚙️ Tùy chọn

| Tham số                | Giá trị mặc định | Mô tả                                                    |
|------------------------|-------------------|-----------------------------------------------------------|
| SAM 2 model            | small             | Kích thước model SAM 2 (xem bảng bên dưới)              |
| Inpaint engine         | LaMa              | Công cụ lấp vùng đã xóa                                  |
| Mask dilate (px)       | 9                 | Mở rộng mask ra ngoài viền vật thể                       |
| Mask feather (px)      | 5                 | Làm mềm viền mask để hòa trộn tự nhiên                  |
| Vật thể cố định        | Tắt               | Bật khi vật thể không di chuyển + camera đứng yên        |
| Giữ thư mục làm việc   | Tắt               | Bật để xem debug frames/masks                            |

### Bảng SAM 2 model

| Variant    | VRAM GPU  | Tốc độ    | Chất lượng | Ghi chú                     |
|------------|-----------|-----------|------------|------------------------------|
| `tiny`     | ~1 GB     | ⚡ Nhanh nhất | Thấp  | Chỉ để test nhanh            |
| `small`    | ~2 GB     | 🔄 Nhanh    | Tốt    | Khuyến nghị cho CPU          |
| `base_plus`| ~4 GB     | 🐢 Vừa     | Cao    | Cân bằng tốt                |
| `large`    | ~8 GB     | 🐌 Chậm    | Cao nhất| GPU mạnh (RTX 3060+)        |

### Inpaint Engine

| Engine       | Mô tả                                           | Ghi chú                           |
|--------------|--------------------------------------------------|------------------------------------|
| **LaMa**     | Inpainting từng frame bằng AI                   | Mặc định, dễ cài                  |
| **ProPainter**| Inpainting video có xét liên tục giữa frames   | Chất lượng tốt hơn, cần cài thêm |
| **Debug**    | Chỉ tạo mask, không inpaint                     | Dùng để kiểm tra mask trước       |

### Nút bấm

| Nút                    | Chức năng                                                   |
|------------------------|-------------------------------------------------------------|
| **Xem trước mask**     | Tạo preview mask trên frame gợi ý (nhanh, chỉ 1 frame)    |
| **Xác nhận & xóa vật thể** | Chạy toàn bộ pipeline: mask → inpaint → encode        |

---

## 5. Giải thích các tham số

### Downsample Ratio (Tab Xóa nền)

Tỷ lệ co ảnh mà AI nhìn thấy khi tạo mask. Ảnh đầu ra luôn giữ nguyên độ phân giải gốc.

- **Để trống** (khuyến nghị): Hệ thống tự chọn dựa trên preset chất lượng
- **0.25**: AI nhìn ảnh rất nhỏ → nhanh nhưng viền không rõ
- **0.5**: Cân bằng
- **1.0**: AI nhìn ảnh gốc → chậm nhưng viền sắc nhất

### Mask Dilate (Tab Xóa vật thể)

Mở rộng mask thêm N pixel ra xung quanh viền vật thể:

- **0 px**: Mask sát viền vật thể (có thể còn sót viền)
- **5-9 px** (khuyến nghị): Xóa sạch viền + một ít nền xung quanh
- **15+ px**: Xóa vùng rộng hơn (có thể mất chi tiết nền)

### Mask Feather (Tab Xóa vật thể)

Làm mờ dần viền mask:

- **0 px**: Viền cứng — có thể thấy đường cắt
- **3-5 px** (khuyến nghị): Chuyển tiếp mềm, tự nhiên
- **10+ px**: Rất mềm — tốt cho vật thể có viền mờ (tóc, lông)

### Vật thể cố định / Camera tĩnh

Khi bật, hệ thống:
- Tạo mask 1 lần trên frame gợi ý
- Áp cùng mask cho toàn bộ video
- **Nhanh hơn nhiều** so với tracking từng frame

Chỉ bật khi:
- Camera không di chuyển (tripod, camera giám sát)
- Vật thể không thay đổi vị trí/kích thước

---

## 6. Mẹo để có kết quả tốt nhất

### Xóa nền

1. **Dùng `resnet50` + `sharp`/`ultra`** cho video sản phẩm cuối
2. **Ánh sáng đều, nền đơn giản** cho kết quả sắc nhất
3. **Tránh quần áo cùng màu nền** — AI có thể nhầm
4. **Video 1080p trở lên** cho viền cắt rõ ràng
5. **Dùng nền xanh** nếu cần chỉnh sửa thêm trong phần mềm biên tập

### Xóa vật thể

1. **Chọn frame rõ nhất** — frame mà vật thể hiện rõ, không bị che
2. **Vẽ box vừa khít** — box quá lớn có thể chọn nhầm vật thể khác
3. **Luôn xem trước mask** trước khi chạy toàn bộ video
4. **Mask dilate 7-12** cho kết quả sạch nhất
5. **Dùng ProPainter** nếu camera di chuyển (giảm flicker)
6. **Dùng LaMa + "Vật thể cố định"** nếu camera đứng yên

---

## 7. Xử lý lỗi thường gặp

### "FFmpeg: chưa có"

**Giải pháp**: Cài FFmpeg:
```powershell
winget install Gyan.FFmpeg
```
Khởi động lại Terminal sau khi cài.

### "SAM 2 chưa được cài"

**Giải pháp**: Chạy script cài đặt:
```powershell
scripts\install_object_removal.bat
```

### "Thiếu checkpoint SAM 2"

**Giải pháp**: Tải checkpoint và đặt vào `models/sam2/checkpoints/`:
- Truy cập: https://github.com/facebookresearch/sam2
- Hoặc chạy lại `scripts\install_object_removal.bat`

### "LaMa chưa cài"

**Giải pháp**:
```powershell
pip install simple-lama-inpainting
```

### "CUDA out of memory"

**Giải pháp**:
- Dùng SAM 2 model nhỏ hơn (small hoặc tiny)
- Giảm Downsample ratio (0.5 hoặc thấp hơn)
- Đóng các ứng dụng khác đang dùng GPU
- Dùng CPU (chậm hơn nhưng không giới hạn VRAM)

### Video đầu ra không có tiếng

**Nguyên nhân**: Thiếu FFmpeg — không thể ghép audio gốc.  
**Giải pháp**: Cài FFmpeg (xem ở trên).

### Viền cắt bị mờ/không sắc nét

**Giải pháp**:
- Dùng preset `sharp` hoặc `ultra`
- Dùng model `resnet50` thay vì `mobilenetv3`
- Đảm bảo video đầu vào có độ phân giải cao (1080p+)

---

## 8. Sử dụng dòng lệnh (CLI)

### Xóa nền

```powershell
# Nền xanh chroma key (mặc định)
python main.py video.mp4

# WebM trong suốt
python main.py video.mp4 --mode transparent_webm -o output.webm

# PNG sequence
python main.py video.mp4 --mode transparent_png -o output_frames/

# Ảnh nền tùy chọn
python main.py video.mp4 --mode custom_bg --bg background.jpg -o output.mp4

# Chất lượng cao nhất
python main.py video.mp4 -m resnet50 --quality ultra -o output.mp4
```

### Xóa vật thể

```powershell
# Xóa vật thể tại vị trí box
python main.py video.mp4 --mode remove_object --box 100,120,250,310 -o output.mp4

# Chọn frame khác làm frame gợi ý
python main.py video.mp4 --mode remove_object --box 100,120,250,310 --prompt-frame 30

# Dùng SAM 2 large + ProPainter
python main.py video.mp4 --mode remove_object --box 100,120,250,310 \
    --sam2-variant large --inpaint-engine propainter

# Chỉ tạo mask (debug)
python main.py video.mp4 --mode remove_object --box 100,120,250,310 \
    --inpaint-engine debug --keep-workdir

# Vật thể cố định
python main.py video.mp4 --mode remove_object --box 100,120,250,310 --fixed-object

# Tùy chỉnh mask
python main.py video.mp4 --mode remove_object --box 100,120,250,310 \
    --mask-dilate 12 --mask-feather 7
```

### Tất cả tùy chọn CLI

| Tùy chọn             | Mô tả                                    | Mặc định       |
|-----------------------|-------------------------------------------|-----------------|
| `-o, --output`        | Đường dẫn đầu ra                         | Tự tạo          |
| `-m, --model`         | Model RVM (mobilenetv3/resnet50)          | mobilenetv3     |
| `--mode`              | Chế độ xuất                               | green_screen    |
| `--bg`                | Ảnh nền (cho custom_bg)                   | —               |
| `--downsample`        | Downsample ratio (0-1)                    | Tự động         |
| `--quality`           | Preset chất lượng                         | sharp           |
| `--box`               | Box vật thể: x1,y1,x2,y2                 | —               |
| `--prompt-frame`      | Frame gợi ý                               | 0               |
| `--positive-points`   | Điểm positive: x,y;x,y                   | —               |
| `--negative-points`   | Điểm negative: x,y;x,y                   | —               |
| `--mask-dilate`       | Mở rộng mask (px)                         | 9               |
| `--mask-feather`      | Làm mềm viền mask (px)                   | 5               |
| `--fixed-object`      | Dùng mask cố định                         | Tắt             |
| `--inpaint-engine`    | Engine inpaint                            | lama            |
| `--sam2-variant`      | Model SAM 2                               | small           |
| `--keep-workdir`      | Giữ thư mục làm việc                     | Tắt             |
| `--masks-only`        | Chỉ tạo mask                             | Tắt             |

---

## Cấu trúc thư mục dự án

```
Tool_xoa_nen/
├── app.py                  # Giao diện đồ họa (GUI)
├── main.py                 # Giao diện dòng lệnh (CLI)
├── src/
│   ├── config.py           # Cấu hình chung
│   ├── processor.py        # Pipeline xóa nền (RVM)
│   ├── model.py            # Tải model RVM
│   ├── ffmpeg.py           # Tìm FFmpeg
│   ├── object_removal_ui.py # Giao diện tab xóa vật thể
│   ├── object_remover.py   # Pipeline xóa vật thể
│   ├── object_mask.py      # SAM 2 mask
│   ├── object_inpaint.py   # LaMa/ProPainter inpaint
│   ├── object_prompt.py    # Dữ liệu prompt (box, points)
│   ├── object_config.py    # Cấu hình xóa vật thể
│   └── video_io.py         # Đọc/ghi video
├── models/                 # Checkpoints AI
├── output/                 # Kết quả đầu ra
├── scripts/                # Scripts cài đặt
├── install.bat             # Cài đặt cơ bản
├── run_ui.bat              # Chạy GUI
└── run_cli.bat             # Chạy CLI
```

---

> 💡 **Gợi ý**: Nếu gặp vấn đề không có trong hướng dẫn này, hãy kiểm tra log trong cửa sổ "Tiến trình chung" ở cuối giao diện để xem chi tiết lỗi.

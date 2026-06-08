# Video Enhancement Pipeline for Object Removal

## Mục tiêu

Làm nét video trước và sau khi xóa vật thể nhằm giảm hiện tượng:
- Blur
- Ghosting
- Flickering
- Mất chi tiết nền

Pipeline đề xuất:

```text
Input Video
    ↓
Pre-Deblur
    ↓
Pre-Super Resolution
    ↓
Object Segmentation
    ↓
Object Tracking
    ↓
Video Inpainting
    ↓
Post-Deblur
    ↓
Post-Super Resolution
    ↓
Temporal Stabilization
    ↓
Output Video
```

---

# 1. Yêu cầu phần cứng

## Tối thiểu

- NVIDIA RTX 3060 12GB
- RAM 32GB
- CUDA 12.x

## Khuyến nghị

- RTX 4090 hoặc A6000
- RAM 64GB+

---

# 2. Cài đặt môi trường

```bash
conda create -n video-clean python=3.10 -y
conda activate video-clean
```

Cài PyTorch:

```bash
pip install torch torchvision torchaudio
```

Cài công cụ video:

```bash
pip install opencv-python ffmpeg-python
```

---

# 3. Làm nét trước khi xóa vật thể

## Lựa chọn A: Restormer

Clone:

```bash
git clone https://github.com/swz30/Restormer
```

Cài:

```bash
cd Restormer
pip install -r requirements.txt
```

Chạy:

```bash
python demo.py
```

Mục đích:

- Khử blur do chuyển động
- Khôi phục texture trước khi tạo mask

---

## Lựa chọn B: NAFNet

```bash
git clone https://github.com/megvii-research/NAFNet
```

Mục đích:

- Deblur nhanh
- Chi phí GPU thấp hơn

---

# 4. Tăng độ nét trước khi xóa vật thể

## Real-ESRGAN

Clone:

```bash
git clone https://github.com/xinntao/Real-ESRGAN
```

Cài:

```bash
pip install -r requirements.txt
```

Ví dụ:

```bash
python inference_realesrgan.py
```

Mục tiêu:

- Tăng chi tiết vật thể
- Tăng chất lượng mask của SAM2

---

# 5. Tạo mask vật thể

## SAM2

Clone:

```bash
git clone https://github.com/facebookresearch/sam2
```

Cài:

```bash
pip install -e .
```

Nhiệm vụ:

- Segment vật thể cần xóa
- Hỗ trợ video tracking

---

# 6. Tracking xuyên frame

Có thể dùng:

## SAM2 Video Tracking

Hoặc:

## XMem

```bash
git clone https://github.com/hkchengrex/XMem
```

Mục tiêu:

- Giữ mask ổn định
- Giảm flicker

---

# 7. Xóa vật thể

## ProPainter

Clone:

```bash
git clone https://github.com/sczhou/ProPainter
```

Cài:

```bash
pip install -r requirements.txt
```

Input:

```text
Video
Mask Video
```

Output:

```text
Video đã xóa vật thể
```

---

# 8. Làm nét sau khi xóa vật thể

Sau inpainting thường xuất hiện:

- Blur
- Texture mềm
- Viền không sắc

## Restormer lần 2

Chạy lại Restormer trên video output.

Mục tiêu:

- Khôi phục chi tiết nền
- Giảm nhòe

---

# 9. Super Resolution lần 2

Chạy Real-ESRGAN:

```bash
python inference_realesrgan.py
```

Mục tiêu:

- Khôi phục chi tiết nhỏ
- Tăng độ sắc nét cuối cùng

---

# 10. Temporal Consistency

Nếu còn rung hoặc ghosting:

## RAFT

```bash
git clone https://github.com/princeton-vl/RAFT
```

Hoặc:

## FlowFormer

```bash
git clone https://github.com/drinkingcoder/FlowFormer-Official
```

Mục tiêu:

- Đồng bộ frame
- Giảm nhấp nháy

---

# Pipeline Production Khuyến Nghị

```text
Video
 ↓
Restormer
 ↓
Real-ESRGAN
 ↓
SAM2
 ↓
Tracking
 ↓
ProPainter
 ↓
Restormer
 ↓
Real-ESRGAN
 ↓
RAFT
 ↓
Output
```

---

# Pipeline Chất Lượng Cao Nhất

```text
Video
 ↓
Restormer
 ↓
Real-ESRGAN
 ↓
SAM2
 ↓
ProPainter
 ↓
Video Diffusion Inpainting
 ↓
Restormer
 ↓
Real-ESRGAN
 ↓
Temporal Consistency
 ↓
Output
```

---

# Tiêu chí đánh giá

- PSNR
- SSIM
- LPIPS
- Temporal Flicker Score

Mục tiêu:

- SSIM > 0.95
- Flicker thấp
- Không xuất hiện ghosting rõ rệt

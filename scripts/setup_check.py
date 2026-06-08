#!/usr/bin/env python3
"""Kiá»ƒm tra mÃ´i trÆ°á»ng vÃ  táº£i model RVM láº§n Ä‘áº§u."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    print("=" * 50)
    print("  KIá»‚M TRA MÃ”I TRÆ¯á»œNG - TOOL XÃ“A Ná»€N VIDEO")
    print("=" * 50)

    # Python
    print(f"\n[OK] Python {sys.version.split()[0]}")

    # PyTorch
    try:
        import torch

        print(f"[OK] PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"[OK] CUDA: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("[OK] Apple MPS")
        else:
            print("[WARN] Cháº¡y CPU â€” cháº­m hÆ¡n GPU Ä‘Ã¡ng ká»ƒ")
    except ImportError:
        print("[FAIL] PyTorch chÆ°a cÃ i. Cháº¡y: pip install -r requirements.txt")
        return 1

    # OpenCV
    try:
        import cv2

        print(f"[OK] OpenCV {cv2.__version__}")
    except ImportError:
        print("[FAIL] OpenCV chÆ°a cÃ i")
        return 1

    # PyAV
    try:
        import av

        print(f"[OK] PyAV {av.__version__}")
    except ImportError:
        print("[FAIL] PyAV chÆ°a cÃ i")
        return 1

    # FFmpeg
    from src.ffmpeg import ffmpeg_has_encoder, find_ffmpeg

    ffmpeg_path = find_ffmpeg("ffmpeg")
    if ffmpeg_path:
        print(f"[OK] FFmpeg cÃ³ sáºµn: {ffmpeg_path}")
        if ffmpeg_has_encoder("h264_nvenc"):
            print("[OK] FFmpeg NVENC: h264_nvenc available for NVIDIA GPU encode")
        else:
            print("[WARN] FFmpeg NVENC: h264_nvenc not found, CPU encode will be used")
    else:
        print("[WARN] FFmpeg chÆ°a cÃ i â€” chá»‰ dÃ¹ng Ä‘Æ°á»£c green_screen / png")

    # Táº£i model
    print("\nÄang táº£i model RVM (láº§n Ä‘áº§u cÃ³ thá»ƒ máº¥t vÃ i phÃºt)...")
    try:
        from src.model import load_rvm_model, get_device

        device = get_device()
        model = load_rvm_model("mobilenetv3", device)
        params = sum(p.numel() for p in model.parameters())
        print(f"[OK] Model mobilenetv3 Ä‘Ã£ sáºµn sÃ ng ({params:,} params) trÃªn {device}")
    except Exception as e:
        print(f"[FAIL] KhÃ´ng táº£i Ä‘Æ°á»£c model: {e}")
        return 1

    print("\n" + "=" * 50)
    print("  Sáº´N SÃ€NG!")
    print("  CLI:  python main.py video.mp4")
    print("  UI:   python app.py")
    print("=" * 50)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

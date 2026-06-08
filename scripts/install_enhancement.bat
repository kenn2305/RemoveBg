@echo off
chcp 65001 >nul
cd /d "%~dp0\.."

echo === Cai dat framework ENHANCEMENT video ===

if not exist "venv\Scripts\activate.bat" (
    echo Chua co venv. Chay install.bat truoc.
    exit /b 1
)

call venv\Scripts\activate.bat
set PYTHONIOENCODING=utf-8

echo.
echo [1/2] Cai thu vien upscale / sharpen / metrics...
python -m pip install -r requirements-enhancement.txt
if errorlevel 1 exit /b 1

echo.
echo [2/2] Kiem tra import...
python -c "import cv2, kornia, onnxruntime, skimage, timm, einops; print('OK', cv2.__version__, hasattr(cv2, 'dnn_superres'))"
if errorlevel 1 exit /b 1

echo.
echo === XONG ===
echo Hau xu ly video:
echo   python scripts\enhance_video.py input.mp4 -o output_enhanced.mp4 --preset balanced --scale 2

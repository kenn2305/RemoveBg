@echo off
chcp 65001 >nul
cd /d "%~dp0\.."

echo === Cai dat tinh nang XOA VAT THE ===

if not exist "venv\Scripts\activate.bat" (
    echo Chua co venv. Chay install.bat truoc.
    exit /b 1
)

call venv\Scripts\activate.bat
set PYTHONIOENCODING=utf-8
set SAM2_BUILD_CUDA=0

echo.
echo [1/4] Pip install SAM 2 + LaMa...
pip install "sam-2 @ git+https://github.com/facebookresearch/sam2.git" hydra-core iopath
if errorlevel 1 (
    echo Loi cai SAM 2. Can Git: winget install Git.Git
    exit /b 1
)
pip install simple-lama-inpainting --no-deps
if errorlevel 1 exit /b 1

echo.
echo [2/4] Tai checkpoint SAM 2...
python scripts\download_sam2_checkpoints.py
if errorlevel 1 exit /b 1

echo.
echo [3/4] Kiem tra import...
python -c "from sam2.build_sam import build_sam2_video_predictor; from simple_lama_inpainting import SimpleLama; print('OK')"
if errorlevel 1 exit /b 1

echo.
echo [4/4] ProPainter (tuy chon, chua tu dong cai)...
echo   Clone: git clone https://github.com/sczhou/ProPainter models\ProPainter
echo   Tai weight theo huong dan trong repo ProPainter.

echo.
echo === XONG ===
echo Chay UI: run_ui.bat  ^(tab Xoa vat the^)
echo CLI: run_cli.bat video.mp4 --mode remove_object --box 100,120,250,310 -o out.mp4

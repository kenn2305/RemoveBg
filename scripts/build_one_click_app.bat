@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0\.."

echo ============================================================
echo   BUILD TOOL XOA NEN VIDEO - ONE CLICK
echo ============================================================

where py >nul 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay Python launcher ^(py^). Hay cai Python 3.13 truoc.
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo.
    echo [1/6] Tao moi venv...
    py -3.13 -m venv venv
    if errorlevel 1 exit /b 1
) else (
    echo.
    echo [1/6] Da co venv.
)

call venv\Scripts\activate.bat
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set SAM2_BUILD_CUDA=0

echo.
echo [2/6] Nang cap pip va cai thu vien chinh...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo.
echo [3/6] Cai thu vien enhancement...
python -m pip install -r requirements-enhancement.txt
if errorlevel 1 exit /b 1

echo.
echo [4/6] Cai SAM 2 + LaMa neu chua co...
python -c "from sam2.build_sam import build_sam2_video_predictor; from simple_lama_inpainting import SimpleLama; print('object removal OK')" >nul 2>nul
if errorlevel 1 (
    where git >nul 2>nul
    if errorlevel 1 (
        echo [CANH BAO] Chua co Git nen khong cai duoc SAM 2 tu GitHub.
        echo [CANH BAO] App van build duoc, nhung tab SAM 2 can chay scripts\install_object_removal.bat sau khi cai Git.
    ) else (
        python -m pip install "sam-2 @ git+https://github.com/facebookresearch/sam2.git" hydra-core iopath
        if errorlevel 1 exit /b 1
        python -m pip install simple-lama-inpainting --no-deps
        if errorlevel 1 exit /b 1
        python -m pip install fire==0.7.1 termcolor
        if errorlevel 1 exit /b 1
        python scripts\download_sam2_checkpoints.py
        if errorlevel 1 exit /b 1
    )
) else (
    echo Da co SAM 2 + LaMa.
)

echo.
echo [5/6] Build app bang PyInstaller...
python -m pip install --upgrade pyinstaller
if errorlevel 1 exit /b 1
python -m PyInstaller --noconfirm --clean ToolXoaNenVideo.spec
if errorlevel 1 exit /b 1

echo.
echo [6/6] Copy models va tao launcher...
if exist "models" (
    if not exist "dist\ToolRemoveBG\models" mkdir "dist\ToolRemoveBG\models"
    xcopy "models" "dist\ToolRemoveBG\models" /E /I /Y >nul
)
if not exist "dist\ToolRemoveBG\output" mkdir "dist\ToolRemoveBG\output"

(
    echo @echo off
    echo cd /d "%%~dp0"
    echo start "" "ToolRemoveBG.exe"
) > "dist\ToolRemoveBG\CHAY_TOOL.bat"

echo.
echo ============================================================
echo   BUILD XONG
echo   Mo app: dist\ToolRemoveBG\ToolRemoveBG.exe
echo   Hoac bam: dist\ToolRemoveBG\CHAY_TOOL.bat
echo ============================================================
endlocal

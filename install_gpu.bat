@echo off
cd /d "%~dp0"

echo =======================================================
echo   NANG CAP PYTORCH HO TRO GPU (CUDA 12.4) CHO WINDOWS
echo =======================================================
echo.

if not exist "venv\Scripts\activate.bat" (
    echo [LOI] Thu muc venv chua duoc tao. Hay chay install.bat truoc!
    pause
    exit /b 1
)

echo Kich hoat moi truong ao (venv)...
call venv\Scripts\activate.bat

echo.
echo [1/3] Dang go bo phien ban PyTorch CPU hien tai...
pip uninstall torch torchvision -y

echo.
echo [2/3] Dang cai dat phien ban PyTorch ho tro GPU (CUDA 12.4)...
echo (Qua trinh nay tai khoang 2GB du lieu, vui long cho...)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

echo.
echo [3/3] Dang chay kiem tra thiet bi...
python scripts\setup_check.py

echo.
echo =======================================================
echo   DA HOAN THANH!
echo   Neu dong trang thai o tren hien [OK] CUDA: [Ten card cua ban]
echo   Thi ban co the mo lai tool (run_ui.bat) va su dung toc do GPU.
echo =======================================================
pause

@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo === Cai dat Tool Xoa Nen Video ===

py -3.13 -m venv venv
if errorlevel 1 (
    echo Loi: Can Python 3.13. Tai tu python.org
    exit /b 1
)

call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
set PYTHONIOENCODING=utf-8
python scripts\setup_check.py

echo.
echo Xong! Chay: run_ui.bat hoac run_cli.bat
echo Neu muon tao file exe: build_app.bat

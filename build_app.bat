@echo off
chcp 65001 >nul
cd /d "%~dp0"

call scripts\build_one_click_app.bat

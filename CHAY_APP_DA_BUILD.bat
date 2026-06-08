@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "dist\ToolXoaNenVideo\ToolXoaNenVideo.exe" (
    echo Chua co app da build.
    echo Hay bam build_app.bat truoc.
    pause
    exit /b 1
)

start "" "dist\ToolXoaNenVideo\ToolXoaNenVideo.exe"

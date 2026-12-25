@echo off
setlocal
set "demo_root=%~dp0"
if not exist "%demo_root%.venv-win\Scripts\pythonw.exe" (
    echo The demo environment is missing. See README.md for setup instructions.
    pause
    exit /b 1
)
start "" "%demo_root%.venv-win\Scripts\pythonw.exe" "%demo_root%sam2_gui.py" %*

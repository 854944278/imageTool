@echo off
REM ============================================================
REM  Build ImageTool.exe (single-file) with PyInstaller
REM  Python env: D:\anaconda3\envs\qtTest  (PyQt6 + OpenCV + numpy)
REM  Output: dist\ImageTool.exe
REM ============================================================
setlocal

set PY=D:\anaconda3\envs\qtTest\python.exe
set PROJECT_DIR=%~dp0

cd /d "%PROJECT_DIR%"

echo [1/3] Cleaning old build artifacts...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

echo [2/3] Running PyInstaller...
"%PY%" -m PyInstaller ImageTool.spec --noconfirm --clean
if errorlevel 1 (
    echo.
    echo BUILD FAILED. See the log above.
    pause
    exit /b 1
)

echo [3/3] Done.
echo Executable: %PROJECT_DIR%dist\ImageTool.exe
dir /b "%PROJECT_DIR%dist"
pause

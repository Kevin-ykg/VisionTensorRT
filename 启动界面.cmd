@echo off
rem Resolve all runtime paths relative to this launcher.
cd /d "%~dp0"
if not exist "src\VisionWpf\bin\Release\net8.0-windows\VisionStudio.exe" (
    echo Please build the project first: python tools\build.py
    pause
    exit /b 1
)

rem Use the Release build produced by Visual Studio or tools/build.py.
start "" "src\VisionWpf\bin\Release\net8.0-windows\VisionStudio.exe"

@echo off
rem Double-click this file (Windows). It compiles and runs the demonstration. No commands needed.
rem Needs the g++ compiler (MinGW) on the PATH.
cd /d "%~dp0"
echo Compiling...
g++ -std=c++14 -O2 -Iinclude -DDATA_DIR=\"examples/data\" examples/demo.cpp src/dataset.cpp src/gnb_training.cpp src/gnb_inference.cpp src/gnb_save.cpp src/gnb_load.cpp src/metrics.cpp -o demo.exe
if errorlevel 1 (
  echo.
  echo Compilation failed. Make sure g++ is installed, or open demo_output.txt to see a saved result.
  pause
  exit /b 1
)
demo.exe
echo.
pause

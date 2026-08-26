@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem AIR Suite v1.3.1 reference-environment installer for Windows 10/11.
rem Usage:
rem   install_windows_py39.bat [auto^|cpu^|cu118] [environment_name]

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=auto"
set "ENV_NAME=%~2"
if "%ENV_NAME%"=="" set "ENV_NAME=air_suite_py39"

set "CONDA_ROOT=%USERPROFILE%\miniconda3"
set "CONDA_EXE=%CONDA_ROOT%\Scripts\conda.exe"
set "INSTALLER=%TEMP%\Miniconda3-latest-Windows-x86_64.exe"
set "MINICONDA_URL=https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe"

if /I "%TARGET%"=="auto" (
    where nvidia-smi >nul 2>nul
    if errorlevel 1 (
        set "TARGET=cpu"
    ) else (
        set "TARGET=cu118"
    )
)

if /I not "%TARGET%"=="cpu" if /I not "%TARGET%"=="cu118" (
    echo ERROR: target must be auto, cpu, or cu118.
    exit /b 2
)

echo.
echo ===============================================================
echo AIR Suite v1.3.1 - Python 3.9 reference environment
echo Environment : %ENV_NAME%
echo PyTorch     : %TARGET%
echo ===============================================================
echo.

if not exist "%CONDA_EXE%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
        "$ProgressPreference='SilentlyContinue';" ^
        "Invoke-WebRequest -UseBasicParsing -Uri '%MINICONDA_URL%' -OutFile '%INSTALLER%'"
    if errorlevel 1 exit /b 3
    start /wait "" "%INSTALLER%" /InstallationType=JustMe ^
        /RegisterPython=0 /AddToPath=0 /S /D=%CONDA_ROOT%
    if errorlevel 1 exit /b 4
    del /q "%INSTALLER%" >nul 2>nul
)

if not exist "%CONDA_EXE%" exit /b 5

if exist "%CONDA_ROOT%\envs\%ENV_NAME%\python.exe" (
    "%CONDA_EXE%" install -n "%ENV_NAME%" --override-channels ^
        -c conda-forge python=3.9 pip tk ca-certificates openssl -y
) else (
    "%CONDA_EXE%" create -n "%ENV_NAME%" --override-channels ^
        -c conda-forge python=3.9 pip tk ca-certificates openssl -y
)
if errorlevel 1 exit /b 6

"%CONDA_EXE%" run -n "%ENV_NAME%" python -m pip install --upgrade ^
    "pip<26" "setuptools<76" wheel
if errorlevel 1 exit /b 7

"%CONDA_EXE%" run -n "%ENV_NAME%" python -m pip install --upgrade ^
    numpy==1.24.3 ^
    Pillow==11.3.0 ^
    scipy==1.13.1 ^
    matplotlib==3.9.0 ^
    tifffile==2023.8.12 ^
    psutil==7.0.0 ^
    numba==0.60.0
if errorlevel 1 exit /b 8

if /I "%TARGET%"=="cu118" (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu118"
    set "TORCH_VERSION=2.7.1+cu118"
    set "VISION_VERSION=0.22.1+cu118"
) else (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
    set "TORCH_VERSION=2.7.1"
    set "VISION_VERSION=0.22.1"
)

"%CONDA_EXE%" run -n "%ENV_NAME%" python -m pip install --upgrade ^
    torch==!TORCH_VERSION! torchvision==!VISION_VERSION! ^
    --index-url !TORCH_INDEX!
if errorlevel 1 exit /b 9

"%CONDA_EXE%" run -n "%ENV_NAME%" python -m pip check
if errorlevel 1 exit /b 10

"%CONDA_EXE%" run -n "%ENV_NAME%" python -c ^
    "import sys, tkinter; import numpy, PIL, scipy, matplotlib, tifffile, psutil, numba, torch, torchvision; print('Python:', sys.version); print('NumPy:', numpy.__version__); print('Pillow:', PIL.__version__); print('SciPy:', scipy.__version__); print('Matplotlib:', matplotlib.__version__); print('tifffile:', tifffile.__version__); print('psutil:', psutil.__version__); print('Numba:', numba.__version__); print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA devices:', torch.cuda.device_count())"
if errorlevel 1 exit /b 11

echo.
echo ===============================================================
echo Installation completed.
echo.
echo Activate:
echo   call "%CONDA_ROOT%\Scripts\activate.bat" %ENV_NAME%
echo.
echo Start AIR Suite:
echo   python run_suite.py
echo.
echo Direct starts:
echo   python run_trainer.py
echo   python run_inference.py
echo ===============================================================
echo.
pause
exit /b 0

@echo off
setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
python run_trainer.py %*
if errorlevel 1 pause
endlocal

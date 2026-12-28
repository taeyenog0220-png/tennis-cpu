@echo off
cd /d "%~dp0"
set PYTHONPATH=lib
set OPENBLAS_NUM_THREADS=1
set PYTHONWARNINGS=ignore
if not exist lib\numpy (
  echo Run build.ps1 once first: it installs the libraries into lib.
  exit /b 1
)
set "PY=%LOCALAPPDATA%\Python\pythoncore-3.12-64\python.exe"
if not exist "%PY%" set PY=python
"%PY%" src\game.py %*

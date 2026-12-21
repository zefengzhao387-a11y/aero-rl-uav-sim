@echo off
setlocal
cd /d "%~dp0"
set "SIM_PYTHON=python.exe"
if exist "%USERPROFILE%\miniconda3\envs\yolo_env\python.exe" set "SIM_PYTHON=%USERPROFILE%\miniconda3\envs\yolo_env\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "SIM_PYTHON=%~dp0.venv\Scripts\python.exe"
"%SIM_PYTHON%" -B "%~dp0launch_dashboard.py"
if errorlevel 1 pause
endlocal

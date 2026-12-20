@echo off
rem Use the project's own environment if there is one, otherwise whatever Python is on the PATH.
set "PY=python"
if exist "%USERPROFILE%\venvs\metaforge-web\Scripts\python.exe" set "PY=%USERPROFILE%\venvs\metaforge-web\Scripts\python.exe"
if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
echo Starting the MetaForge web app. When it says "Running on", open http://127.0.0.1:5000
echo Press Ctrl+C in this window to stop it.
"%PY%" "%~dp0app.py"
if errorlevel 1 echo The app did not start. Install the packages first: python -m pip install -r requirements.txt
pause

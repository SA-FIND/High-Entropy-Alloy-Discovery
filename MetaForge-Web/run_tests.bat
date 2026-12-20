@echo off
rem Use the project's own environment if there is one, otherwise whatever Python is on the PATH.
set "PY=python"
if exist "%USERPROFILE%\venvs\metaforge-web\Scripts\python.exe" set "PY=%USERPROFILE%\venvs\metaforge-web\Scripts\python.exe"
if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
cd /d "%~dp0"
echo Web app tests
"%PY%" -m pytest tests
cd ..
echo Library tests
"%PY%" -m pytest tests
pause

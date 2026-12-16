@echo off
setlocal

set "ROOT=%~dp0"
set "PYTHON_EXE="

if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%ROOT%.venv\Scripts\python.exe"
) else (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined PYTHON_EXE set "PYTHON_EXE=%%I"
    )
)

if not defined PYTHON_EXE (
    echo [MorphCore] Error: Could not find .venv\Scripts\python.exe or python on PATH.
    pause
    exit /b 1
)

if defined PYTHONPATH (
    set "PYTHONPATH=%ROOT%python;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%ROOT%python"
)

"%PYTHON_EXE%" "%ROOT%examples\ui_ux_showcase.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [MorphCore] Showcase exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%

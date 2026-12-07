@echo off
setlocal
set "SMC_PYTHON="
call :select_python "%~dp0..\.venv\Scripts\python.exe"
if not defined SMC_PYTHON (
    for /d %%D in ("%~dp0..\..\*V5.5-PyMC-NUTS-QMC") do call :select_python "%%~fD\.venv-phase0\Scripts\python.exe"
)
if not defined SMC_PYTHON (
    >&2 echo PyMC 6.4.0 was not found. See README.md to create the project .venv.
    exit /b 1
)
set "PYTHONIOENCODING=utf-8"
"%SMC_PYTHON%" -B %*
exit /b %ERRORLEVEL%

:select_python
if defined SMC_PYTHON exit /b 0
if not exist "%~1" exit /b 0
"%~1" -B -c "from importlib.metadata import version; import sys; sys.exit(version('pymc') != '6.4.0')" >nul 2>nul
if not errorlevel 1 set "SMC_PYTHON=%~1"
exit /b 0

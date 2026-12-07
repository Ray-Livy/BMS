@echo off
setlocal
if not defined MS_SMC_PYTHON set "MS_SMC_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%MS_SMC_PYTHON%" (
    >&2 echo Create the local MS-SMC Python 3.12 environment as documented in README.md.
    exit /b 1
)
set "PYTHONIOENCODING=utf-8"
"%MS_SMC_PYTHON%" -B %*
exit /b %ERRORLEVEL%

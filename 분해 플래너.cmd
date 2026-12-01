@echo off
setlocal
set "PYW=C:\dev\disassembly_codex_ready_v2\.venv-orchestrator\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo The project's Windows Python could not be found.
  pause
  exit /b 1
)
if "%~1"=="" (
  start "" "%PYW%" -B "%~dp0tools\disassembly_desktop.py"
) else (
  start "" "%PYW%" -B "%~dp0tools\disassembly_desktop.py" "%~1"
)

@echo off
setlocal

cd /d "%~dp0"

if not exist ".\.venv\Scripts\activate.bat" (
  echo [ERROR] .venv not found. Please create/install environment first.
  exit /b 1
)

if exist ".\tools\platform-tools\adb.exe" (
  set "PATH=%CD%\tools\platform-tools;%PATH%"
) else (
  set "PATH=E:\adb\platform-tools;%PATH%"
)

set "PYTHONIOENCODING=utf-8"
set "PHONE_AGENT_BASE_URL=https://open.bigmodel.cn/api/paas/v4"
set "PHONE_AGENT_MODEL=autoglm-phone"

if "%PHONE_AGENT_API_KEY%"=="" (
  set /p PHONE_AGENT_API_KEY=[INPUT] Enter PHONE_AGENT_API_KEY:
)

if "%PHONE_AGENT_API_KEY%"=="" (
  echo [ERROR] PHONE_AGENT_API_KEY is empty.
  exit /b 1
)

call ".\.venv\Scripts\activate.bat"

echo [INFO] Entering interactive mode...
python main.py

endlocal

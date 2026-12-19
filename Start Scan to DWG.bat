@echo off
rem Scan to DWG - first run sets everything up, later runs just start it.
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
if not exist ".venv\Scripts\python.exe" (
  echo Setting up for the first time. This takes a few minutes...
  %PY% -m venv .venv || goto nopython
)
set VPY=.venv\Scripts\python.exe
if not exist ".venv\ready.txt" (
  "%VPY%" -m pip install --upgrade pip
  "%VPY%" -m pip install -r requirements.txt || goto failed
  "%VPY%" -m pip install -r requirements-ocr.txt || echo Reading text on scanned pages is not available; everything else works.
  echo ok> ".venv\ready.txt"
)
echo Starting Scan to DWG at http://127.0.0.1:8000  (close this window to stop it)
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000"
cd backend
"..\%VPY%" -m uvicorn app:app --host 127.0.0.1 --port 8000
goto end
:nopython
echo Python 3.10 or newer is needed. Get it from https://www.python.org/downloads/ (tick "Add python.exe to PATH").
pause
goto end
:failed
echo Setup did not finish. Check the internet connection and run this file again.
rmdir /s /q .venv
pause
:end

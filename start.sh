#!/bin/sh
# Scan to DWG for macOS / Linux: first run sets everything up, later runs just start it.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv || exit 1; fi
if [ ! -f .venv/ready.txt ]; then
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || exit 1
  .venv/bin/python -m pip install -r requirements-ocr.txt || echo "Reading text on scanned pages is not available; everything else works."
  echo ok > .venv/ready.txt
fi
echo "Open http://127.0.0.1:8000"
cd backend && exec ../.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000

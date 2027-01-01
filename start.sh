#!/usr/bin/env bash
# Linux/macOS launcher (the project targets Windows, but runs anywhere Python + OpenCV run)
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
fi
[ -f models/face_recognition_sface_2021dec.onnx ] && [ -f models/face_detection_yunet_2023mar.onnx ] \
  || .venv/bin/python scripts/download_models.py
exec .venv/bin/python run.py "$@"

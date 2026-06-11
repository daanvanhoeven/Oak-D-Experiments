#!/usr/bin/env bash
set -e

python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# depthai-nodes pulls in opencv-python-headless; replace it with the GUI build
pip uninstall -y opencv-python-headless 2>/dev/null || true
pip install --force-reinstall "opencv-python~=4.10.0"

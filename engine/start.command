#!/bin/bash
set -e
cd "$(dirname "$0")"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install 'git+https://github.com/openai/shap-e.git'
python app.py

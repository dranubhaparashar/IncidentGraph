#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/generate_synthetic.py
python scripts/benchmark.py
uvicorn app.api:app --host 0.0.0.0 --port 8000 &
streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0

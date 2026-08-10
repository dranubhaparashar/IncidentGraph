$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "Starting GaitAI IncidentGraph setup..." -ForegroundColor Cyan

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.11 -m venv .venv
}

& ".venv\Scripts\python.exe" -m pip install --upgrade pip
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt

if (-not (Test-Path "data\synthetic_demo\manifest.json")) {
    & ".venv\Scripts\python.exe" scripts\generate_synthetic.py
}

& ".venv\Scripts\python.exe" scripts\benchmark.py

Start-Process powershell -ArgumentList '-NoExit', '-Command', "Set-Location '$Root'; & '.venv\Scripts\python.exe' -m uvicorn app.api:app --reload --port 8000"
Start-Process powershell -ArgumentList '-NoExit', '-Command', "Set-Location '$Root'; & '.venv\Scripts\python.exe' -m streamlit run app\dashboard.py --server.port 8501"

Write-Host "API:       http://localhost:8000/docs" -ForegroundColor Green
Write-Host "Dashboard: http://localhost:8501" -ForegroundColor Green

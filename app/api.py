from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("INCIDENTGRAPH_DATA_DIR", ROOT / "data" / "synthetic_demo"))
OUTPUT_DIR = Path(os.getenv("INCIDENTGRAPH_OUTPUT_DIR", ROOT / "outputs"))
UPLOAD_DIR = Path(os.getenv("INCIDENTGRAPH_UPLOAD_DIR", ROOT / "data" / "uploads"))

app = FastAPI(
    title="GaitAI IncidentGraph API",
    description="Evidence-grounded multi-camera incident reconstruction API.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_json(path: Path):
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "incidentgraph-api"}


@app.get("/manifest")
def manifest():
    return _load_json(DATA_DIR / "manifest.json")


@app.get("/incidents")
def incidents() -> list[str]:
    truth = _load_json(DATA_DIR / "ground_truth.json")
    return sorted(truth)


@app.get("/incidents/{incident_id}/graph")
def incident_graph(incident_id: str, method: str = "incidentgraph_fusion"):
    path = OUTPUT_DIR / "graphs" / method / f"{incident_id}.json"
    return _load_json(path)


@app.get("/benchmark")
def benchmark():
    path = OUTPUT_DIR / "benchmark_summary.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run scripts/benchmark.py first")
    return pd.read_csv(path).round(6).to_dict(orient="records")


@app.get("/evidence/{incident_id}/{filename}")
def evidence(incident_id: str, filename: str):
    path = (DATA_DIR / "evidence" / incident_id / filename).resolve()
    allowed = (DATA_DIR / "evidence" / incident_id).resolve()
    if allowed not in path.parents or not path.exists():
        raise HTTPException(status_code=404, detail="Evidence not found")
    return FileResponse(path)


@app.post("/cases/{case_id}/upload")
def upload_case_evidence(case_id: str, file: UploadFile = File(...)):
    safe_name = Path(file.filename or "evidence.bin").name
    target_dir = UPLOAD_DIR / case_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / safe_name
    with target.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    return {
        "case_id": case_id,
        "filename": safe_name,
        "bytes": target.stat().st_size,
        "status": "stored",
        "note": "Run a dataset adapter or detector plug-in to create observations before reconstruction.",
    }

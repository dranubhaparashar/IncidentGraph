# GaitAI SecureVision IncidentGraph

**IncidentGraph: Provenance-Preserving Heterogeneous Fusion for Uncertainty-Aware Multi-Camera Incident Reconstruction**

This repository is a runnable research and product MVP for reconstructing surveillance incidents from incomplete, asynchronous, multimodal, and contradictory evidence.

It does not merely generate a narrative. It produces a structured incident graph in which every event edge includes evidence provenance, confidence, time, source camera, and unresolved alternatives.

## What the system does

1. Loads multi-camera observations and event proposals.
2. Associates people, objects, and vehicles across cameras.
3. corrects heterogeneous modality and camera-clock effects.
4. Constructs subject–relation–object incident edges.
5. Detects competing claims and preserves alternatives.
6. Represents sensor gaps instead of treating absence as negative evidence.
7. Produces a timeline, evidence-linked graph, API, and dashboard.
8. Benchmarks four reconstruction methods.

## Included deliverables

- FastAPI backend
- Streamlit investigation dashboard
- IncidentGraph-Synth generated dataset
- RGB, thermal, and depth synthetic evidence
- Multi-camera demo MP4 clips
- Ground-truth incident graphs
- Missing-evidence and contradictory-evidence annotations
- Four benchmark methods
- Benchmark metrics and completed results
- MEVA bounded AWS downloader
- CUVA Hugging Face downloader
- WILDTRACK converter
- MTMMC COCO converter and access-request email template
- Docker and native Windows launchers
- Tests and research documentation

## Important status

The bundled benchmark is **synthetic** and is intended to verify the complete software and evaluation flow. Its scores are not publication results.

The large literature datasets are not redistributed in this ZIP:

- MEVA is public on AWS Open Data, but the current release is hundreds of gigabytes. The included downloader imposes a size limit by default.
- CUVA annotations and selected video archives can be downloaded using the included Hugging Face script.
- MTMMC requires author approval and a signed agreement. The repository does not bypass that process.
- WILDTRACK must be downloaded from its official source; the included adapter converts a local approved copy.

## Windows quick start

Open PowerShell inside the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1
```

The script creates a Python 3.11 environment, installs dependencies, regenerates the benchmark if needed, runs the benchmark, and launches:

- Dashboard: `http://localhost:8501`
- API documentation: `http://localhost:8000/docs`

## Manual execution

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\generate_synthetic.py
.\.venv\Scripts\python.exe scripts\benchmark.py
```

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --reload --port 8000
```

Start the dashboard in another terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\dashboard.py --server.port 8501
```

## Docker

```powershell
docker compose up --build
```

## Synthetic dataset layout

```text
data/synthetic_demo/
├── manifest.json
├── cameras.json
├── observations.jsonl
├── event_proposals.jsonl
├── missing_evidence.jsonl
├── contradictions.jsonl
├── ground_truth.json
├── evidence/
└── videos/
```

Each observation contains:

- incident and camera identifiers
- modality
- local track identifier
- entity type
- local start/end times
- world-space location
- appearance representation
- quality
- evidence path
- hidden ground-truth entity identifier for evaluation only

## Benchmark methods

| Method | Purpose |
|---|---|
| `time_only` | Links evidence primarily through temporal proximity |
| `appearance_only` | Cross-camera linking through appearance similarity |
| `naive_fusion` | Fixed weighted appearance, time, and space fusion |
| `incidentgraph_fusion` | Modality correction, reliability weighting, provenance, conflict detection, and missing-evidence representation |

## Metrics

- Pairwise entity-association precision, recall, and F1
- Incident-edge precision, recall, and F1
- Temporal-order accuracy
- Contradiction-detection F1
- Missing-evidence F1
- Provenance coverage
- Expected calibration error
- Brier score
- Diagnostic graph score

Completed results are in:

```text
outputs/benchmark_summary.csv
outputs/benchmark_by_incident.csv
outputs/benchmark_report.md
outputs/graphs/
```

## Download a bounded MEVA sample

First list a small number of public S3 keys:

```powershell
.\.venv\Scripts\python.exe scripts\download_meva.py --list-only --max-files 30
```

Then choose a focused prefix and download under a safety limit:

```powershell
.\.venv\Scripts\python.exe scripts\download_meva.py `
  --prefix "<PREFIX_FROM_LISTING>" `
  --max-files 10 `
  --max-gb 2
```

Do not run an unrestricted download unless you intentionally have hundreds of gigabytes of storage.

## Download CUVA

Annotations:

```powershell
.\.venv\Scripts\python.exe scripts\download_cuva.py --split test
```

Annotations plus one video archive:

```powershell
.\.venv\Scripts\python.exe scripts\download_cuva.py --split test --video-group 0
```

CUVA is non-commercial and share-alike licensed. Review the official license before use.

## MTMMC access

MTMMC requires a signed agreement and direct approval from its maintainers. Use:

```text
scripts/mtmmc_request_email.txt
```

After receiving authorized access, convert the COCO annotation file:

```powershell
.\.venv\Scripts\python.exe scripts\convert_dataset.py mtmmc `
  path\to\annotations.json `
  path\to\MTMMC `
  data\converted\mtmmc_records.jsonl
```

## WILDTRACK conversion

After downloading WILDTRACK from the official source:

```powershell
.\.venv\Scripts\python.exe scripts\convert_dataset.py wildtrack `
  path\to\WILDTRACK `
  data\converted\wildtrack_records.jsonl
```

## Research boundary

The current model is a transparent, classical benchmark designed to validate the task formulation and software interfaces. A Transactions submission will require learned modules for:

- entity fusion across RGB and thermal tracks
- cross-camera clock alignment
- event proposal generation
- uncertainty calibration
- contradiction resolution
- provenance faithfulness
- alternative-hypothesis ranking

The benchmark and dashboard are designed so these modules can replace the baseline components without changing the dataset or evaluation interfaces.

## Ethics and deployment

IncidentGraph should be used only on lawfully acquired footage with defined access, retention, and review controls. Outputs are hypotheses for human investigation—not declarations of guilt, intent, or identity.

---

## Real MEVA + deep-learning branch

The repository now contains an actual public-MEVA annotation parser, bounded annotated-video downloader, actor-centric manifest builder, R3D-18 training pipeline, and held-out evaluation. Start with:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_deep_windows.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\run_real_meva_pipeline.ps1 -MaxVideos 40 -MaxGB 15 -Epochs 20 -BatchSize 4
```

Read [`docs/REAL_MEVA_AND_DEEP_TRAINING.md`](docs/REAL_MEVA_AND_DEEP_TRAINING.md) before running it. The 12 clips previously downloaded from `drop-4-hadcv22` remain useful for ingestion tests, but the final annotated benchmark must use exact videos selected from the official MEVA annotation repository.

### Cross-camera entity association with MEVID

MEVID support adds a video ReID training and evaluation branch. See [`docs/MEVID_ENTITY_ASSOCIATION.md`](docs/MEVID_ENTITY_ASSOCIATION.md). The official crop packages total tens of gigabytes, so the downloader requires an explicit `--max-gb` increase.

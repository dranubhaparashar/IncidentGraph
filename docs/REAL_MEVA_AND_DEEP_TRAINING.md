# Real MEVA Benchmark and Deep-Learning Training

## What this upgrade adds

The original repository benchmarked transparent fusion rules on `IncidentGraph-Synth`. This upgrade adds a real-data branch that:

1. clones the official MEVA annotation repository;
2. parses the three-file Kitware/KPF annotation format (`activities`, `geom`, `types`);
3. downloads only videos with public annotations from `drops-123-r13` or `updates-r13`;
4. constructs actor-centric activity clips with preserved frame and bounding-box provenance;
5. fine-tunes a Kinetics-pretrained R3D-18 video model;
6. evaluates held-out real MEVA samples with accuracy, macro-F1, macro-mAP, ECE and Brier score.

## Important correction about the existing 12 videos

The previously downloaded files are under `drop-4-hadcv22`. That release is for the HADCV22 challenge and is not the training subset selected by the public MEVA activity annotations. Keep those clips for ingestion testing, but do not use them as the final annotated training benchmark. The new downloader selects exact filenames from the public annotation repository and retrieves their matching `drops-123-r13`/`updates-r13` videos.

## Windows commands

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_deep_windows.ps1
```

Verify GPU support:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Run a bounded real-data pipeline:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_real_meva_pipeline.ps1 `
  -MaxVideos 40 `
  -MaxGB 15 `
  -Epochs 20 `
  -BatchSize 4
```

The first run can take substantial time because it clones annotations, downloads annotated videos, extracts clips on demand and fine-tunes a 3D CNN.

## Manual commands

### 1. Obtain annotations

```powershell
.\.venv\Scripts\python.exe .\scripts\download_meva_annotations.py
```

### 2. Inventory classes

```powershell
$ann = ".\data\external\meva-annotations\annotation\DIVA-phase-2\MEVA\kitware-meva-training"
.\.venv\Scripts\python.exe .\scripts\inventory_meva_annotations.py $ann
```

### 3. Download matching annotated videos

```powershell
.\.venv\Scripts\python.exe .\scripts\download_meva_annotated_subset.py $ann `
  --output .\data\external\meva-annotated `
  --max-videos 40 `
  --max-gb 15
```

Use `--dry-run` first to inspect the selection without downloading.

### 4. Build the activity manifest

```powershell
.\.venv\Scripts\python.exe .\scripts\build_meva_activity_manifest.py $ann `
  .\data\external\meva-annotated `
  --output .\data\processed\meva_activity `
  --min-class-count 8
```

### 5. Train the deep model

```powershell
.\.venv\Scripts\python.exe .\scripts\train_meva_activity.py `
  --manifest .\data\processed\meva_activity\manifest.jsonl `
  --labels .\data\processed\meva_activity\labels.json `
  --output .\outputs\meva_activity `
  --epochs 20 `
  --batch-size 4
```

### 6. Evaluate the held-out split

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate_meva_activity.py `
  --manifest .\data\processed\meva_activity\manifest.jsonl `
  --checkpoint .\outputs\meva_activity\best.pt `
  --split test `
  --output .\outputs\meva_activity\evaluation
```

## Outputs

```text
outputs/meva_activity/
├── best.pt
├── last.pt
├── history.csv
├── config.json
└── evaluation/
    ├── metrics.json
    ├── predictions.csv
    ├── classification_report.csv
    ├── confusion_matrix.csv
    └── report.md
```

## What this result proves

This branch produces a genuine deep-learning benchmark on public, real MEVA activity annotations. It replaces the `Deep-learning training ✗` item and partially replaces `Real MEVA benchmark ✗` with a real actor-tube activity-recognition benchmark.

It does **not yet** prove full end-to-end multi-camera incident reconstruction. A final paper must additionally evaluate:

- cross-camera identity association, preferably with MEVID or MTMMC;
- temporal activity localization on untrimmed video, not only annotated actor tubes;
- multi-camera graph reconstruction on a curated set with global entity and event correspondences;
- uncertainty and contradiction tests on real evidence.

The paper must report these stages separately rather than presenting clip classification as complete incident reconstruction.

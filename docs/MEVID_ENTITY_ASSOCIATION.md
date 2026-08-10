# MEVID Cross-Camera Entity Association

Incident reconstruction needs a learned cross-camera entity-association component in addition to MEVA activity recognition. MEVID supplies global person identities across 8,092 tracklets, 33 camera views and multiple outfits.

## Download metadata only

```powershell
.\.venv\Scripts\python.exe .\scripts\download_mevid.py --packages metadata --max-gb 2 --extract
```

## Download track crops

The official train and test crop packages are large. Increase the safety limit explicitly:

```powershell
.\.venv\Scripts\python.exe .\scripts\download_mevid.py `
  --packages train test `
  --max-gb 50 `
  --extract
```

Expected extracted structure:

```text
data/external/mevid/
├── bbox_train/
├── bbox_test/
├── track_train_info.txt
├── track_test_info.txt
├── train_name.txt
├── test_name.txt
└── query_IDX.txt
```

## Train the video ReID model

```powershell
.\.venv\Scripts\python.exe .\scripts\train_mevid_reid.py `
  --root .\data\external\mevid `
  --output .\outputs\mevid_reid `
  --epochs 20 `
  --batch-size 8
```

## Evaluate query/gallery retrieval

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate_mevid_reid.py `
  --root .\data\external\mevid `
  --checkpoint .\outputs\mevid_reid\last.pt `
  --output .\outputs\mevid_reid\evaluation
```

The evaluator reports mAP and Top-1/5/10/20 CMC values and excludes same-identity/same-camera gallery tracks for each query.

## Research role

- MEVA activity model: predicts evidence-level event labels.
- MEVID ReID model: links person evidence across cameras.
- IncidentGraph fusion: combines linked entities, activity proposals, time, camera and provenance into an incident graph.

These component benchmarks must be reported separately and then joined in a curated end-to-end graph benchmark.

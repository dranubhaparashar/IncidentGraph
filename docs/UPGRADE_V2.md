# IncidentGraph V2 Upgrade

This upgrade replaces two placeholders:

- `Deep-learning training ✗` becomes a runnable R3D-18 MEVA activity-training pipeline.
- `Real MEVA benchmark ✗` becomes a held-out real-data actor-tube activity benchmark, plus a MEVID cross-camera ReID branch.

## Preserve your existing downloads

Your current `data/external/meva/drop-4-hadcv22` folder can remain in place. The V2 scripts create separate folders:

```text
data/external/meva-annotations/
data/external/meva-annotated/
data/external/mevid/
```

The old 12 HADCV22 clips are not deleted, but they are not selected for the final annotated training benchmark.

## First commands after copying the upgrade

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
powershell -ExecutionPolicy Bypass -File .\scripts\install_deep_windows.ps1
```

Then run a dry download plan:

```powershell
.\.venv\Scripts\python.exe .\scripts\download_meva_annotations.py
$ann = ".\data\external\meva-annotations\annotation\DIVA-phase-2\MEVA\kitware-meva-training"
.\.venv\Scripts\python.exe .\scripts\inventory_meva_annotations.py $ann
.\.venv\Scripts\python.exe .\scripts\download_meva_annotated_subset.py $ann --max-videos 20 --max-gb 8 --dry-run
```

Remove `--dry-run` once the listed videos and size are acceptable.

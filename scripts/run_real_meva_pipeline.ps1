param(
    [string]$AnnotationRoot = ".\data\external\meva-annotations\annotation\DIVA-phase-2\MEVA\kitware-meva-training",
    [string]$VideoRoot = ".\data\external\meva-annotated",
    [int]$MaxVideos = 40,
    [double]$MaxGB = 15,
    [int]$Epochs = 20,
    [int]$BatchSize = 4
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Virtual environment not found. Run scripts\run_windows.ps1 first."
}

if (-not (Test-Path $AnnotationRoot)) {
    & $Python .\scripts\download_meva_annotations.py
}

& $Python .\scripts\inventory_meva_annotations.py $AnnotationRoot
& $Python .\scripts\download_meva_annotated_subset.py $AnnotationRoot `
    --output $VideoRoot `
    --max-videos $MaxVideos `
    --max-gb $MaxGB
& $Python .\scripts\build_meva_activity_manifest.py $AnnotationRoot $VideoRoot `
    --output .\data\processed\meva_activity `
    --min-class-count 8

& $Python .\scripts\train_meva_activity.py `
    --manifest .\data\processed\meva_activity\manifest.jsonl `
    --labels .\data\processed\meva_activity\labels.json `
    --output .\outputs\meva_activity `
    --epochs $Epochs `
    --batch-size $BatchSize

& $Python .\scripts\evaluate_meva_activity.py `
    --manifest .\data\processed\meva_activity\manifest.jsonl `
    --checkpoint .\outputs\meva_activity\best.pt `
    --split test `
    --output .\outputs\meva_activity\evaluation

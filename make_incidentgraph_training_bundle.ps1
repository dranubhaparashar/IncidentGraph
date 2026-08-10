param(
    [string]$ProjectRoot = (Get-Location).Path,
    [string]$OutputZip = "",
    [bool]$IncludeReferencedMedia = $true
)

$ErrorActionPreference = "Stop"

function Copy-DirectoryPreservingName {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$DestinationRoot
    )

    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        throw "Required directory not found: $Source"
    }

    $name = Split-Path -Leaf $Source
    $destination = Join-Path $DestinationRoot $name
    Copy-Item -LiteralPath $Source -Destination $destination -Recurse -Force
}

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path

if ([string]::IsNullOrWhiteSpace($OutputZip)) {
    $OutputZip = Join-Path $ProjectRoot "gaitai_incidentgraph_training_bundle.zip"
}
$OutputZip = [System.IO.Path]::GetFullPath($OutputZip)

$requiredDirectories = @(
    "incidentgraph",
    "scripts"
)

$requiredFiles = @(
    "requirements.txt",
    "data\processed\meva_activity\manifest.jsonl",
    "data\processed\meva_activity\labels.json"
)

foreach ($relativePath in $requiredDirectories) {
    $fullPath = Join-Path $ProjectRoot $relativePath
    if (-not (Test-Path -LiteralPath $fullPath -PathType Container)) {
        throw "Required directory is missing: $fullPath"
    }
}

foreach ($relativePath in $requiredFiles) {
    $fullPath = Join-Path $ProjectRoot $relativePath
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        throw "Required file is missing: $fullPath"
    }
}

$configDirectories = @()
foreach ($candidate in @("configs", "config")) {
    $candidatePath = Join-Path $ProjectRoot $candidate
    if (Test-Path -LiteralPath $candidatePath -PathType Container) {
        $configDirectories += $candidatePath
    }
}

if ($configDirectories.Count -eq 0) {
    Write-Warning "Neither 'configs' nor 'config' exists. The bundle will be created without a configuration directory."
}

$stagingRoot = Join-Path ([System.IO.Path]::GetTempPath()) (
    "gaitai_training_bundle_" + [Guid]::NewGuid().ToString("N")
)

try {
    New-Item -ItemType Directory -Path $stagingRoot -Force | Out-Null

    Write-Host "Copying source code..."
    foreach ($relativePath in $requiredDirectories) {
        Copy-DirectoryPreservingName `
            -Source (Join-Path $ProjectRoot $relativePath) `
            -DestinationRoot $stagingRoot
    }

    foreach ($configPath in $configDirectories) {
        Copy-DirectoryPreservingName `
            -Source $configPath `
            -DestinationRoot $stagingRoot
    }

    Copy-Item `
        -LiteralPath (Join-Path $ProjectRoot "requirements.txt") `
        -Destination (Join-Path $stagingRoot "requirements.txt") `
        -Force

    $targetManifestDirectory = Join-Path $stagingRoot "data\processed\meva_activity"
    New-Item -ItemType Directory -Path $targetManifestDirectory -Force | Out-Null

    Copy-Item `
        -LiteralPath (Join-Path $ProjectRoot "data\processed\meva_activity\labels.json") `
        -Destination (Join-Path $targetManifestDirectory "labels.json") `
        -Force

    $sourceManifest = Join-Path $ProjectRoot "data\processed\meva_activity\manifest.jsonl"
    $targetManifest = Join-Path $targetManifestDirectory "manifest.jsonl"

    if ($IncludeReferencedMedia) {
        Write-Host "Scanning manifest and bundling referenced media/data files..."

        $pythonExe = $null
        $pythonPrefixArguments = @()

        $venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
            $pythonExe = $venvPython
        }
        elseif (Get-Command python -ErrorAction SilentlyContinue) {
            $pythonExe = (Get-Command python).Source
        }
        elseif (Get-Command py -ErrorAction SilentlyContinue) {
            $pythonExe = (Get-Command py).Source
            $pythonPrefixArguments = @("-3")
        }
        else {
            throw "Python was not found. Install Python or ensure .venv\Scripts\python.exe exists."
        }

        $helperPath = Join-Path $stagingRoot "_bundle_manifest_helper.py"

        $pythonCode = @'
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

PATH_EXTENSIONS = {
    ".avi", ".mp4", ".mov", ".mkv", ".webm", ".mpeg", ".mpg",
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    ".npy", ".npz", ".pkl", ".pickle", ".json", ".csv", ".txt"
}

def looks_like_file_reference(value: str) -> bool:
    if not value or len(value) > 4096:
        return False
    path = Path(value)
    return (
        path.suffix.lower() in PATH_EXTENSIONS
        or "/" in value
        or "\\" in value
    )

def resolve_reference(value: str, project_root: Path, manifest_dir: Path) -> Path | None:
    candidate = Path(os.path.expandvars(os.path.expanduser(value)))

    candidates: list[Path] = []
    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.extend([
            project_root / candidate,
            manifest_dir / candidate,
        ])

    for item in candidates:
        try:
            resolved = item.resolve()
        except OSError:
            continue
        if resolved.is_file():
            return resolved
    return None

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--target-manifest", required=True)
    parser.add_argument("--staging-root", required=True)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    source_manifest = Path(args.source_manifest).resolve()
    target_manifest = Path(args.target_manifest).resolve()
    staging_root = Path(args.staging_root).resolve()
    manifest_dir = source_manifest.parent

    media_root = staging_root / "data" / "bundled_media"
    media_root.mkdir(parents=True, exist_ok=True)
    target_manifest.parent.mkdir(parents=True, exist_ok=True)

    copied: dict[str, str] = {}
    missing: set[str] = set()
    record_count = 0

    def bundle_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: bundle_value(item) for key, item in value.items()}

        if isinstance(value, list):
            return [bundle_value(item) for item in value]

        if not isinstance(value, str) or not looks_like_file_reference(value):
            return value

        source = resolve_reference(value, project_root, manifest_dir)
        if source is None:
            if Path(value).suffix.lower() in PATH_EXTENSIONS:
                missing.add(value)
            return value

        source_key = str(source)
        if source_key in copied:
            return copied[source_key]

        digest = hashlib.sha1(source_key.encode("utf-8")).hexdigest()[:12]
        destination_name = f"{digest}_{source.name}"
        destination = media_root / destination_name
        shutil.copy2(source, destination)

        archive_relative = destination.relative_to(staging_root).as_posix()
        copied[source_key] = archive_relative
        return archive_relative

    with source_manifest.open("r", encoding="utf-8-sig") as source_handle, \
         target_manifest.open("w", encoding="utf-8") as target_handle:

        for line_number, raw_line in enumerate(source_handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on manifest line {line_number}: {exc}"
                ) from exc

            bundled_record = bundle_value(record)
            target_handle.write(
                json.dumps(bundled_record, ensure_ascii=False) + "\n"
            )
            record_count += 1

    info = {
        "record_count": record_count,
        "bundled_file_count": len(copied),
        "missing_reference_count": len(missing),
        "missing_references": sorted(missing),
        "manifest_paths_rewritten": True,
        "manifest_path_inside_bundle": "data/processed/meva_activity/manifest.jsonl",
    }

    with (staging_root / "bundle_info.json").open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)

    print(json.dumps(info, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
'@

        Set-Content `
            -LiteralPath $helperPath `
            -Value $pythonCode `
            -Encoding UTF8

        & $pythonExe @pythonPrefixArguments $helperPath `
            --project-root $ProjectRoot `
            --source-manifest $sourceManifest `
            --target-manifest $targetManifest `
            --staging-root $stagingRoot

        if ($LASTEXITCODE -ne 0) {
            throw "Manifest/media bundling failed with exit code $LASTEXITCODE."
        }

        Remove-Item -LiteralPath $helperPath -Force
    }
    else {
        Copy-Item `
            -LiteralPath $sourceManifest `
            -Destination $targetManifest `
            -Force

        $bundleInfo = @{
            record_count = $null
            bundled_file_count = 0
            missing_reference_count = $null
            missing_references = @()
            manifest_paths_rewritten = $false
            manifest_path_inside_bundle = "data/processed/meva_activity/manifest.jsonl"
        }

        $bundleInfo |
            ConvertTo-Json -Depth 5 |
            Set-Content `
                -LiteralPath (Join-Path $stagingRoot "bundle_info.json") `
                -Encoding UTF8
    }

    $readme = @"
GaitAI IncidentGraph Training Bundle
====================================

Created from:
$ProjectRoot

Main contents:
- incidentgraph/
- scripts/
- configs/ or config/ when present
- requirements.txt
- data/processed/meva_activity/manifest.jsonl
- data/processed/meva_activity/labels.json
- data/bundled_media/ when referenced files were included
- bundle_info.json

The manifest inside this ZIP has its existing file references rewritten to:
data/bundled_media/<unique-file-name>

Run training from the extracted ZIP root so those relative paths resolve correctly.
"@

    Set-Content `
        -LiteralPath (Join-Path $stagingRoot "README_BUNDLE.txt") `
        -Value $readme `
        -Encoding UTF8

    if (Test-Path -LiteralPath $OutputZip) {
        Remove-Item -LiteralPath $OutputZip -Force
    }

    $outputDirectory = Split-Path -Parent $OutputZip
    if (-not (Test-Path -LiteralPath $outputDirectory)) {
        New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    }

    Write-Host "Creating ZIP..."

    $sevenZip = Get-Command 7z.exe -ErrorAction SilentlyContinue
    $tar = Get-Command tar.exe -ErrorAction SilentlyContinue

    if ($sevenZip) {
        Push-Location $stagingRoot
        try {
            & $sevenZip.Source a -tzip $OutputZip ".\*" -mx=1
            if ($LASTEXITCODE -ne 0) {
                throw "7-Zip failed with exit code $LASTEXITCODE."
            }
        }
        finally {
            Pop-Location
        }
    }
    elseif ($tar) {
        Push-Location $stagingRoot
        try {
            & $tar.Source -a -c -f $OutputZip *
            if ($LASTEXITCODE -ne 0) {
                throw "tar.exe failed with exit code $LASTEXITCODE."
            }
        }
        finally {
            Pop-Location
        }
    }
    else {
        Compress-Archive `
            -Path (Join-Path $stagingRoot "*") `
            -DestinationPath $OutputZip `
            -CompressionLevel Fastest `
            -Force
    }

    $zipItem = Get-Item -LiteralPath $OutputZip

    Write-Host ""
    Write-Host "Bundle created successfully."
    Write-Host "ZIP:  $($zipItem.FullName)"
    Write-Host "Size: $([math]::Round($zipItem.Length / 1GB, 3)) GB"

    $infoPath = Join-Path $stagingRoot "bundle_info.json"
    if (Test-Path -LiteralPath $infoPath) {
        $info = Get-Content -LiteralPath $infoPath -Raw | ConvertFrom-Json
        Write-Host "Manifest records:       $($info.record_count)"
        Write-Host "Bundled referenced files: $($info.bundled_file_count)"
        Write-Host "Missing references:     $($info.missing_reference_count)"
    }
}
finally {
    if (Test-Path -LiteralPath $stagingRoot) {
        Remove-Item -LiteralPath $stagingRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

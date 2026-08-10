param(
    [string]$ProjectRoot = (Get-Location).Path,
    [string]$OutputZip = "",
    [bool]$IncludeReferencedMedia = $true
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path

if ([string]::IsNullOrWhiteSpace($OutputZip)) {
    $OutputZip = Join-Path $ProjectRoot "gaitai_incidentgraph_training_bundle.zip"
}

$OutputZip = [System.IO.Path]::GetFullPath($OutputZip)
$OutputDirectory = Split-Path -Parent $OutputZip

if (-not (Test-Path -LiteralPath $OutputDirectory)) {
    New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
}

# Locate Python. Prefer the project's virtual environment.
$PythonExe = $null
$PythonPrefix = @()

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (Test-Path -LiteralPath $VenvPython -PathType Leaf) {
    $PythonExe = $VenvPython
}
elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonExe = (Get-Command python).Source
}
elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonExe = (Get-Command py).Source
    $PythonPrefix = @("-3")
}
else {
    throw "Python was not found. The project virtual environment or a system Python installation is required."
}

$HelperPath = Join-Path ([System.IO.Path]::GetTempPath()) (
    "gaitai_bundle_zip64_" + [Guid]::NewGuid().ToString("N") + ".py"
)

$PythonCode = @'
import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

PATH_EXTENSIONS = {
    ".avi", ".mp4", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".m4v",
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif",
    ".npy", ".npz", ".pkl", ".pickle", ".json", ".csv", ".txt",
    ".pt", ".pth"
}

ALREADY_COMPRESSED_EXTENSIONS = {
    ".avi", ".mp4", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".m4v",
    ".jpg", ".jpeg", ".png", ".gif", ".npz", ".zip", ".gz", ".bz2", ".xz"
}

SKIP_DIRECTORY_NAMES = {
    "__pycache__", ".git", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".idea", ".vscode"
}

SKIP_FILE_SUFFIXES = {".pyc", ".pyo", ".tmp", ".bak"}


def normalized_arcname(value: str) -> str:
    return value.replace("\\", "/").lstrip("/")


def looks_like_file_reference(value: str) -> bool:
    if not value or len(value) > 4096:
        return False

    suffix = Path(value).suffix.lower()
    return suffix in PATH_EXTENSIONS or "/" in value or "\\" in value


def resolve_reference(value: str, project_root: Path, manifest_dir: Path) -> Path | None:
    expanded = os.path.expandvars(os.path.expanduser(value))
    candidate = Path(expanded)

    candidates: list[Path] = []

    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.extend(
            [
                project_root / candidate,
                manifest_dir / candidate,
            ]
        )

    for item in candidates:
        try:
            resolved = item.resolve()
        except OSError:
            continue

        if resolved.is_file():
            return resolved

    return None


def file_compression(path: Path) -> int:
    if path.suffix.lower() in ALREADY_COMPRESSED_EXTENSIONS:
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED


def add_file(
    archive: zipfile.ZipFile,
    source: Path,
    arcname: str,
) -> None:
    archive.write(
        source,
        arcname=normalized_arcname(arcname),
        compress_type=file_compression(source),
    )


def add_directory(
    archive: zipfile.ZipFile,
    source_root: Path,
    archive_root: str,
) -> int:
    count = 0

    for current_root, directories, filenames in os.walk(source_root):
        directories[:] = [
            name for name in directories
            if name not in SKIP_DIRECTORY_NAMES
        ]

        current_path = Path(current_root)
        relative_directory = current_path.relative_to(source_root)

        for filename in filenames:
            source = current_path / filename

            if source.suffix.lower() in SKIP_FILE_SUFFIXES:
                continue

            relative_file = relative_directory / filename
            arcname = Path(archive_root) / relative_file

            add_file(archive, source, arcname.as_posix())
            count += 1

    return count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a ZIP64 IncidentGraph training bundle without staging media."
    )
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output-zip", required=True)
    parser.add_argument(
        "--include-referenced-media",
        choices=("true", "false"),
        default="true",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    output_zip = Path(args.output_zip).resolve()
    include_media = args.include_referenced_media == "true"

    required_directories = [
        project_root / "incidentgraph",
        project_root / "scripts",
    ]

    required_files = [
        project_root / "requirements.txt",
        project_root / "data" / "processed" / "meva_activity" / "manifest.jsonl",
        project_root / "data" / "processed" / "meva_activity" / "labels.json",
    ]

    for path in required_directories:
        if not path.is_dir():
            raise FileNotFoundError(f"Required directory is missing: {path}")

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required file is missing: {path}")

    config_directories = [
        project_root / name
        for name in ("configs", "config")
        if (project_root / name).is_dir()
    ]

    source_manifest = (
        project_root
        / "data"
        / "processed"
        / "meva_activity"
        / "manifest.jsonl"
    )
    labels_path = (
        project_root
        / "data"
        / "processed"
        / "meva_activity"
        / "labels.json"
    )
    manifest_dir = source_manifest.parent

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    partial_zip = output_zip.with_name(output_zip.name + ".partial")

    for candidate in (partial_zip, output_zip):
        if candidate.exists():
            candidate.unlink()

    copied_media: dict[str, str] = {}
    missing_references: set[str] = set()
    rewritten_records: list[str] = []
    record_count = 0

    def rewrite_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: rewrite_value(item) for key, item in value.items()}

        if isinstance(value, list):
            return [rewrite_value(item) for item in value]

        if not isinstance(value, str) or not looks_like_file_reference(value):
            return value

        source = resolve_reference(value, project_root, manifest_dir)

        if source is None:
            if Path(value).suffix.lower() in PATH_EXTENSIONS:
                missing_references.add(value)
            return value

        source_key = str(source)

        if source_key in copied_media:
            return copied_media[source_key]

        digest = hashlib.sha1(source_key.encode("utf-8")).hexdigest()[:12]
        destination_name = f"{digest}_{source.name}"
        archive_relative = f"data/bundled_media/{destination_name}"

        copied_media[source_key] = archive_relative
        return archive_relative

    print("Reading and validating manifest...", flush=True)

    with source_manifest.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()

            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on manifest line {line_number}: {exc}"
                ) from exc

            rewritten = rewrite_value(record) if include_media else record
            rewritten_records.append(
                json.dumps(rewritten, ensure_ascii=False)
            )
            record_count += 1

    if include_media and missing_references:
        preview = "\n".join(sorted(missing_references)[:20])
        raise FileNotFoundError(
            f"{len(missing_references)} referenced files could not be resolved.\n"
            f"First missing references:\n{preview}"
        )

    referenced_bytes = 0

    if include_media:
        for source_string in copied_media:
            referenced_bytes += Path(source_string).stat().st_size

    usage = shutil.disk_usage(output_zip.parent)
    estimated_required = int(referenced_bytes * 1.05) + (250 * 1024 * 1024)

    print(f"Manifest records: {record_count}", flush=True)
    print(f"Unique referenced files: {len(copied_media) if include_media else 0}", flush=True)
    print(f"Referenced source size: {referenced_bytes / (1024 ** 3):.3f} GB", flush=True)
    print(f"Free space at ZIP destination: {usage.free / (1024 ** 3):.3f} GB", flush=True)

    if include_media and usage.free < estimated_required:
        raise OSError(
            "Insufficient free space at the ZIP destination. "
            f"Approximately {estimated_required / (1024 ** 3):.3f} GB is recommended, "
            f"but only {usage.free / (1024 ** 3):.3f} GB is available. "
            "Set -OutputZip to a drive with more free space."
        )

    source_file_count = 0

    try:
        print("Creating ZIP64 archive directly from source files...", flush=True)

        with zipfile.ZipFile(
            partial_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=1,
            allowZip64=True,
        ) as archive:
            source_file_count += add_directory(
                archive,
                project_root / "incidentgraph",
                "incidentgraph",
            )

            source_file_count += add_directory(
                archive,
                project_root / "scripts",
                "scripts",
            )

            for config_directory in config_directories:
                source_file_count += add_directory(
                    archive,
                    config_directory,
                    config_directory.name,
                )

            add_file(
                archive,
                project_root / "requirements.txt",
                "requirements.txt",
            )
            source_file_count += 1

            add_file(
                archive,
                labels_path,
                "data/processed/meva_activity/labels.json",
            )
            source_file_count += 1

            manifest_text = "\n".join(rewritten_records) + "\n"
            archive.writestr(
                "data/processed/meva_activity/manifest.jsonl",
                manifest_text.encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=1,
            )

            if include_media:
                media_items = list(copied_media.items())
                total_media = len(media_items)

                for index, (source_string, archive_relative) in enumerate(
                    media_items,
                    start=1,
                ):
                    add_file(
                        archive,
                        Path(source_string),
                        archive_relative,
                    )

                    if index == 1 or index % 10 == 0 or index == total_media:
                        print(
                            f"Added media {index}/{total_media}",
                            flush=True,
                        )

            bundle_info = {
                "record_count": record_count,
                "source_code_file_count": source_file_count,
                "bundled_file_count": len(copied_media) if include_media else 0,
                "missing_reference_count": len(missing_references),
                "missing_references": sorted(missing_references),
                "manifest_paths_rewritten": include_media,
                "manifest_path_inside_bundle": (
                    "data/processed/meva_activity/manifest.jsonl"
                ),
                "zip64_enabled": True,
                "temporary_media_copy_created": False,
            }

            archive.writestr(
                "bundle_info.json",
                json.dumps(
                    bundle_info,
                    indent=2,
                    ensure_ascii=False,
                ).encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=1,
            )

            readme = f"""GaitAI IncidentGraph Training Bundle
====================================

Created from:
{project_root}

Contents:
- incidentgraph/
- scripts/
- configs/ and/or config/ when present
- requirements.txt
- data/processed/meva_activity/manifest.jsonl
- data/processed/meva_activity/labels.json
- data/bundled_media/ when referenced files were included
- bundle_info.json

The manifest paths were rewritten to point to files under:
data/bundled_media/

Extract and run from the bundle root so relative paths resolve correctly.
"""

            archive.writestr(
                "README_BUNDLE.txt",
                readme.encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=1,
            )

        print("Verifying ZIP archive...", flush=True)

        with zipfile.ZipFile(partial_zip, mode="r", allowZip64=True) as archive:
            bad_member = archive.testzip()

            if bad_member is not None:
                raise RuntimeError(
                    f"ZIP verification failed at archive member: {bad_member}"
                )

        partial_zip.replace(output_zip)

    except Exception:
        if partial_zip.exists():
            try:
                partial_zip.unlink()
            except OSError:
                pass
        raise

    final_size = output_zip.stat().st_size

    print("", flush=True)
    print("Bundle created successfully.", flush=True)
    print(f"ZIP: {output_zip}", flush=True)
    print(f"ZIP size: {final_size / (1024 ** 3):.3f} GB", flush=True)
    print(f"Manifest records: {record_count}", flush=True)
    print(
        f"Bundled referenced files: "
        f"{len(copied_media) if include_media else 0}",
        flush=True,
    )
    print("Missing references: 0", flush=True)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("", file=sys.stderr)
        print(f"BUNDLE ERROR: {exc}", file=sys.stderr)

        if isinstance(exc, OSError) and getattr(exc, "errno", None) == 28:
            print(
                "The destination drive ran out of free space. "
                "Use -OutputZip with another drive.",
                file=sys.stderr,
            )

        raise
'@

try {
    Set-Content `
        -LiteralPath $HelperPath `
        -Value $PythonCode `
        -Encoding UTF8

    Write-Host ""
    Write-Host "GaitAI IncidentGraph ZIP64 bundle creator"
    Write-Host "Project: $ProjectRoot"
    Write-Host "Output:  $OutputZip"
    Write-Host ""

    & $PythonExe @PythonPrefix `
        $HelperPath `
        --project-root $ProjectRoot `
        --output-zip $OutputZip `
        --include-referenced-media $IncludeReferencedMedia.ToString().ToLowerInvariant()

    if ($LASTEXITCODE -ne 0) {
        throw "Bundle creation failed with exit code $LASTEXITCODE."
    }
}
finally {
    Remove-Item `
        -LiteralPath $HelperPath `
        -Force `
        -ErrorAction SilentlyContinue
}

from __future__ import annotations

import json
from pathlib import Path

import yaml


def inventory_meva(dataset_root: str | Path, output_file: str | Path) -> dict:
    """Inventory a local MEVA subset and preserve source provenance.

    MEVA releases contain video, GPS, camera models and activity annotations in multiple
    versions. This inventory step is deliberately lossless. Dataset-version-specific
    annotation conversion should be added after the exact release prefix is selected.
    """
    root = Path(dataset_root)
    files = [path for path in root.rglob("*") if path.is_file()]
    manifest = {
        "root": str(root.resolve()),
        "files": [],
        "counts": {"video": 0, "yaml": 0, "json": 0, "gps": 0, "other": 0},
    }
    for path in files:
        suffix = path.suffix.lower()
        category = "other"
        if suffix in {".avi", ".mp4", ".mov"}:
            category = "video"
        elif suffix in {".yml", ".yaml"}:
            category = "yaml"
        elif suffix == ".json":
            category = "json"
        elif "gps" in path.name.lower() or suffix in {".gpx", ".csv"}:
            category = "gps"
        manifest["counts"][category] += 1
        manifest["files"].append({
            "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "category": category,
        })
    target = Path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

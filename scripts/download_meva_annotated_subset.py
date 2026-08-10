from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
from pathlib import Path
from typing import Iterable

import boto3
from botocore import UNSIGNED
from botocore.config import Config

from adapters.meva_kpf import iter_activity_files, parse_meva_annotation

BUCKET = "mevadata-public-01"


def choose_video_names(annotation_root: Path, classes: set[str], max_videos: int) -> list[dict]:
    selected: list[dict] = []
    for file in iter_activity_files(annotation_root):
        activities = parse_meva_annotation(file)
        found = sorted({activity.activity_type for activity in activities})
        if classes and not (classes & set(found)):
            continue
        if not activities:
            continue
        selected.append(
            {
                "video_name": activities[0].video_name,
                "annotation_file": str(file),
                "activity_types": found,
                "activity_count": len(activities),
            }
        )
        if max_videos > 0 and len(selected) >= max_videos:
            break
    return selected


def candidate_keys(s3, video_name: str) -> Iterable[tuple[str, int]]:
    date, start_time = video_name.split(".")[:2]
    hour = start_time[:2]
    for top in ("drops-123-r13", "updates-r13"):
        prefix = f"{top}/{date}/{hour}/{video_name}"
        response = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
        for item in response.get("Contents", []):
            key = item["Key"]
            if key.lower().endswith((".avi", ".mp4")):
                yield key, int(item["Size"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download only official MEVA videos that have public activity annotations.")
    parser.add_argument("annotation_root")
    parser.add_argument("--output", default="data/external/meva-annotated")
    parser.add_argument("--classes", nargs="*", default=[])
    parser.add_argument("--max-videos", type=int, default=20)
    parser.add_argument("--max-gb", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--selection-manifest", default="data/converted/meva_annotated_selection.json")
    args = parser.parse_args()

    annotation_root = Path(args.annotation_root)
    selection = choose_video_names(annotation_root, set(args.classes), args.max_videos)
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    output = Path(args.output)
    downloaded = 0
    total_bytes = 0
    max_bytes = int(args.max_gb * (1024**3))
    records: list[dict] = []

    for row in selection:
        matches = list(candidate_keys(s3, row["video_name"]))
        if not matches:
            row["status"] = "video_not_found"
            records.append(row)
            print(f"NOT FOUND: {row['video_name']}")
            continue
        key, size = sorted(matches, key=lambda item: item[0])[0]
        if downloaded >= args.max_videos or total_bytes + size > max_bytes:
            print("Stopped at the configured safety limit.")
            break
        destination = output / key
        row.update({"s3_key": key, "bytes": size, "local_video": str(destination)})
        if destination.exists() and destination.stat().st_size == size:
            row["status"] = "already_present"
            print(f"EXISTS {size / 1e6:8.1f} MB  {key}")
        elif args.dry_run:
            row["status"] = "planned"
            print(f"PLAN   {size / 1e6:8.1f} MB  {key}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            print(f"GET    {size / 1e6:8.1f} MB  {key}")
            s3.download_file(BUCKET, key, str(destination))
            row["status"] = "downloaded"
        records.append(row)
        downloaded += 1
        total_bytes += size

    manifest = {
        "annotation_root": str(annotation_root.resolve()),
        "output": str(output.resolve()),
        "classes": args.classes,
        "selected": records,
        "downloaded_or_present": downloaded,
        "total_gb": total_bytes / (1024**3),
    }
    manifest_path = Path(args.selection_manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved selection manifest: {manifest_path}")
    print(f"Selected {downloaded} videos ({manifest['total_gb']:.2f} GB)")


if __name__ == "__main__":
    main()

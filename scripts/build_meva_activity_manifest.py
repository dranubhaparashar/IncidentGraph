from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from adapters.meva_kpf import find_video, iter_activity_files, parse_meva_annotation


def split_for(video_name: str, train_ratio: float, val_ratio: float) -> str:
    value = int(hashlib.sha1(video_name.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def choose_primary_actor(actors: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not actors:
        return None
    rank = {"Person": 0, "person": 0, "Vehicle": 1, "vehicle": 1, "unknown": 2}
    return sorted(
        actors,
        key=lambda actor: (rank.get(actor.get("actor_type", "unknown"), 2), -len(actor.get("boxes", {}))),
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a real MEVA actor-centric activity manifest from official KPF annotations.")
    parser.add_argument("annotation_root")
    parser.add_argument("video_root")
    parser.add_argument("--output", default="data/processed/meva_activity")
    parser.add_argument("--min-class-count", type=int, default=8)
    parser.add_argument("--max-per-class", type=int, default=0)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--classes", nargs="*", default=[])
    args = parser.parse_args()

    annotation_root = Path(args.annotation_root)
    video_root = Path(args.video_root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    raw: list[dict[str, Any]] = []
    missing_videos: set[str] = set()
    parse_errors: list[dict[str, str]] = []
    for annotation_file in iter_activity_files(annotation_root):
        try:
            activities = parse_meva_annotation(annotation_file)
        except Exception as exc:
            parse_errors.append({"file": str(annotation_file), "error": str(exc)})
            continue
        if not activities:
            continue
        video_path = find_video(video_root, activities[0].video_name)
        if video_path is None:
            missing_videos.add(activities[0].video_name)
            continue
        for activity in activities:
            if args.classes and activity.activity_type not in set(args.classes):
                continue
            if activity.end_frame - activity.start_frame + 1 < args.min_frames:
                continue
            actor_dicts = [actor.to_dict() for actor in activity.actors]
            primary = choose_primary_actor(actor_dicts)
            raw.append(
                {
                    "sample_id": f"{activity.video_name}:A{activity.activity_id}",
                    "video_name": activity.video_name,
                    "video_path": str(video_path.resolve()),
                    "annotation_file": str(annotation_file.resolve()),
                    "activity_id": activity.activity_id,
                    "label": activity.activity_type,
                    "start_frame": activity.start_frame,
                    "end_frame": activity.end_frame,
                    "actors": actor_dicts,
                    "primary_actor": primary,
                    "split": split_for(activity.video_name, args.train_ratio, args.val_ratio),
                }
            )

    initial_counts = Counter(row["label"] for row in raw)
    keep_classes = {name for name, count in initial_counts.items() if count >= args.min_class_count}
    filtered: list[dict[str, Any]] = []
    per_class = Counter()
    for row in sorted(raw, key=lambda item: (item["label"], item["video_name"], item["start_frame"])):
        if row["label"] not in keep_classes:
            continue
        if args.max_per_class and per_class[row["label"]] >= args.max_per_class:
            continue
        filtered.append(row)
        per_class[row["label"]] += 1

    labels = sorted(keep_classes)
    label_to_index = {label: index for index, label in enumerate(labels)}
    for row in filtered:
        row["label_index"] = label_to_index[row["label"]]

    manifest_path = output / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in filtered:
            handle.write(json.dumps(row) + "\n")
    (output / "labels.json").write_text(json.dumps(label_to_index, indent=2), encoding="utf-8")
    stats = {
        "annotation_root": str(annotation_root.resolve()),
        "video_root": str(video_root.resolve()),
        "sample_count": len(filtered),
        "class_count": len(labels),
        "class_counts": dict(Counter(row["label"] for row in filtered)),
        "split_counts": dict(Counter(row["split"] for row in filtered)),
        "missing_video_count": len(missing_videos),
        "missing_videos": sorted(missing_videos),
        "parse_errors": parse_errors,
    }
    (output / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

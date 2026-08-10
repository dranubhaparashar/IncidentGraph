from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import json

import yaml


@dataclass(slots=True)
class ActorTrack:
    actor_id: int
    actor_type: str
    timespans: list[tuple[int, int]]
    boxes: dict[int, tuple[int, int, int, int]]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["boxes"] = {str(k): list(v) for k, v in self.boxes.items()}
        data["timespans"] = [list(v) for v in self.timespans]
        return data


@dataclass(slots=True)
class MevaActivity:
    video_name: str
    activity_id: int
    activity_type: str
    start_frame: int
    end_frame: int
    actors: list[ActorTrack]
    annotation_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_name": self.video_name,
            "activity_id": self.activity_id,
            "activity_type": self.activity_type,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "actors": [actor.to_dict() for actor in self.actors],
            "annotation_dir": self.annotation_dir,
        }


def _yaml_rows(path: Path, key: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(payload, list):
        raise ValueError(f"Expected a YAML list in {path}, got {type(payload).__name__}")
    rows: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict) or "meta" in item:
            continue
        if key in item and isinstance(item[key], dict):
            rows.append(item[key])
    return rows


def annotation_triplet(activity_file: str | Path) -> tuple[Path, Path, Path, str]:
    activity_path = Path(activity_file)
    suffix = ".activities.yml"
    if not activity_path.name.endswith(suffix):
        raise ValueError(f"Not a MEVA activity annotation: {activity_path}")
    video_name = activity_path.name[: -len(suffix)]
    base = activity_path.with_name(video_name)
    return (
        activity_path,
        base.with_name(video_name + ".geom.yml"),
        base.with_name(video_name + ".types.yml"),
        video_name,
    )


def parse_meva_annotation(activity_file: str | Path) -> list[MevaActivity]:
    activities_file, geom_file, types_file, video_name = annotation_triplet(activity_file)
    activity_rows = _yaml_rows(activities_file, "act")
    geom_rows = _yaml_rows(geom_file, "geom")
    type_rows = _yaml_rows(types_file, "types")

    object_types: dict[int, str] = {}
    for row in type_rows:
        object_id = int(row["id1"])
        cset = row.get("cset3", {})
        object_types[object_id] = str(next(iter(cset), "unknown"))

    geometry: dict[int, dict[int, tuple[int, int, int, int]]] = {}
    for row in geom_rows:
        object_id = int(row["id1"])
        frame = int(row["ts0"])
        raw_box = row.get("g0", "")
        if isinstance(raw_box, str):
            coords = [int(float(v)) for v in raw_box.split()]
        else:
            coords = [int(float(v)) for v in raw_box]
        if len(coords) != 4:
            continue
        x1, y1, x2, y2 = coords
        box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        geometry.setdefault(object_id, {})[frame] = box

    parsed: list[MevaActivity] = []
    for row in activity_rows:
        act_map = row.get("act2", {})
        activity_type = str(next(iter(act_map), "unknown"))
        if activity_type.startswith("empty"):
            continue
        spans = row.get("timespan", [])
        if not spans:
            continue
        start_frame = min(int(span["tsr0"][0]) for span in spans)
        end_frame = max(int(span["tsr0"][1]) for span in spans)
        actors: list[ActorTrack] = []
        for actor in row.get("actors", []) or []:
            actor_id = int(actor["id1"])
            actor_spans = [
                (int(span["tsr0"][0]), int(span["tsr0"][1]))
                for span in actor.get("timespan", [])
            ]
            if not actor_spans:
                actor_spans = [(start_frame, end_frame)]
            actor_boxes: dict[int, tuple[int, int, int, int]] = {}
            source = geometry.get(actor_id, {})
            for actor_start, actor_end in actor_spans:
                for frame, box in source.items():
                    if actor_start <= frame <= actor_end:
                        actor_boxes[frame] = box
            actors.append(
                ActorTrack(
                    actor_id=actor_id,
                    actor_type=object_types.get(actor_id, "unknown"),
                    timespans=actor_spans,
                    boxes=actor_boxes,
                )
            )
        parsed.append(
            MevaActivity(
                video_name=video_name,
                activity_id=int(row.get("id2", len(parsed) + 1)),
                activity_type=activity_type,
                start_frame=start_frame,
                end_frame=end_frame,
                actors=actors,
                annotation_dir=str(activities_file.parent),
            )
        )
    return parsed


def iter_activity_files(annotation_root: str | Path) -> Iterable[Path]:
    root = Path(annotation_root)
    yield from sorted(root.rglob("*.activities.yml"))


def find_video(video_root: str | Path, video_name: str) -> Path | None:
    root = Path(video_root)
    candidates = [
        path
        for path in root.rglob(f"{video_name}*")
        if path.is_file() and path.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda path: (0 if ".r13" in path.name else 1, len(str(path))))
    return candidates[0]


def write_activity_inventory(annotation_root: str | Path, output_file: str | Path) -> dict[str, Any]:
    files = list(iter_activity_files(annotation_root))
    counts: dict[str, int] = {}
    videos: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file in files:
        try:
            activities = parse_meva_annotation(file)
        except Exception as exc:  # inventory must continue and report malformed files
            errors.append({"file": str(file), "error": str(exc)})
            continue
        if not activities:
            continue
        for activity in activities:
            counts[activity.activity_type] = counts.get(activity.activity_type, 0) + 1
        videos.append(
            {
                "video_name": activities[0].video_name,
                "annotation_file": str(file),
                "activity_count": len(activities),
                "activity_types": sorted({activity.activity_type for activity in activities}),
            }
        )
    result = {
        "annotation_root": str(Path(annotation_root).resolve()),
        "video_count": len(videos),
        "activity_count": sum(counts.values()),
        "class_counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        "videos": videos,
        "errors": errors,
    }
    target = Path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

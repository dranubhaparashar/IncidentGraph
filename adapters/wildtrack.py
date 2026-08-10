from __future__ import annotations

import json
from pathlib import Path

from .common import CommonRecord, write_common_records


def convert_wildtrack(dataset_root: str | Path, output_file: str | Path, fps: float = 2.0) -> int:
    """Convert official WILDTRACK multi-view JSON annotations to a neutral record stream.

    Expected layout includes `annotations_positions/*.json`. Frame images remain in place;
    the converter stores their relative paths and does not redistribute them.
    """
    root = Path(dataset_root)
    annotation_dir = root / "annotations_positions"
    if not annotation_dir.exists():
        raise FileNotFoundError(f"Missing {annotation_dir}")
    records: list[CommonRecord] = []
    for frame_index, path in enumerate(sorted(annotation_dir.glob("*.json"))):
        data = json.loads(path.read_text(encoding="utf-8"))
        timestamp = frame_index / fps
        for person in data:
            person_id = str(person.get("personID", person.get("person_id", "unknown")))
            for view in person.get("views", []):
                camera = f"view{view.get('viewNum', view.get('view', 0))}"
                bbox = [
                    float(view.get("xmin", -1)),
                    float(view.get("ymin", -1)),
                    float(view.get("xmax", -1)),
                    float(view.get("ymax", -1)),
                ]
                if min(bbox) < 0:
                    continue
                records.append(CommonRecord(
                    incident_id="wildtrack-sequence",
                    camera_id=camera,
                    modality="rgb",
                    track_id=person_id,
                    entity_type="person",
                    timestamp=timestamp,
                    bbox_xyxy=bbox,
                    source_path=f"Image_subsets/{camera}/{path.stem}.png",
                    source_annotation_id=f"{path.stem}:{person_id}:{camera}",
                ))
    write_common_records(output_file, records)
    return len(records)

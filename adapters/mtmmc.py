from __future__ import annotations

import json
from pathlib import Path

from .common import CommonRecord, write_common_records


def convert_mtmmc_coco(annotation_file: str | Path, dataset_root: str | Path, output_file: str | Path) -> int:
    """Convert an approved local MTMMC COCO annotation file.

    The converter assumes image records contain camera/modality metadata when available.
    Dataset access must be obtained from the authors; this code never bypasses that process.
    """
    annotation_path = Path(annotation_file)
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = {int(item["id"]): item for item in data.get("images", [])}
    records: list[CommonRecord] = []
    for ann in data.get("annotations", []):
        image = images.get(int(ann["image_id"]))
        if image is None:
            continue
        x, y, width, height = map(float, ann["bbox"])
        filename = str(image.get("file_name", ""))
        lower = filename.lower()
        modality = "thermal" if "thermal" in lower or "ir" in lower else str(image.get("modality", "rgb"))
        camera = str(image.get("camera_id", image.get("video_id", "unknown_camera")))
        frame_id = float(image.get("frame_id", image.get("frame_index", 0)))
        fps = float(image.get("fps", 30.0))
        track_id = str(ann.get("track_id", ann.get("instance_id", ann.get("id"))))
        records.append(CommonRecord(
            incident_id=str(image.get("sequence_id", image.get("video_id", "mtmmc"))),
            camera_id=camera,
            modality=modality,
            track_id=track_id,
            entity_type="person",
            timestamp=frame_id / fps,
            bbox_xyxy=[x, y, x + width, y + height],
            source_path=str(Path(dataset_root) / filename),
            source_annotation_id=str(ann.get("id")),
            confidence=1.0,
        ))
    write_common_records(output_file, records)
    return len(records)

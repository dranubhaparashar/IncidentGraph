from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from incidentgraph.io import write_jsonl


@dataclass(slots=True)
class CommonRecord:
    incident_id: str
    camera_id: str
    modality: str
    track_id: str
    entity_type: str
    timestamp: float
    bbox_xyxy: list[float] | None
    source_path: str
    source_annotation_id: str
    confidence: float = 1.0

    def to_dict(self):
        return asdict(self)


def write_common_records(path: str | Path, records: Iterable[CommonRecord]) -> None:
    write_jsonl(path, (record.to_dict() for record in records))

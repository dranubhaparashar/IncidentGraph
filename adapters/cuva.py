from __future__ import annotations

import json
from pathlib import Path


def convert_cuva_jsonl(input_file: str | Path, output_file: str | Path) -> int:
    """Normalize CUVA annotation records into incident-level causal supervision.

    CUVA is used for what/why/how language and causal evaluation, not for cross-camera tracking.
    """
    source = Path(input_file)
    target = Path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line_index, line in enumerate(reader):
            if not line.strip():
                continue
            row = json.loads(line)
            record = {
                "incident_id": str(row.get("id", row.get("video_id", f"cuva-{line_index:06d}"))),
                "video": row.get("video", row.get("video_path")),
                "what": row.get("what", row.get("event_description", row.get("description"))),
                "why": row.get("why", row.get("cause")),
                "how": row.get("how", row.get("effect", row.get("consequence"))),
                "start": row.get("start", row.get("start_time")),
                "end": row.get("end", row.get("end_time")),
                "raw": row,
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, TypeVar, Callable

from .types import Observation, EventProposal, IncidentGraph

T = TypeVar("T")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_observations(path: str | Path) -> list[Observation]:
    return [Observation(**row) for row in read_jsonl(path)]


def load_event_proposals(path: str | Path) -> list[EventProposal]:
    return [EventProposal(**row) for row in read_jsonl(path)]


def save_graph(path: str | Path, graph: IncidentGraph) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")


def load_graph(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")

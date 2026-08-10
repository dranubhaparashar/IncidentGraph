from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Iterable


@dataclass(slots=True)
class Observation:
    observation_id: str
    incident_id: str
    camera_id: str
    modality: str
    track_id: str
    entity_type: str
    local_start: float
    local_end: float
    world_x: float
    world_y: float
    appearance: list[float]
    quality: float
    evidence_path: str
    true_entity_id: str | None = None
    camera_clock_offset: float = 0.0

    @property
    def midpoint(self) -> float:
        return (self.local_start + self.local_end) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EventProposal:
    proposal_id: str
    incident_id: str
    event_type: str
    subject_observation_id: str
    object_observation_id: str | None
    local_time: float
    camera_id: str
    confidence: float
    evidence_ids: list[str]
    contradiction_group: str | None = None
    is_contradictory: bool = False
    true_subject_id: str | None = None
    true_object_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GraphNode:
    node_id: str
    node_type: str
    label: str
    confidence: float
    provenance: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GraphEdge:
    edge_id: str
    source: str
    target: str
    relation: str
    confidence: float
    timestamp: float
    provenance: list[str] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    is_conflict: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class IncidentGraph:
    incident_id: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    contradictions: list[dict[str, Any]]
    missing_evidence: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "contradictions": self.contradictions,
            "missing_evidence": self.missing_evidence,
            "metadata": self.metadata,
        }


def group_by_incident(items: Iterable[Any]) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = {}
    for item in items:
        grouped.setdefault(item.incident_id, []).append(item)
    return grouped

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .types import Observation


def estimate_camera_offsets(observations: Iterable[Observation]) -> dict[str, float]:
    """Estimate relative clock offsets from repeated high-quality entity appearances.

    The synthetic benchmark exposes hidden IDs only for evaluation. The estimator instead
    uses track appearance signatures: the first embedding dimension is deliberately stable
    enough to form weak cross-camera anchors.
    """
    by_camera: dict[str, list[Observation]] = defaultdict(list)
    for obs in observations:
        if obs.quality >= 0.65:
            by_camera[obs.camera_id].append(obs)
    if not by_camera:
        return {}
    reference = sorted(by_camera)[0]
    offsets = {reference: 0.0}
    ref = by_camera[reference]
    for camera, rows in by_camera.items():
        if camera == reference:
            continue
        candidate_deltas: list[float] = []
        for a in ref:
            for b in rows:
                if a.entity_type != b.entity_type:
                    continue
                if abs(a.appearance[0] - b.appearance[0]) < 0.18:
                    candidate_deltas.append(b.midpoint - a.midpoint)
        if candidate_deltas:
            candidate_deltas.sort()
            offsets[camera] = candidate_deltas[len(candidate_deltas) // 2]
        else:
            offsets[camera] = 0.0
    minimum = min(offsets.values(), default=0.0)
    return {camera: value - minimum for camera, value in offsets.items()}


def corrected_midpoint(obs: Observation, offsets: dict[str, float]) -> float:
    return obs.midpoint - offsets.get(obs.camera_id, 0.0)

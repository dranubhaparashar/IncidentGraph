from __future__ import annotations

import math
from typing import Any

import numpy as np

from .fusion import BaseReconstructor, cosine, corrected_appearance
from .types import Observation, EventProposal


class TimeOnlyReconstructor(BaseReconstructor):
    name = "time_only"

    def pair_score(self, left: Observation, right: Observation) -> float:
        delta = abs(left.midpoint - right.midpoint)
        return float(math.exp(-delta / 18.0))

    def threshold(self, entity_type: str) -> float:
        return 0.38

    def proposal_score(self, proposal: EventProposal, observations: dict[str, Observation]) -> float:
        return min(0.82, proposal.confidence)


class AppearanceOnlyReconstructor(BaseReconstructor):
    name = "appearance_only"

    def pair_score(self, left: Observation, right: Observation) -> float:
        return float(np.clip((cosine(left.appearance, right.appearance) + 1.0) / 2.0, 0.0, 1.0))

    def threshold(self, entity_type: str) -> float:
        return 0.80 if entity_type == "person" else 0.76


class NaiveFusionReconstructor(BaseReconstructor):
    name = "naive_fusion"

    def pair_score(self, left: Observation, right: Observation) -> float:
        app = (cosine(left.appearance, right.appearance) + 1.0) / 2.0
        delta_t = abs(left.midpoint - right.midpoint)
        temporal = math.exp(-delta_t / 55.0)
        spatial_distance = math.dist((left.world_x, left.world_y), (right.world_x, right.world_y))
        spatial = math.exp(-spatial_distance / 50.0)
        return float(np.clip(0.72 * app + 0.18 * temporal + 0.10 * spatial, 0.0, 1.0))

    def threshold(self, entity_type: str) -> float:
        return 0.69 if entity_type == "person" else 0.66

    def proposal_score(self, proposal: EventProposal, observations: dict[str, Observation]) -> float:
        subject = observations[proposal.subject_observation_id]
        return float(np.clip(0.75 * proposal.confidence + 0.25 * subject.quality, 0.0, 1.0))


class IncidentGraphReconstructor(BaseReconstructor):
    name = "incidentgraph_fusion"

    def pair_score(self, left: Observation, right: Observation) -> float:
        app = (cosine(corrected_appearance(left), corrected_appearance(right)) + 1.0) / 2.0
        quality = math.sqrt(max(0.01, left.quality * right.quality))
        corrected_left = left.midpoint - left.camera_clock_offset
        corrected_right = right.midpoint - right.camera_clock_offset
        delta_t = abs(corrected_left - corrected_right)
        temporal = math.exp(-delta_t / 68.0)
        spatial_distance = math.dist((left.world_x, left.world_y), (right.world_x, right.world_y))
        spatial = math.exp(-spatial_distance / 62.0)
        modality_bonus = 0.04 if left.modality != right.modality else 0.0
        # Reliability gating: poor observations cannot create overly confident links.
        score = (0.78 * app + 0.13 * temporal + 0.09 * spatial + modality_bonus) * (0.72 + 0.28 * quality)
        return float(np.clip(score, 0.0, 1.0))

    def threshold(self, entity_type: str) -> float:
        return 0.73 if entity_type == "person" else 0.69

    def proposal_score(self, proposal: EventProposal, observations: dict[str, Observation]) -> float:
        subject = observations[proposal.subject_observation_id]
        qualities = [subject.quality]
        if proposal.object_observation_id and proposal.object_observation_id in observations:
            qualities.append(observations[proposal.object_observation_id].quality)
        reliability = float(np.mean(qualities))
        conflict_penalty = 0.20 if proposal.is_contradictory else 0.0
        corroboration_bonus = min(0.08, 0.025 * len(proposal.evidence_ids))
        return float(np.clip(0.62 * proposal.confidence + 0.38 * reliability + corroboration_bonus - conflict_penalty, 0.0, 1.0))

    def detect_conflicts(self) -> bool:
        return True

    def report_missing_evidence(self) -> bool:
        return True


def all_reconstructors() -> list[BaseReconstructor]:
    return [
        TimeOnlyReconstructor(),
        AppearanceOnlyReconstructor(),
        NaiveFusionReconstructor(),
        IncidentGraphReconstructor(),
    ]

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Any

import networkx as nx
import numpy as np

from .types import Observation, EventProposal, GraphNode, GraphEdge, IncidentGraph
from .synthetic import MODALITY_BIAS


def cosine(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return 0.0
    return float(np.dot(x, y) / denom)


def _normalise(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm == 0 else vector / norm


def corrected_appearance(obs: Observation) -> np.ndarray:
    vector = np.asarray(obs.appearance, dtype=float)
    bias = np.asarray(MODALITY_BIAS.get(obs.modality, np.zeros_like(vector)), dtype=float)
    return _normalise(vector - bias)


def camera_location_target(camera_id: str, event_type: str) -> str:
    if event_type == "exits":
        return "location:site"
    if "gate" in camera_id:
        return "location:gate"
    if "lobby" in camera_id:
        return "location:lobby"
    if "parking" in camera_id:
        return "location:parking"
    if "exit" in camera_id:
        return "location:site"
    return f"location:{camera_id}"


@dataclass(slots=True)
class ReconstructionResult:
    graph: IncidentGraph
    observation_to_cluster: dict[str, str]
    association_confidences: list[tuple[float, bool]]


class BaseReconstructor:
    name = "base"

    def pair_score(self, left: Observation, right: Observation) -> float:
        raise NotImplementedError

    def threshold(self, entity_type: str) -> float:
        return 0.7

    def proposal_score(self, proposal: EventProposal, observations: dict[str, Observation]) -> float:
        return proposal.confidence

    def detect_conflicts(self) -> bool:
        return False

    def report_missing_evidence(self) -> bool:
        return False

    def build_clusters(self, observations: list[Observation]) -> tuple[dict[str, str], list[tuple[float, bool]]]:
        graph = nx.Graph()
        for obs in observations:
            graph.add_node(obs.observation_id)
        association_confidences: list[tuple[float, bool]] = []
        for left, right in combinations(observations, 2):
            if left.entity_type != right.entity_type:
                continue
            if left.camera_id == right.camera_id:
                continue
            score = self.pair_score(left, right)
            correct = bool(left.true_entity_id and left.true_entity_id == right.true_entity_id)
            association_confidences.append((score, correct))
            if score >= self.threshold(left.entity_type):
                graph.add_edge(left.observation_id, right.observation_id, weight=score)
        mapping: dict[str, str] = {}
        for index, component in enumerate(nx.connected_components(graph), start=1):
            entity_types = [next(obs.entity_type for obs in observations if obs.observation_id == obs_id) for obs_id in component]
            prefix = max(set(entity_types), key=entity_types.count)
            cluster_id = f"{prefix}:cluster-{index:03d}"
            for obs_id in component:
                mapping[obs_id] = cluster_id
        return mapping, association_confidences

    def reconstruct(
        self,
        incident_id: str,
        observations: list[Observation],
        proposals: list[EventProposal],
        missing_evidence: list[dict[str, Any]],
    ) -> ReconstructionResult:
        obs_by_id = {obs.observation_id: obs for obs in observations}
        mapping, association_confidences = self.build_clusters(observations)
        by_cluster: dict[str, list[Observation]] = defaultdict(list)
        for obs in observations:
            by_cluster[mapping[obs.observation_id]].append(obs)

        nodes: list[GraphNode] = []
        for cluster_id, members in by_cluster.items():
            confidence = float(np.mean([obs.quality for obs in members]))
            nodes.append(GraphNode(
                node_id=cluster_id,
                node_type=members[0].entity_type,
                label=f"{members[0].entity_type.title()} {cluster_id.split('-')[-1]}",
                confidence=confidence,
                provenance=[obs.observation_id for obs in members],
                metadata={"cameras": sorted({obs.camera_id for obs in members}), "modalities": sorted({obs.modality for obs in members})},
            ))

        accepted: list[tuple[EventProposal, str, str, float]] = []
        for proposal in proposals:
            subject = mapping.get(proposal.subject_observation_id)
            if subject is None:
                continue
            if proposal.object_observation_id:
                target = mapping.get(proposal.object_observation_id)
                if target is None:
                    continue
            else:
                target = camera_location_target(proposal.camera_id, proposal.event_type)
            score = self.proposal_score(proposal, obs_by_id)
            accepted.append((proposal, subject, target, score))

        # Create location nodes that are used by event edges.
        for location_id in sorted({target for _, _, target, _ in accepted if target.startswith("location:")}):
            nodes.append(GraphNode(location_id, "location", location_id.split(":", 1)[1].title(), 1.0, []))

        contradictions: list[dict[str, Any]] = []
        rejected_ids: set[str] = set()
        if self.detect_conflicts():
            # Build conflict components from competing claims about the same relation and target.
            # A generous temporal window absorbs camera clock drift and detector jitter.
            conflict_graph = nx.Graph()
            for index in range(len(accepted)):
                conflict_graph.add_node(index)
            for left_index, right_index in combinations(range(len(accepted)), 2):
                left = accepted[left_index]
                right = accepted[right_index]
                lp, ls, lt, _ = left
                rp, rs, rt, _ = right
                if lp.event_type != rp.event_type or lt != rt or ls == rs:
                    continue
                if abs(lp.local_time - rp.local_time) <= 8.0:
                    conflict_graph.add_edge(left_index, right_index)
            for component_index, component in enumerate(nx.connected_components(conflict_graph), start=1):
                if len(component) <= 1:
                    continue
                rows = [accepted[index] for index in component]
                subjects = {subject for _, subject, _, _ in rows}
                if len(subjects) <= 1:
                    continue
                rows = sorted(rows, key=lambda row: row[3], reverse=True)
                winner = rows[0]
                losers = rows[1:]
                for loser in losers:
                    rejected_ids.add(loser[0].proposal_id)
                contradictions.append({
                    "group": f"auto-conflict-{component_index:03d}",
                    "selected": winner[0].proposal_id,
                    "rejected": [row[0].proposal_id for row in losers],
                    "reason": "competing subjects claim the same event, target and overlapping time window",
                    "alternatives": [
                        {"proposal_id": row[0].proposal_id, "subject": row[1], "score": round(row[3], 4)}
                        for row in rows
                    ],
                })

        # Evidence-level duplicate suppression.
        best_by_signature: dict[tuple[str, str, str, int], tuple[EventProposal, str, str, float]] = {}
        for row in accepted:
            proposal, subject, target, score = row
            if proposal.proposal_id in rejected_ids:
                continue
            signature = (proposal.event_type, subject, target, round(proposal.local_time / 5.0))
            previous = best_by_signature.get(signature)
            if previous is None or score > previous[3]:
                best_by_signature[signature] = row

        edges: list[GraphEdge] = []
        for index, (proposal, subject, target, score) in enumerate(
            sorted(best_by_signature.values(), key=lambda row: row[0].local_time), start=1
        ):
            edges.append(GraphEdge(
                edge_id=f"{incident_id}:PRED-E{index:02d}",
                source=subject,
                target=target,
                relation=proposal.event_type,
                confidence=float(np.clip(score, 0.0, 1.0)),
                timestamp=proposal.local_time,
                provenance=proposal.evidence_ids,
                alternatives=[],
                is_conflict=proposal.is_contradictory,
            ))

        graph = IncidentGraph(
            incident_id=incident_id,
            nodes=nodes,
            edges=edges,
            contradictions=contradictions,
            missing_evidence=missing_evidence if self.report_missing_evidence() else [],
            metadata={"method": self.name, "observation_count": len(observations), "proposal_count": len(proposals)},
        )
        return ReconstructionResult(graph, mapping, association_confidences)

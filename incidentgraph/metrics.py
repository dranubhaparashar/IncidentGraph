from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from .calibration import expected_calibration_error, brier_score
from .types import Observation, IncidentGraph


def _f1_from_sets(predicted: set[Any], truth: set[Any]) -> tuple[float, float, float]:
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / (tp + fp) if tp + fp else 1.0 if not truth else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def entity_pairwise_f1(observations: list[Observation], mapping: dict[str, str]) -> tuple[float, float, float]:
    predicted_pairs: set[tuple[str, str]] = set()
    true_pairs: set[tuple[str, str]] = set()
    for left, right in combinations(observations, 2):
        if left.entity_type != right.entity_type:
            continue
        pair = tuple(sorted((left.observation_id, right.observation_id)))
        if mapping.get(left.observation_id) == mapping.get(right.observation_id):
            predicted_pairs.add(pair)
        if left.true_entity_id and left.true_entity_id == right.true_entity_id:
            true_pairs.add(pair)
    return _f1_from_sets(predicted_pairs, true_pairs)


def cluster_majority_truth(observations: list[Observation], mapping: dict[str, str]) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for obs in observations:
        if obs.true_entity_id:
            grouped.setdefault(mapping[obs.observation_id], []).append(obs.true_entity_id)
    output: dict[str, str] = {}
    for cluster_id, labels in grouped.items():
        output[cluster_id] = max(set(labels), key=labels.count)
    return output


def _normalise_entity(entity_id: str, incident_id: str) -> str:
    if entity_id.startswith("location:"):
        return entity_id.split(":", 1)[1]
    prefix = f"{incident_id}:"
    if entity_id.startswith(prefix):
        return entity_id[len(prefix):]
    return entity_id.split(":")[-1]


def event_metrics(
    graph: IncidentGraph,
    truth: dict[str, Any],
    observations: list[Observation],
    mapping: dict[str, str],
) -> tuple[float, float, float, float]:
    majority = cluster_majority_truth(observations, mapping)
    predicted: set[tuple[str, str, str]] = set()
    predicted_times: dict[tuple[str, str, str], float] = {}
    for edge in graph.edges:
        source = majority.get(edge.source, edge.source)
        target = majority.get(edge.target, edge.target)
        signature = (
            edge.relation,
            _normalise_entity(source, graph.incident_id),
            _normalise_entity(target, graph.incident_id),
        )
        predicted.add(signature)
        predicted_times[signature] = edge.timestamp
    true_set: set[tuple[str, str, str]] = set()
    true_times: dict[tuple[str, str, str], float] = {}
    for edge in truth["edges"]:
        signature = (
            edge["relation"],
            _normalise_entity(edge["source"], graph.incident_id),
            _normalise_entity(edge["target"], graph.incident_id),
        )
        true_set.add(signature)
        true_times[signature] = edge["timestamp"]
    precision, recall, f1 = _f1_from_sets(predicted, true_set)

    shared = sorted(predicted & true_set, key=lambda item: true_times[item])
    if len(shared) < 2:
        temporal_accuracy = 1.0 if len(shared) == len(true_set) else 0.0
    else:
        correct = 0
        total = 0
        for a, b in combinations(shared, 2):
            total += 1
            true_order = true_times[a] <= true_times[b]
            pred_order = predicted_times[a] <= predicted_times[b]
            correct += int(true_order == pred_order)
        temporal_accuracy = correct / total if total else 0.0
    return precision, recall, f1, temporal_accuracy


def binary_presence_f1(predicted_presence: bool, true_presence: bool) -> tuple[float, float, float]:
    if predicted_presence and true_presence:
        return 1.0, 1.0, 1.0
    if predicted_presence and not true_presence:
        return 0.0, 1.0, 0.0
    if not predicted_presence and true_presence:
        return 1.0, 0.0, 0.0
    return 1.0, 1.0, 1.0


def evaluate_incident(
    graph: IncidentGraph,
    truth: dict[str, Any],
    observations: list[Observation],
    mapping: dict[str, str],
    association_confidences: list[tuple[float, bool]],
) -> dict[str, float]:
    entity_precision, entity_recall, entity_f1 = entity_pairwise_f1(observations, mapping)
    event_precision, event_recall, event_f1, temporal_accuracy = event_metrics(graph, truth, observations, mapping)
    conflict_precision, conflict_recall, conflict_f1 = binary_presence_f1(
        bool(graph.contradictions), bool(truth.get("contradiction_groups"))
    )
    missing_precision, missing_recall, missing_f1 = binary_presence_f1(
        bool(graph.missing_evidence), bool(truth.get("missing_evidence"))
    )
    provenance_coverage = (
        float(np.mean([bool(edge.provenance) for edge in graph.edges])) if graph.edges else 0.0
    )
    if association_confidences:
        conf = np.asarray([row[0] for row in association_confidences], dtype=float)
        correct = np.asarray([row[1] for row in association_confidences], dtype=float)
        ece = expected_calibration_error(conf, correct)
        brier = brier_score(conf, correct)
    else:
        ece = 0.0
        brier = 0.0
    graph_score = float(np.mean([
        entity_f1,
        event_f1,
        temporal_accuracy,
        conflict_f1,
        missing_f1,
        provenance_coverage,
        1.0 - min(1.0, ece),
    ]))
    return {
        "entity_precision": entity_precision,
        "entity_recall": entity_recall,
        "entity_f1": entity_f1,
        "event_precision": event_precision,
        "event_recall": event_recall,
        "event_f1": event_f1,
        "temporal_order_accuracy": temporal_accuracy,
        "contradiction_precision": conflict_precision,
        "contradiction_recall": conflict_recall,
        "contradiction_f1": conflict_f1,
        "missing_evidence_precision": missing_precision,
        "missing_evidence_recall": missing_recall,
        "missing_evidence_f1": missing_f1,
        "provenance_coverage": provenance_coverage,
        "ece": ece,
        "brier": brier,
        "graph_score": graph_score,
    }

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .io import write_jsonl, dump_json
from .types import Observation, EventProposal

CAMERAS = {
    "gate_rgb": {"modality": "rgb", "position": (0.0, 0.0), "clock_offset": 0.0},
    "lobby_rgb": {"modality": "rgb", "position": (16.0, 4.0), "clock_offset": 1.7},
    "lobby_depth": {"modality": "depth", "position": (16.5, 4.5), "clock_offset": -0.9},
    "parking_thermal": {"modality": "thermal", "position": (37.0, 11.0), "clock_offset": 3.1},
    "exit_rgb": {"modality": "rgb", "position": (58.0, 12.0), "clock_offset": -1.4},
}

EVENT_TEMPLATE = [
    ("enters", "person_a", "gate", 0.0, "gate_rgb"),
    ("moves_to", "person_a", "lobby", 11.0, "lobby_rgb"),
    ("places", "person_a", "bag", 19.0, "lobby_rgb"),
    ("approaches", "person_b", "bag", 29.0, "lobby_depth"),
    ("collects", "person_b", "bag", 35.0, "lobby_rgb"),
    ("moves_to", "person_b", "parking", 48.0, "parking_thermal"),
    ("enters", "person_b", "vehicle", 58.0, "parking_thermal"),
    ("exits", "vehicle", "site", 74.0, "exit_rgb"),
]

ENTITY_TYPES = {
    "person_a": "person",
    "person_b": "person",
    "bag": "object",
    "vehicle": "vehicle",
    "gate": "location",
    "lobby": "location",
    "parking": "location",
    "site": "location",
}

MODALITY_BIAS = {
    "rgb": np.array([0.02, -0.01, 0.00, 0.01, 0.00, -0.01, 0.01, 0.00]),
    "thermal": np.array([-0.06, 0.04, 0.03, -0.02, 0.03, 0.02, -0.01, 0.04]),
    "depth": np.array([0.04, 0.02, -0.04, 0.03, -0.02, 0.00, 0.04, -0.03]),
}


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm == 0 else vector / norm


def _entity_embedding(rng: np.random.Generator, anchor: float) -> np.ndarray:
    vector = rng.normal(0, 1, 8)
    vector[0] = anchor
    return _unit(vector)


def _observed_embedding(
    base: np.ndarray,
    modality: str,
    quality: float,
    rng: np.random.Generator,
    adversarial: bool = False,
) -> list[float]:
    noise_scale = 0.035 + (1.0 - quality) * 0.32
    observed = base + MODALITY_BIAS.get(modality, 0) + rng.normal(0, noise_scale, 8)
    if adversarial:
        observed = observed[::-1] + rng.normal(0, 0.05, 8)
    return _unit(observed).round(6).tolist()


def _render_evidence(path: Path, camera: str, incident_id: str, labels: list[str], thermal: bool = False) -> None:
    canvas = np.zeros((240, 420, 3), dtype=np.uint8)
    if thermal:
        canvas[:] = (30, 10, 10)
    else:
        canvas[:] = (24, 30, 38)
    cv2.putText(canvas, f"{incident_id} | {camera}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2)
    y = 68
    for index, label in enumerate(labels):
        x = 35 + index * 115
        if "vehicle" in label:
            cv2.rectangle(canvas, (x, y + 65), (x + 85, y + 105), (140, 200, 230), -1)
        elif "bag" in label:
            cv2.rectangle(canvas, (x + 25, y + 75), (x + 55, y + 105), (70, 170, 220), -1)
        else:
            colour = (70, 210, 140) if not thermal else (80, 80, 245)
            cv2.circle(canvas, (x + 40, y + 20), 13, colour, -1)
            cv2.rectangle(canvas, (x + 27, y + 34), (x + 53, y + 98), colour, -1)
        cv2.putText(canvas, label, (x, y + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def _render_video(path: Path, camera: str, modality: str, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (480, 270))
    rng = random.Random(seed)
    for frame_index in range(96):
        frame = np.zeros((270, 480, 3), dtype=np.uint8)
        if modality == "thermal":
            frame[:] = (20, 7, 7)
        else:
            frame[:] = (21, 27, 35)
        cv2.putText(frame, camera, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
        x = int(25 + frame_index * 4.2) % 430
        y = 110 + int(14 * math.sin(frame_index / 7.0))
        colour = (50, 190, 120) if modality != "thermal" else (75, 75, 250)
        cv2.circle(frame, (x + 18, y - 25), 10, colour, -1)
        cv2.rectangle(frame, (x + 8, y - 12), (x + 28, y + 46), colour, -1)
        if 38 <= frame_index <= 72:
            bx = min(400, x + 55)
            cv2.rectangle(frame, (bx, y + 22), (bx + 24, y + 48), (80, 170, 230), -1)
        noise = rng.randint(0, 9)
        cv2.putText(frame, f"t={frame_index/12:.1f}s q={0.90-noise/100:.2f}", (300, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        writer.write(frame)
    writer.release()


def generate_dataset(
    output_dir: str | Path,
    incidents: int = 60,
    seed: int = 42,
    missing_rate: float = 0.12,
    contradiction_rate: float = 0.35,
    render_demo: bool = True,
) -> dict[str, Any]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    random.seed(seed)

    observations: list[Observation] = []
    proposals: list[EventProposal] = []
    ground_truth: dict[str, Any] = {}
    missing_records: list[dict[str, Any]] = []
    contradiction_records: list[dict[str, Any]] = []

    for incident_index in range(incidents):
        incident_id = f"INC-{incident_index + 1:04d}"
        entity_ids = {key: f"{incident_id}:{key}" for key in ENTITY_TYPES}
        anchors = {"person_a": -0.75, "person_b": 0.55, "bag": -0.10, "vehicle": 0.88}
        embeddings = {
            key: _entity_embedding(rng, anchors[key] + rng.normal(0, 0.08))
            for key in ("person_a", "person_b", "bag", "vehicle")
        }
        obs_by_entity_camera: dict[tuple[str, str], Observation] = {}
        event_edges: list[dict[str, Any]] = []
        event_nodes = [
            {"node_id": entity_ids[key], "node_type": ENTITY_TYPES[key], "label": key.replace("_", " ").title()}
            for key in ENTITY_TYPES
        ]

        for event_index, (event_type, subject_key, object_key, true_time, camera_id) in enumerate(EVENT_TEMPLATE):
            modality = CAMERAS[camera_id]["modality"]
            camera_x, camera_y = CAMERAS[camera_id]["position"]
            clock_offset = CAMERAS[camera_id]["clock_offset"] + float(rng.normal(0, 0.18))
            event_id = f"{incident_id}:E{event_index:02d}"
            evidence_ids: list[str] = []

            for key in [subject_key, object_key]:
                if ENTITY_TYPES[key] == "location":
                    continue
                obs_key = (key, camera_id)
                if obs_key not in obs_by_entity_camera:
                    if rng.random() < missing_rate and event_index not in (0, len(EVENT_TEMPLATE) - 1):
                        missing_records.append({
                            "incident_id": incident_id,
                            "camera_id": camera_id,
                            "entity_id": entity_ids[key],
                            "time_start": true_time - 2.0,
                            "time_end": true_time + 2.0,
                            "reason": "sensor_gap",
                        })
                        continue
                    quality = float(np.clip(rng.beta(5.0, 1.8), 0.22, 0.99))
                    observation_id = f"{incident_id}:{camera_id}:{key}"
                    evidence_rel = f"evidence/{incident_id}/{observation_id.replace(':', '_')}.png"
                    observation = Observation(
                        observation_id=observation_id,
                        incident_id=incident_id,
                        camera_id=camera_id,
                        modality=modality,
                        track_id=f"{camera_id}-T{len(obs_by_entity_camera)+1:02d}",
                        entity_type=ENTITY_TYPES[key],
                        local_start=true_time - 3.0 + clock_offset + float(rng.normal(0, 0.25)),
                        local_end=true_time + 4.0 + clock_offset + float(rng.normal(0, 0.25)),
                        world_x=camera_x + float(rng.normal(0, 1.3)),
                        world_y=camera_y + float(rng.normal(0, 1.0)),
                        appearance=_observed_embedding(embeddings[key], modality, quality, rng),
                        quality=quality,
                        evidence_path=evidence_rel,
                        true_entity_id=entity_ids[key],
                        camera_clock_offset=clock_offset,
                    )
                    obs_by_entity_camera[obs_key] = observation
                    observations.append(observation)
                if obs_key in obs_by_entity_camera:
                    evidence_ids.append(obs_by_entity_camera[obs_key].observation_id)

            subject_obs = obs_by_entity_camera.get((subject_key, camera_id))
            object_obs = obs_by_entity_camera.get((object_key, camera_id)) if ENTITY_TYPES[object_key] != "location" else None
            if subject_obs is not None:
                confidence = float(np.clip(0.55 + 0.42 * subject_obs.quality + rng.normal(0, 0.06), 0.05, 0.99))
                proposals.append(EventProposal(
                    proposal_id=f"{event_id}:P0",
                    incident_id=incident_id,
                    event_type=event_type,
                    subject_observation_id=subject_obs.observation_id,
                    object_observation_id=object_obs.observation_id if object_obs else None,
                    local_time=true_time + clock_offset + float(rng.normal(0, 0.25)),
                    camera_id=camera_id,
                    confidence=confidence,
                    evidence_ids=evidence_ids,
                    true_subject_id=entity_ids[subject_key],
                    true_object_id=entity_ids[object_key],
                ))
                # Add a second, weaker corroborating proposal for selected events.
                if event_index in (2, 4, 6) and rng.random() > missing_rate:
                    proposals.append(EventProposal(
                        proposal_id=f"{event_id}:P1",
                        incident_id=incident_id,
                        event_type=event_type,
                        subject_observation_id=subject_obs.observation_id,
                        object_observation_id=object_obs.observation_id if object_obs else None,
                        local_time=true_time + clock_offset + float(rng.normal(0, 0.55)),
                        camera_id=camera_id,
                        confidence=float(np.clip(confidence - rng.uniform(0.05, 0.18), 0.05, 0.95)),
                        evidence_ids=evidence_ids,
                        true_subject_id=entity_ids[subject_key],
                        true_object_id=entity_ids[object_key],
                    ))

            event_edges.append({
                "edge_id": event_id,
                "source": entity_ids[subject_key],
                "target": entity_ids[object_key],
                "relation": event_type,
                "timestamp": true_time,
                "provenance": evidence_ids,
            })

        # Inject plausible contradictory evidence in a subset of incidents.
        if rng.random() < contradiction_rate:
            candidates = [obs for obs in obs_by_entity_camera.values() if obs.entity_type == "person"]
            if len(candidates) >= 2:
                wrong_subject = candidates[-1]
                true_event = EVENT_TEMPLATE[2]
                contradiction_group = f"{incident_id}:C1"
                false_proposal = EventProposal(
                    proposal_id=f"{incident_id}:FALSE-PLACE",
                    incident_id=incident_id,
                    event_type="places",
                    subject_observation_id=wrong_subject.observation_id,
                    object_observation_id=obs_by_entity_camera.get(("bag", "lobby_rgb"), wrong_subject).observation_id,
                    local_time=19.2 + CAMERAS[wrong_subject.camera_id]["clock_offset"],
                    camera_id=wrong_subject.camera_id,
                    confidence=float(rng.uniform(0.38, 0.72)),
                    evidence_ids=[wrong_subject.observation_id],
                    contradiction_group=contradiction_group,
                    is_contradictory=True,
                    true_subject_id=entity_ids["person_b"],
                    true_object_id=entity_ids["bag"],
                )
                proposals.append(false_proposal)
                contradiction_records.append({
                    "incident_id": incident_id,
                    "group_id": contradiction_group,
                    "proposal_ids": [f"{incident_id}:E02:P0", false_proposal.proposal_id],
                    "ground_truth_proposal": f"{incident_id}:E02:P0",
                })

        ground_truth[incident_id] = {
            "incident_id": incident_id,
            "nodes": event_nodes,
            "edges": event_edges,
            "contradiction_groups": [row for row in contradiction_records if row["incident_id"] == incident_id],
            "missing_evidence": [row for row in missing_records if row["incident_id"] == incident_id],
        }

        if render_demo and incident_index < 3:
            labels_by_camera: dict[str, list[str]] = {}
            for (key, camera), obs in obs_by_entity_camera.items():
                labels_by_camera.setdefault(camera, []).append(key)
            for camera, labels in labels_by_camera.items():
                evidence_path = root / f"evidence/{incident_id}/{incident_id}_{camera}.png"
                _render_evidence(evidence_path, camera, incident_id, labels[:3], thermal=CAMERAS[camera]["modality"] == "thermal")
            # Also render the exact per-observation paths used by provenance links.
            for obs in obs_by_entity_camera.values():
                _render_evidence(root / obs.evidence_path, obs.camera_id, incident_id, [obs.true_entity_id.split(":")[-1]], thermal=obs.modality == "thermal")

    write_jsonl(root / "observations.jsonl", (obs.to_dict() for obs in observations))
    write_jsonl(root / "event_proposals.jsonl", (proposal.to_dict() for proposal in proposals))
    write_jsonl(root / "missing_evidence.jsonl", missing_records)
    write_jsonl(root / "contradictions.jsonl", contradiction_records)
    dump_json(root / "ground_truth.json", ground_truth)
    dump_json(root / "cameras.json", CAMERAS)

    if render_demo:
        demo_id = "INC-0001"
        for camera_id, camera in CAMERAS.items():
            _render_video(root / f"videos/{demo_id}/{camera_id}.mp4", camera_id, camera["modality"], seed + hash(camera_id) % 10000)

    manifest = {
        "name": "IncidentGraph-Synth",
        "version": "1.0",
        "license": "Generated synthetic data; CC BY 4.0 recommended for derived releases.",
        "incidents": incidents,
        "observations": len(observations),
        "event_proposals": len(proposals),
        "contradictions": len(contradiction_records),
        "missing_evidence_intervals": len(missing_records),
        "modalities": sorted({value["modality"] for value in CAMERAS.values()}),
        "seed": seed,
    }
    dump_json(root / "manifest.json", manifest)
    return manifest

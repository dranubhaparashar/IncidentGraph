from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .baselines import all_reconstructors
from .io import load_observations, load_event_proposals, read_jsonl, save_graph
from .metrics import evaluate_incident
from .types import group_by_incident


def run_benchmark(data_dir: str | Path, output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_root = Path(data_dir)
    output_root = Path(output_dir)
    graph_root = output_root / "graphs"
    graph_root.mkdir(parents=True, exist_ok=True)

    observations = load_observations(data_root / "observations.jsonl")
    proposals = load_event_proposals(data_root / "event_proposals.jsonl")
    missing = read_jsonl(data_root / "missing_evidence.jsonl")
    truth = json.loads((data_root / "ground_truth.json").read_text(encoding="utf-8"))

    obs_by_incident = group_by_incident(observations)
    proposal_by_incident = group_by_incident(proposals)
    missing_by_incident: dict[str, list[dict[str, Any]]] = {}
    for row in missing:
        missing_by_incident.setdefault(row["incident_id"], []).append(row)

    rows: list[dict[str, Any]] = []
    for reconstructor in all_reconstructors():
        method_dir = graph_root / reconstructor.name
        method_dir.mkdir(parents=True, exist_ok=True)
        for incident_id, incident_obs in sorted(obs_by_incident.items()):
            result = reconstructor.reconstruct(
                incident_id,
                incident_obs,
                proposal_by_incident.get(incident_id, []),
                missing_by_incident.get(incident_id, []),
            )
            metrics = evaluate_incident(
                result.graph,
                truth[incident_id],
                incident_obs,
                result.observation_to_cluster,
                result.association_confidences,
            )
            rows.append({"method": reconstructor.name, "incident_id": incident_id, **metrics})
            save_graph(method_dir / f"{incident_id}.json", result.graph)

    details = pd.DataFrame(rows)
    summary = (
        details.groupby("method", as_index=False)
        .mean(numeric_only=True)
        .sort_values("graph_score", ascending=False)
        .reset_index(drop=True)
    )
    output_root.mkdir(parents=True, exist_ok=True)
    details.to_csv(output_root / "benchmark_by_incident.csv", index=False)
    summary.to_csv(output_root / "benchmark_summary.csv", index=False)

    markdown_lines = [
        "# IncidentGraph Synthetic Benchmark Report",
        "",
        "This report is generated from the included synthetic benchmark. It is an engineering smoke test, not a publication result.",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation",
        "",
        "- `entity_f1`: pairwise correctness of cross-camera entity associations.",
        "- `event_f1`: correctness of reconstructed subject–relation–object edges.",
        "- `temporal_order_accuracy`: pairwise ordering correctness for matched events.",
        "- `contradiction_f1`: whether conflicting evidence is detected when present.",
        "- `missing_evidence_f1`: whether sensor gaps are represented explicitly.",
        "- `ece`: expected calibration error; lower is better.",
        "- `graph_score`: unweighted diagnostic average used only for this demo.",
    ]
    (output_root / "benchmark_report.md").write_text("\n".join(markdown_lines), encoding="utf-8")
    return summary, details

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "synthetic_demo"
OUTPUT_DIR = ROOT / "outputs"

st.set_page_config(page_title="GaitAI IncidentGraph", page_icon="🧭", layout="wide")
st.title("GaitAI SecureVision — IncidentGraph")
st.caption("Provenance-preserving heterogeneous fusion for uncertainty-aware multi-camera incident reconstruction")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def graph_figure(graph_data: dict) -> go.Figure:
    graph = nx.DiGraph()
    for node in graph_data["nodes"]:
        graph.add_node(node["node_id"], label=node["label"], node_type=node["node_type"])
    for edge in graph_data["edges"]:
        graph.add_edge(edge["source"], edge["target"], relation=edge["relation"], confidence=edge["confidence"])
    positions = nx.spring_layout(graph, seed=7, k=1.2)
    edge_x: list[float] = []
    edge_y: list[float] = []
    annotations = []
    for source, target, attrs in graph.edges(data=True):
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        annotations.append(dict(
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            text=f"{attrs['relation']} ({attrs['confidence']:.2f})",
            showarrow=False,
            font=dict(size=10),
        ))
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", hoverinfo="none", line=dict(width=1.2))
    node_x, node_y, labels, hover = [], [], [], []
    for node_id, attrs in graph.nodes(data=True):
        x, y = positions[node_id]
        node_x.append(x)
        node_y.append(y)
        labels.append(attrs["label"])
        hover.append(f"{attrs['node_type']}<br>{node_id}")
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=labels,
        textposition="top center",
        hovertext=hover,
        hoverinfo="text",
        marker=dict(size=20, line=dict(width=1)),
    )
    return go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            annotations=annotations,
            showlegend=False,
            hovermode="closest",
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=560,
        ),
    )


if not (DATA_DIR / "manifest.json").exists():
    st.error("Synthetic data is missing. Run: python scripts/generate_synthetic.py")
    st.stop()
if not (OUTPUT_DIR / "benchmark_summary.csv").exists():
    st.error("Benchmark results are missing. Run: python scripts/benchmark.py")
    st.stop()

manifest = load_json(DATA_DIR / "manifest.json")
summary = pd.read_csv(OUTPUT_DIR / "benchmark_summary.csv")
truth = load_json(DATA_DIR / "ground_truth.json")
observations = [json.loads(line) for line in (DATA_DIR / "observations.jsonl").read_text(encoding="utf-8").splitlines() if line]
obs_by_id = {row["observation_id"]: row for row in observations}

with st.sidebar:
    st.header("Case selection")
    incident_id = st.selectbox("Incident", sorted(truth))
    methods = sorted(path.name for path in (OUTPUT_DIR / "graphs").iterdir() if path.is_dir())
    default_index = methods.index("incidentgraph_fusion") if "incidentgraph_fusion" in methods else 0
    method = st.selectbox("Reconstruction method", methods, index=default_index)
    st.divider()
    st.write("Dataset", manifest["name"])
    st.write("Incidents", manifest["incidents"])
    st.write("Modalities", ", ".join(manifest["modalities"]))
    st.info("The bundled dataset is synthetic. Literature datasets are connected through adapters and download scripts.")

graph_data = load_json(OUTPUT_DIR / "graphs" / method / f"{incident_id}.json")
metric_row = pd.read_csv(OUTPUT_DIR / "benchmark_by_incident.csv")
metric_row = metric_row[(metric_row.method == method) & (metric_row.incident_id == incident_id)].iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Graph score", f"{metric_row.graph_score:.3f}")
col2.metric("Entity F1", f"{metric_row.entity_f1:.3f}")
col3.metric("Event F1", f"{metric_row.event_f1:.3f}")
col4.metric("Calibration ECE", f"{metric_row.ece:.3f}", delta="lower is better", delta_color="off")

tab_graph, tab_timeline, tab_evidence, tab_conflicts, tab_benchmark = st.tabs(
    ["Incident graph", "Timeline", "Evidence", "Conflicts & gaps", "Benchmark"]
)

with tab_graph:
    st.plotly_chart(graph_figure(graph_data), use_container_width=True)

with tab_timeline:
    timeline = pd.DataFrame(graph_data["edges"])
    if timeline.empty:
        st.warning("No event edges reconstructed.")
    else:
        timeline = timeline.sort_values("timestamp")[["timestamp", "relation", "source", "target", "confidence", "provenance"]]
        st.dataframe(timeline, use_container_width=True, hide_index=True)

with tab_evidence:
    evidence_ids = []
    for edge in graph_data["edges"]:
        evidence_ids.extend(edge.get("provenance", []))
    evidence_ids = list(dict.fromkeys(evidence_ids))
    if not evidence_ids:
        st.warning("No provenance attached to this reconstruction.")
    else:
        columns = st.columns(3)
        for index, evidence_id in enumerate(evidence_ids[:12]):
            obs = obs_by_id.get(evidence_id)
            if not obs:
                continue
            path = DATA_DIR / obs["evidence_path"]
            with columns[index % 3]:
                if path.exists():
                    st.image(str(path), caption=f"{obs['camera_id']} · {obs['modality']} · q={obs['quality']:.2f}")
                st.code(evidence_id, language=None)

with tab_conflicts:
    st.subheader("Contradictory evidence")
    if graph_data["contradictions"]:
        st.json(graph_data["contradictions"])
    else:
        st.success("No unresolved contradictory claims were detected.")
    st.subheader("Missing evidence")
    if graph_data["missing_evidence"]:
        st.dataframe(pd.DataFrame(graph_data["missing_evidence"]), use_container_width=True, hide_index=True)
    else:
        st.info("No sensor gap is represented by this method.")

with tab_benchmark:
    display_columns = [
        "method", "entity_f1", "event_f1", "temporal_order_accuracy", "contradiction_f1",
        "missing_evidence_f1", "provenance_coverage", "ece", "graph_score",
    ]
    st.dataframe(summary[display_columns].round(4), use_container_width=True, hide_index=True)
    st.caption("These results are generated from IncidentGraph-Synth and are not publication claims.")

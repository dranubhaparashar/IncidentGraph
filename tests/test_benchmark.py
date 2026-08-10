from pathlib import Path

from incidentgraph.benchmark import run_benchmark
from incidentgraph.synthetic import generate_dataset


def test_benchmark_runs(tmp_path: Path):
    data = tmp_path / "data"
    out = tmp_path / "out"
    generate_dataset(data, incidents=5, seed=17, render_demo=False)
    summary, details = run_benchmark(data, out)
    assert set(summary["method"]) == {"time_only", "appearance_only", "naive_fusion", "incidentgraph_fusion"}
    assert not details.empty
    assert (out / "benchmark_summary.csv").exists()

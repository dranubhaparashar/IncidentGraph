from pathlib import Path

from incidentgraph.synthetic import generate_dataset


def test_synthetic_generation(tmp_path: Path):
    manifest = generate_dataset(tmp_path / "data", incidents=3, seed=9, render_demo=False)
    assert manifest["incidents"] == 3
    assert manifest["observations"] > 0
    assert (tmp_path / "data" / "ground_truth.json").exists()

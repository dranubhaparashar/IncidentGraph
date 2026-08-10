from __future__ import annotations

import argparse
from pathlib import Path

from incidentgraph.synthetic import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the IncidentGraph-Synth benchmark.")
    parser.add_argument("--output", default="data/synthetic_demo")
    parser.add_argument("--incidents", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-rate", type=float, default=0.12)
    parser.add_argument("--contradiction-rate", type=float, default=0.35)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    manifest = generate_dataset(
        Path(args.output),
        incidents=args.incidents,
        seed=args.seed,
        missing_rate=args.missing_rate,
        contradiction_rate=args.contradiction_rate,
        render_demo=not args.no_render,
    )
    print("Generated IncidentGraph-Synth")
    for key, value in manifest.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

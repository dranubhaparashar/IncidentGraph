from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
from adapters.meva_kpf import write_activity_inventory


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse official MEVA KPF YAML annotations and write a class inventory.")
    parser.add_argument("annotation_root")
    parser.add_argument("--output", default="data/converted/meva_annotation_inventory.json")
    args = parser.parse_args()
    result = write_activity_inventory(args.annotation_root, args.output)
    print(f"Videos: {result['video_count']}")
    print(f"Activities: {result['activity_count']}")
    print(f"Classes: {len(result['class_counts'])}")
    print(f"Errors: {len(result['errors'])}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

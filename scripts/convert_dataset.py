from __future__ import annotations

import argparse

from adapters.cuva import convert_cuva_jsonl
from adapters.meva import inventory_meva
from adapters.mtmmc import convert_mtmmc_coco
from adapters.wildtrack import convert_wildtrack


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert literature datasets into IncidentGraph neutral records.")
    sub = parser.add_subparsers(dest="dataset", required=True)

    wild = sub.add_parser("wildtrack")
    wild.add_argument("root")
    wild.add_argument("output")

    mt = sub.add_parser("mtmmc")
    mt.add_argument("annotation")
    mt.add_argument("root")
    mt.add_argument("output")

    cuva = sub.add_parser("cuva")
    cuva.add_argument("input")
    cuva.add_argument("output")

    meva = sub.add_parser("meva")
    meva.add_argument("root")
    meva.add_argument("output")

    args = parser.parse_args()
    if args.dataset == "wildtrack":
        count = convert_wildtrack(args.root, args.output)
        print(f"Converted {count} WILDTRACK records")
    elif args.dataset == "mtmmc":
        count = convert_mtmmc_coco(args.annotation, args.root, args.output)
        print(f"Converted {count} MTMMC records")
    elif args.dataset == "cuva":
        count = convert_cuva_jsonl(args.input, args.output)
        print(f"Converted {count} CUVA records")
    elif args.dataset == "meva":
        manifest = inventory_meva(args.root, args.output)
        print(manifest["counts"])


if __name__ == "__main__":
    main()

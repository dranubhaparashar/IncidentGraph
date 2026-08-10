from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import tarfile
import zipfile
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "mevadata-public-01"
PACKAGES = {
    "metadata": "mevid-annotations/mevid-v1-annotation-data.zip",
    "train": "mevid-annotations/mevid-v1-bbox-train.tgz",
    "test": "mevid-annotations/mevid-v1-bbox-test.tgz",
}


def extract_archive(path: Path, destination: Path) -> None:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
    elif path.name.endswith((".tgz", ".tar.gz")):
        with tarfile.open(path, "r:gz") as archive:
            archive.extractall(destination)
    else:
        raise ValueError(f"Unsupported archive: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official MEVID annotations and optional track crops.")
    parser.add_argument("--packages", nargs="+", choices=["metadata", "train", "test", "all"], default=["metadata"])
    parser.add_argument("--output", default="data/external/mevid")
    parser.add_argument("--max-gb", type=float, default=2.0, help="Safety limit; increase explicitly for 30.5GB train and 13GB test packages.")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    requested = list(PACKAGES) if "all" in args.packages else args.packages
    output = Path(args.output)
    archives = output / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    total = 0
    max_bytes = int(args.max_gb * 1024**3)
    for package in requested:
        key = PACKAGES[package]
        info = s3.head_object(Bucket=BUCKET, Key=key)
        size = int(info["ContentLength"])
        if total + size > max_bytes:
            raise SystemExit(
                f"Package {package} is {size / 1024**3:.2f}GB and exceeds the remaining --max-gb limit. "
                "Increase --max-gb explicitly."
            )
        target = archives / Path(key).name
        if target.exists() and target.stat().st_size == size:
            print(f"EXISTS {target} ({size / 1024**3:.2f} GB)")
        else:
            print(f"Downloading {package}: {size / 1024**3:.2f} GB -> {target}")
            s3.download_file(BUCKET, key, str(target))
        total += size
        if args.extract:
            print(f"Extracting {target} -> {output}")
            extract_archive(target, output)
    print(f"Finished {len(requested)} package(s), {total / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()

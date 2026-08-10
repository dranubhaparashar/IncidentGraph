from __future__ import annotations

import argparse
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "mevadata-public-01"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a bounded sample from the public MEVA AWS Open Data bucket."
    )
    parser.add_argument("--output", default="data/external/meva")
    parser.add_argument("--prefix", default="", help="S3 prefix; list first to choose a focused subset")
    parser.add_argument("--max-files", type=int, default=20)
    parser.add_argument("--max-gb", type=float, default=2.0)
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()

    client = boto3.client("s3", config=Config(signature_version=UNSIGNED), region_name="us-east-1")
    paginator = client.get_paginator("list_objects_v2")
    total_bytes = 0
    downloaded = 0
    output = Path(args.output)
    for page in paginator.paginate(Bucket=BUCKET, Prefix=args.prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            size = int(obj["Size"])
            print(f"{size / 1024**2:9.1f} MB  {key}")
            if args.list_only:
                downloaded += 1
                if downloaded >= args.max_files:
                    return
                continue
            if downloaded >= args.max_files or total_bytes + size > args.max_gb * 1024**3:
                print("Stopped at the configured safety limit.")
                return
            target = output / key
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading -> {target}")
            client.download_file(BUCKET, key, str(target))
            downloaded += 1
            total_bytes += size
    print(f"Downloaded {downloaded} files ({total_bytes / 1024**3:.2f} GB).")


if __name__ == "__main__":
    main()

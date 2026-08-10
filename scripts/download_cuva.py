from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CUVA annotations and optionally one video archive.")
    parser.add_argument("--output", default="data/external/cuva")
    parser.add_argument("--split", default="test", choices=["test", "full"])
    parser.add_argument("--video-group", type=int, default=None, help="Example: 0 downloads raw/group_0.zip")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("fesvhtr/CUVA", split=args.split)
    dataset.to_json(str(output / f"{args.split}.jsonl"))
    print(f"Saved {len(dataset)} CUVA annotation records.")
    if args.video_group is not None:
        filename = f"raw/group_{args.video_group}.zip"
        path = hf_hub_download(
            repo_id="fesvhtr/CUVA",
            repo_type="dataset",
            filename=filename,
            local_dir=str(output),
        )
        print(f"Downloaded {path}")


if __name__ == "__main__":
    main()

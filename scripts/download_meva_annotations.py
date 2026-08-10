from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
from pathlib import Path
import subprocess
import sys

REPO_URL = "https://gitlab.kitware.com/meva/meva-data-repo.git"


def run(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone or update the official MEVA annotation repository.")
    parser.add_argument("--output", default="data/external/meva-annotations")
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if (output / ".git").exists():
        run(["git", "-C", str(output), "pull", "--ff-only"])
    elif output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} exists and is not an empty Git repository")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        command = ["git", "clone"]
        if not args.full_history:
            command += ["--depth", "1"]
        command += [REPO_URL, str(output)]
        run(command)

    candidates = [
        output / "annotation" / "DIVA-phase-2" / "MEVA" / "kitware-meva-training",
        output / "annotation" / "DIVA-phase-2" / "MEVA" / "kitware",
        output / "annotation" / "DIVA-phase-2" / "MEVA" / "meva-annotations",
    ]
    existing = [candidate for candidate in candidates if candidate.exists()]
    print("\nAnnotation roots found:")
    for candidate in existing:
        print(candidate)
    if not existing:
        print("No standard annotation root was found. Inspect the cloned repository.", file=sys.stderr)


if __name__ == "__main__":
    main()

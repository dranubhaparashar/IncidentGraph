from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from incidentgraph.deep.reid_dataset import MevidTrackDataset
from incidentgraph.deep.reid_model import VideoReIDNet


def collate(batch):
    clips, labels, metadata = zip(*batch)
    return torch.stack(clips), torch.stack(labels), list(metadata)


def average_precision(matches: np.ndarray) -> float:
    if not matches.any():
        return 0.0
    cumulative = np.cumsum(matches)
    precision = cumulative / (np.arange(len(matches)) + 1)
    return float((precision * matches).sum() / matches.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MEVID query/gallery retrieval with mAP and CMC.")
    parser.add_argument("--root", default="data/external/mevid")
    parser.add_argument("--checkpoint", default="outputs/mevid_reid/last.pt")
    parser.add_argument("--output", default="outputs/mevid_reid/evaluation")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    root = Path(args.root)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    dataset = MevidTrackDataset(
        root / "bbox_test",
        root / "test_name.txt",
        root / "track_test_info.txt",
        checkpoint["frames"],
        checkpoint["size"],
        False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoReIDNet(len(checkpoint["identity_to_class"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    embeddings: list[np.ndarray] = []
    metadata: list[dict] = []
    with torch.no_grad():
        for clips, _, meta in loader:
            embedding, _ = model(clips.to(device))
            embeddings.append(embedding.cpu().numpy())
            metadata.extend(meta)
    matrix = np.concatenate(embeddings)
    query_indices = [int(line) for line in (root / "query_IDX.txt").read_text().splitlines() if line.strip()]
    gallery_indices = [index for index in range(len(dataset)) if index not in set(query_indices)]
    aps: list[float] = []
    cmc = np.zeros(len(gallery_indices), dtype=np.float64)
    valid_queries = 0
    for query_index in query_indices:
        q = metadata[query_index]
        distances = 1.0 - matrix[gallery_indices] @ matrix[query_index]
        order = np.argsort(distances)
        ordered_gallery = [gallery_indices[i] for i in order]
        keep = [i for i, gallery_index in enumerate(ordered_gallery) if not (metadata[gallery_index]["person_id"] == q["person_id"] and metadata[gallery_index]["camera_id"] == q["camera_id"])]
        ordered_gallery = [ordered_gallery[i] for i in keep]
        matches = np.asarray([metadata[index]["person_id"] == q["person_id"] for index in ordered_gallery], dtype=bool)
        if not matches.any():
            continue
        valid_queries += 1
        aps.append(average_precision(matches))
        first = int(np.flatnonzero(matches)[0])
        cmc[first:] += 1
    if valid_queries == 0:
        raise SystemExit("No valid query identities were found in the gallery.")
    cmc /= valid_queries
    results = {
        "valid_queries": valid_queries,
        "mAP": float(np.mean(aps)),
        "top1": float(cmc[0]),
        "top5": float(cmc[min(4, len(cmc) - 1)]),
        "top10": float(cmc[min(9, len(cmc) - 1)]),
        "top20": float(cmc[min(19, len(cmc) - 1)]),
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

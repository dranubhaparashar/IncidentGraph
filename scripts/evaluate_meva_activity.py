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
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from incidentgraph.deep.activity_model import build_activity_model
from incidentgraph.deep.metrics import classification_metrics, softmax
from incidentgraph.deep.video_dataset import MevaActivityDataset


def collate(batch):
    clips, labels, metadata = zip(*batch)
    return torch.stack(clips), torch.stack(labels), list(metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MEVA activity model on the real held-out split.")
    parser.add_argument("--manifest", default="data/processed/meva_activity/manifest.jsonl")
    parser.add_argument("--checkpoint", default="outputs/meva_activity/best.pt")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output", default="outputs/meva_activity/evaluation")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    label_map = checkpoint["label_map"]
    index_to_label = {int(index): label for label, index in label_map.items()}
    dataset = MevaActivityDataset(
        args.manifest,
        args.split,
        int(checkpoint["frames"]),
        int(checkpoint["size"]),
        bool(checkpoint.get("actor_crop", True)),
        False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    model = build_activity_model(len(label_map), checkpoint["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    predictions_rows: list[dict] = []
    with torch.no_grad():
        for clips, labels, metadata in loader:
            logits = model(clips.to(device)).cpu().numpy()
            probabilities = softmax(logits)
            predictions = probabilities.argmax(axis=1)
            logits_all.append(logits)
            labels_all.append(labels.numpy())
            for meta, target, prediction, confidence in zip(metadata, labels.numpy(), predictions, probabilities.max(axis=1)):
                predictions_rows.append(
                    meta
                    | {
                        "target_index": int(target),
                        "target_label": index_to_label[int(target)],
                        "prediction_index": int(prediction),
                        "prediction_label": index_to_label[int(prediction)],
                        "confidence": float(confidence),
                        "correct": bool(target == prediction),
                    }
                )
    logits_np = np.concatenate(logits_all)
    labels_np = np.concatenate(labels_all)
    probabilities = softmax(logits_np)
    predictions = probabilities.argmax(axis=1)
    metrics = classification_metrics(logits_np, labels_np)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(predictions_rows).to_csv(output / "predictions.csv", index=False)
    labels_order = list(range(len(index_to_label)))
    report = classification_report(
        labels_np,
        predictions,
        labels=labels_order,
        target_names=[index_to_label[index] for index in labels_order],
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report).transpose().to_csv(output / "classification_report.csv")
    matrix = confusion_matrix(labels_np, predictions, labels=labels_order)
    pd.DataFrame(matrix, index=[index_to_label[i] for i in labels_order], columns=[index_to_label[i] for i in labels_order]).to_csv(output / "confusion_matrix.csv")
    markdown = [
        "# Real MEVA Activity Benchmark",
        "",
        f"- Split: `{args.split}`",
        f"- Samples: **{len(dataset)}**",
        f"- Accuracy: **{metrics['accuracy']:.4f}**",
        f"- Macro-F1: **{metrics['macro_f1']:.4f}**",
        f"- Macro-mAP: **{metrics['macro_map']:.4f}**",
        f"- ECE: **{metrics['ece']:.4f}**",
        f"- Multiclass Brier: **{metrics['brier']:.4f}**",
        "",
        "These are real-data actor-tube activity-classification results. They are not yet temporal action-detection or full multi-camera incident-reconstruction results.",
    ]
    (output / "report.md").write_text("\n".join(markdown), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved evaluation to {output}")


if __name__ == "__main__":
    main()

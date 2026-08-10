from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath

_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import math
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from incidentgraph.deep.activity_model import build_activity_model
from incidentgraph.deep.video_dataset import MevaActivityDataset


def collate(batch):
    clips, labels, metadata = zip(*batch)
    return torch.stack(clips), torch.stack(labels), list(metadata)


def atomic_json(payload, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def class_names_from_map(label_map, n: int) -> list[str]:
    names = [f"class_{i}" for i in range(n)]
    if isinstance(label_map, dict):
        if all(isinstance(v, int) for v in label_map.values()):
            for name, idx in label_map.items():
                if 0 <= int(idx) < n:
                    names[int(idx)] = str(name)
        else:
            for idx, name in label_map.items():
                try:
                    idx = int(idx)
                except Exception:
                    continue
                if 0 <= idx < n:
                    names[idx] = str(name)
    elif isinstance(label_map, list):
        names[: min(n, len(label_map))] = [str(x) for x in label_map[:n]]
    return names


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def macro_map(labels: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    values = []
    for c in range(n_classes):
        truth = (labels == c).astype(np.int32)
        if truth.sum() == 0:
            continue
        values.append(float(average_precision_score(truth, probs[:, c])))
    return float(np.mean(values)) if values else float("nan")


def calibration_stats(labels: np.ndarray, probs: np.ndarray, bins: int = 15):
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == labels).astype(np.float64)
    rows = []
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidence > lo) & (confidence <= hi) if i else (confidence >= lo) & (confidence <= hi)
        count = int(mask.sum())
        if count:
            avg_conf = float(confidence[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += count / len(labels) * abs(avg_acc - avg_conf)
        else:
            avg_conf = float("nan")
            avg_acc = float("nan")
        rows.append({"bin": i + 1, "lower": lo, "upper": hi, "count": count, "accuracy": avg_acc, "confidence": avg_conf})
    return float(ece), pd.DataFrame(rows)


def brier_score(labels: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    one_hot = np.eye(n_classes, dtype=np.float64)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def metrics(labels: np.ndarray, logits: np.ndarray, n_classes: int) -> dict:
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    ece, _ = calibration_stats(labels, probs)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, labels=np.arange(n_classes), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, pred, labels=np.arange(n_classes), average="weighted", zero_division=0)),
        "ece": ece,
        "brier": brier_score(labels, probs, n_classes),
        "macro_map": macro_map(labels, probs, n_classes),
    }


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.long)
    log_t = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=80, line_search_fn="strong_wolfe")
    criterion = torch.nn.CrossEntropyLoss()
    def closure():
        optimizer.zero_grad()
        t = log_t.exp().clamp(0.05, 10.0)
        loss = criterion(x / t, y)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(log_t.exp().detach().clamp(0.05, 10.0))


def per_class(labels: np.ndarray, logits: np.ndarray, names: list[str]) -> pd.DataFrame:
    pred = logits.argmax(axis=1)
    idx = np.arange(len(names))
    p, r, f, s = precision_recall_fscore_support(labels, pred, labels=idx, zero_division=0)
    return pd.DataFrame({"label_index": idx, "label": names, "precision": p, "recall": r, "f1": f, "support": s.astype(int)})


def bootstrap(labels: np.ndarray, logits: np.ndarray, n_classes: int, repetitions: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(labels)
    values = {"accuracy": [], "macro_f1": [], "weighted_f1": [], "macro_map": []}
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    for _ in range(repetitions):
        idx = rng.integers(0, n, n)
        y = labels[idx]
        p = pred[idx]
        pr = probs[idx]
        values["accuracy"].append(float(accuracy_score(y, p)))
        values["macro_f1"].append(float(f1_score(y, p, labels=np.arange(n_classes), average="macro", zero_division=0)))
        values["weighted_f1"].append(float(f1_score(y, p, labels=np.arange(n_classes), average="weighted", zero_division=0)))
        values["macro_map"].append(macro_map(y, pr, n_classes))
    result = {}
    for name, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        result[name] = {
            "mean": float(np.nanmean(arr)),
            "lower_95": float(np.nanpercentile(arr, 2.5)),
            "upper_95": float(np.nanpercentile(arr, 97.5)),
        }
    return result


def infer(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for clips, labels, _ in loader:
            clips = clips.to(device)
            logits_all.append(model(clips).cpu().numpy())
            labels_all.append(labels.numpy())
    elapsed = time.perf_counter() - start
    return np.concatenate(labels_all), np.concatenate(logits_all), elapsed


def save_reliability(df: pd.DataFrame, path_csv: Path, path_png: Path, title: str):
    df.to_csv(path_csv, index=False)
    valid = df[df["count"] > 0]
    plt.figure(figsize=(5.5, 5.0))
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.plot(valid["confidence"], valid["accuracy"], marker="o")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path_png, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Extended MEVA evaluation with calibration and bootstrap CIs.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--calibration-split", default="val")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    done = output / "extended_complete.json"
    if done.exists() and (output / "metrics.json").exists():
        print(f"Extended evaluation already complete: {output}")
        return

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, device)
    label_map = checkpoint["label_map"]
    n_classes = len(label_map)
    names = class_names_from_map(label_map, n_classes)
    frames = int(checkpoint.get("frames", 16))
    size = int(checkpoint.get("size", 112))
    actor_crop = bool(checkpoint.get("actor_crop", True))
    backbone = checkpoint.get("backbone", "r3d_18")

    model = build_activity_model(n_classes, backbone=backbone, pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(checkpoint["model"])

    def make_loader(split):
        ds = MevaActivityDataset(args.manifest, split, frames, size, actor_crop, False)
        return ds, DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate)

    val_ds, val_loader = make_loader(args.calibration_split)
    test_ds, test_loader = make_loader(args.split)
    val_labels, val_logits, val_seconds = infer(model, val_loader, device)
    test_labels, test_logits, test_seconds = infer(model, test_loader, device)

    raw = metrics(test_labels, test_logits, n_classes)
    temperature = fit_temperature(val_logits, val_labels)
    calibrated_logits = test_logits / temperature
    calibrated = metrics(test_labels, calibrated_logits, n_classes)
    boot = bootstrap(test_labels, test_logits, n_classes, args.bootstrap, args.seed)

    raw_per_class = per_class(test_labels, test_logits, names)
    raw_per_class.to_csv(output / "test_per_class.csv", index=False)
    matrix = confusion_matrix(test_labels, test_logits.argmax(axis=1), labels=np.arange(n_classes))
    pd.DataFrame(matrix, index=names, columns=names).to_csv(output / "test_confusion_matrix.csv")
    np.savez_compressed(output / "predictions.npz", labels=test_labels, logits=test_logits, calibrated_logits=calibrated_logits)

    raw_ece, raw_bins = calibration_stats(test_labels, softmax(test_logits))
    cal_ece, cal_bins = calibration_stats(test_labels, softmax(calibrated_logits))
    save_reliability(raw_bins, output / "reliability_raw.csv", output / "reliability_raw.png", "Reliability before calibration")
    save_reliability(cal_bins, output / "reliability_calibrated.csv", output / "reliability_calibrated.png", "Reliability after temperature scaling")

    parameters = int(sum(p.numel() for p in model.parameters()))
    payload = dict(raw)
    payload.update(
        {
            "raw": raw,
            "calibrated": calibrated,
            "temperature": temperature,
            "bootstrap_95_ci": boot,
            "samples": len(test_ds),
            "calibration_samples": len(val_ds),
            "inference_seconds": test_seconds,
            "seconds_per_clip": test_seconds / max(1, len(test_ds)),
            "calibration_inference_seconds": val_seconds,
            "parameter_count": parameters,
            "checkpoint_size_mb": checkpoint_path.stat().st_size / (1024 ** 2),
            "device": str(device),
            "raw_ece_check": raw_ece,
            "calibrated_ece_check": cal_ece,
        }
    )
    atomic_json(payload, output / "metrics.json")
    report = [
        "# Extended MEVA Activity Evaluation",
        "",
        f"- Samples: **{len(test_ds)}**",
        f"- Accuracy: **{raw['accuracy']:.4f}**",
        f"- Macro-F1: **{raw['macro_f1']:.4f}**",
        f"- Weighted-F1: **{raw['weighted_f1']:.4f}**",
        f"- Macro-mAP: **{raw['macro_map']:.4f}**",
        f"- ECE before calibration: **{raw['ece']:.4f}**",
        f"- ECE after calibration: **{calibrated['ece']:.4f}**",
        f"- Temperature: **{temperature:.4f}**",
        f"- Seconds per clip: **{payload['seconds_per_clip']:.4f}**",
        "",
        "Calibration uses only the validation split. Accuracy and F1 are unchanged by temperature scaling.",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    atomic_json({"status": "complete", "completed_at": pd.Timestamp.utcnow().isoformat()}, done)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

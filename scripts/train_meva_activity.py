from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath

_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from incidentgraph.deep.activity_model import build_activity_model
from incidentgraph.deep.metrics import classification_metrics
from incidentgraph.deep.video_dataset import MevaActivityDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate(batch):
    clips, labels, metadata = zip(*batch)
    return torch.stack(clips), torch.stack(labels), list(metadata)


def read_split_label_indices(manifest_path: str | Path, split: str) -> list[int]:
    labels: list[int] = []
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("split")) != split:
                continue
            if "label_index" not in row:
                raise KeyError("Manifest rows must contain a 'label_index' field.")
            labels.append(int(row["label_index"]))
    if not labels:
        raise ValueError(f"No samples found for split '{split}'.")
    return labels


def resolve_class_names(label_map: object, num_classes: int) -> list[str]:
    names = [f"class_{index}" for index in range(num_classes)]

    if isinstance(label_map, list):
        for index, name in enumerate(label_map[:num_classes]):
            names[index] = str(name)
        return names

    if not isinstance(label_map, dict):
        return names

    # Expected project format: {"activity_name": integer_index}.
    if all(isinstance(value, int) for value in label_map.values()):
        for name, index in label_map.items():
            if 0 <= int(index) < num_classes:
                names[int(index)] = str(name)
        return names

    # Also support {"0": "activity_name"}.
    for index_text, name in label_map.items():
        try:
            index = int(index_text)
        except (TypeError, ValueError):
            continue
        if 0 <= index < num_classes:
            names[index] = str(name)
    return names


def compute_class_weights(
    train_labels: list[int],
    num_classes: int,
    power: float,
    max_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes)
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"Training split has no samples for class indices: {missing}")

    # Tempered inverse-frequency weighting. power=0.5 uses inverse square-root
    # weights and is less aggressive than raw inverse-frequency weighting.
    weights = np.power(counts.mean() / counts.astype(np.float64), power)
    weights = weights / weights.mean()
    if max_weight > 0:
        weights = np.minimum(weights, max_weight)
        weights = weights / weights.mean()
    return counts, weights.astype(np.float32)


def per_class_dataframe(
    labels: np.ndarray,
    logits: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    predictions = logits.argmax(axis=1)
    indices = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=indices,
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "label_index": indices,
            "label": class_names,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip: float = 0.0,
) -> tuple[dict, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []

    for clips, labels, _ in loader:
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        autocast_enabled = device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            logits = model(clips)
            loss = criterion(logits, labels)

        if training:
            if scaler is None:
                raise RuntimeError("A gradient scaler is required for training.")
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

        losses.append(float(loss.detach().cpu()))
        logits_all.append(logits.detach().cpu().numpy())
        labels_all.append(labels.detach().cpu().numpy())

    if not logits_all:
        raise RuntimeError("The data loader yielded no batches.")

    logits_np = np.concatenate(logits_all)
    labels_np = np.concatenate(labels_all)
    result = classification_metrics(logits_np, labels_np)
    result["loss"] = float(np.mean(losses))
    return result, labels_np, logits_np


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a balanced 3D CNN on real MEVA activity annotations."
    )
    parser.add_argument("--manifest", default="data/processed/meva_activity/manifest.jsonl")
    parser.add_argument("--labels", default="data/processed/meva_activity/labels.json")
    parser.add_argument("--output", default="outputs/meva_activity_balanced")
    parser.add_argument("--backbone", choices=["r3d_18", "tiny3d"], default="r3d_18")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--full-frame", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")

    parser.add_argument(
        "--balance-mode",
        choices=["none", "loss", "sampler"],
        default="loss",
        help=(
            "Class-imbalance strategy. 'loss' uses tempered class-weighted cross-entropy; "
            "'sampler' uses a weighted random sampler. Do not combine both in one run."
        ),
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="Exponent for inverse-frequency balancing; 0.5 is inverse square-root weighting.",
    )
    parser.add_argument("--max-class-weight", type=float, default=5.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    args = parser.parse_args()

    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1.")
    if not 0.0 <= args.class_weight_power <= 1.0:
        raise SystemExit("--class-weight-power must be between 0 and 1.")
    if args.patience < 1:
        raise SystemExit("--patience must be at least 1.")

    seed_everything(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    label_map = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    num_classes = len(label_map)
    if num_classes < 2:
        raise SystemExit("At least two activity classes are required for training.")
    class_names = resolve_class_names(label_map, num_classes)

    train_data = MevaActivityDataset(
        args.manifest,
        "train",
        args.frames,
        args.size,
        not args.full_frame,
        True,
    )
    try:
        val_data = MevaActivityDataset(
            args.manifest,
            "val",
            args.frames,
            args.size,
            not args.full_frame,
            False,
        )
    except ValueError:
        val_data = MevaActivityDataset(
            args.manifest,
            "test",
            args.frames,
            args.size,
            not args.full_frame,
            False,
        )

    train_labels = read_split_label_indices(args.manifest, "train")
    if len(train_labels) != len(train_data):
        raise RuntimeError(
            "Manifest/train-dataset order could not be verified: "
            f"manifest has {len(train_labels)} train rows but dataset has {len(train_data)} samples."
        )

    class_counts, class_weights = compute_class_weights(
        train_labels,
        num_classes,
        args.class_weight_power,
        args.max_class_weight,
    )

    balance_table = pd.DataFrame(
        {
            "label_index": np.arange(num_classes),
            "label": class_names,
            "train_count": class_counts,
            "class_weight": class_weights,
        }
    )
    balance_table.to_csv(output / "class_balance.csv", index=False)

    data_generator = torch.Generator()
    data_generator.manual_seed(args.seed)

    sampler = None
    shuffle = True
    if args.balance_mode == "sampler":
        sample_weights = class_weights[np.asarray(train_labels, dtype=np.int64)]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_labels),
            replacement=True,
            generator=data_generator,
        )
        shuffle = False

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        generator=data_generator if sampler is None else None,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Device: {device}")
    print(
        f"Train samples: {len(train_data)} | Validation samples: {len(val_data)} | "
        f"Classes: {num_classes}"
    )
    print(
        f"Balance mode: {args.balance_mode} | "
        f"train count range: {int(class_counts.min())}-{int(class_counts.max())} | "
        f"weight range: {float(class_weights.min()):.3f}-{float(class_weights.max()):.3f}"
    )

    model = build_activity_model(
        num_classes,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("The model has no trainable parameters.")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.min_lr,
    )

    loss_weight = None
    if args.balance_mode == "loss":
        loss_weight = torch.as_tensor(class_weights, dtype=torch.float32, device=device)

    train_criterion = nn.CrossEntropyLoss(
        weight=loss_weight,
        label_smoothing=args.label_smoothing,
    )
    # Validation loss remains unweighted so it is comparable across balancing strategies.
    eval_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    config = vars(args) | {
        "num_classes": num_classes,
        "label_map": label_map,
        "device_resolved": str(device),
        "train_class_counts": class_counts.tolist(),
        "resolved_class_weights": class_weights.tolist(),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        train_metrics, _, _ = run_epoch(
            model,
            train_loader,
            train_criterion,
            device,
            optimizer,
            scaler,
            args.grad_clip,
        )
        with torch.no_grad():
            val_metrics, val_labels, val_logits = run_epoch(
                model,
                val_loader,
                eval_criterion,
                device,
            )

        scheduler.step(val_metrics["macro_f1"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        row = {"epoch": epoch, "lr": current_lr}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)

        val_per_class = per_class_dataframe(val_labels, val_logits, class_names)
        val_per_class.to_csv(output / "val_per_class_latest.csv", index=False)

        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"lr={current_lr:.2e} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_f1={train_metrics['macro_f1']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "label_map": label_map,
            "backbone": args.backbone,
            "frames": args.frames,
            "size": args.size,
            "actor_crop": not args.full_frame,
            "metrics": val_metrics,
            "balance_mode": args.balance_mode,
            "class_counts": class_counts.tolist(),
            "class_weights": class_weights.tolist(),
        }
        torch.save(checkpoint, output / "last.pt")

        improved = val_metrics["macro_f1"] > best_f1 + args.min_delta
        if improved:
            best_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(checkpoint, output / "best.pt")
            val_per_class.to_csv(output / "best_val_per_class.csv", index=False)
            predictions = val_logits.argmax(axis=1)
            matrix = confusion_matrix(
                val_labels,
                predictions,
                labels=np.arange(num_classes),
            )
            pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
                output / "best_val_confusion_matrix.csv"
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping at epoch {epoch}: no macro-F1 improvement greater than "
                f"{args.min_delta:g} for {args.patience} epochs."
            )
            break

    print(f"Best validation macro-F1: {best_f1:.4f} at epoch {best_epoch}")
    print(f"Checkpoint: {output / 'best.pt'}")
    print(f"Class balance table: {output / 'class_balance.csv'}")
    print(f"Best per-class metrics: {output / 'best_val_per_class.csv'}")


if __name__ == "__main__":
    main()

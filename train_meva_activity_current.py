from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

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


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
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
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        losses.append(float(loss.detach().cpu()))
        logits_all.append(logits.detach().cpu().numpy())
        labels_all.append(labels.detach().cpu().numpy())
    logits_np = np.concatenate(logits_all)
    labels_np = np.concatenate(labels_all)
    result = classification_metrics(logits_np, labels_np)
    result["loss"] = float(np.mean(losses))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a 3D CNN on real MEVA activity annotations.")
    parser.add_argument("--manifest", default="data/processed/meva_activity/manifest.jsonl")
    parser.add_argument("--labels", default="data/processed/meva_activity/labels.json")
    parser.add_argument("--output", default="outputs/meva_activity")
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
    args = parser.parse_args()

    seed_everything(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    label_map = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    num_classes = len(label_map)
    if num_classes < 2:
        raise SystemExit("At least two activity classes are required for training.")

    train_data = MevaActivityDataset(args.manifest, "train", args.frames, args.size, not args.full_frame, True)
    try:
        val_data = MevaActivityDataset(args.manifest, "val", args.frames, args.size, not args.full_frame, False)
    except ValueError:
        val_data = MevaActivityDataset(args.manifest, "test", args.frames, args.size, not args.full_frame, False)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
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
    print(f"Train samples: {len(train_data)} | Validation samples: {len(val_data)} | Classes: {num_classes}")

    model = build_activity_model(
        num_classes,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history: list[dict] = []
    best_f1 = -1.0
    config = vars(args) | {"num_classes": num_classes, "label_map": label_map, "device_resolved": str(device)}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        row = {"epoch": epoch}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} train_f1={train_metrics['macro_f1']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['macro_f1']:.4f} "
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
        }
        torch.save(checkpoint, output / "last.pt")
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(checkpoint, output / "best.pt")
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Checkpoint: {output / 'best.pt'}")


if __name__ == "__main__":
    main()

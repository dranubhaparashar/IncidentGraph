from __future__ import annotations

import sys
from pathlib import Path as _BootstrapPath
_PROJECT_ROOT = _BootstrapPath(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from incidentgraph.deep.reid_dataset import MevidTrackDataset
from incidentgraph.deep.reid_model import VideoReIDNet, batch_hard_triplet_loss


def collate(batch):
    clips, labels, metadata = zip(*batch)
    return torch.stack(clips), torch.stack(labels), list(metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a compact video person-ReID baseline on MEVID tracklets.")
    parser.add_argument("--root", default="data/external/mevid")
    parser.add_argument("--output", default="outputs/mevid_reid")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--triplet-weight", type=float, default=1.0)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    dataset = MevidTrackDataset(
        root / "bbox_train",
        root / "train_name.txt",
        root / "track_train_info.txt",
        args.frames,
        args.size,
        True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate, drop_last=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoReIDNet(len(dataset.identity_to_class), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = ce_sum = tri_sum = correct = total = 0.0
        for clips, labels, _ in loader:
            clips, labels = clips.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                embeddings, logits = model(clips)
                ce = criterion(logits, labels)
                tri = batch_hard_triplet_loss(embeddings, labels)
                loss = ce + args.triplet_weight * tri
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch = len(labels)
            loss_sum += float(loss.detach()) * batch
            ce_sum += float(ce.detach()) * batch
            tri_sum += float(tri.detach()) * batch
            correct += float((logits.argmax(1) == labels).sum())
            total += batch
        row = {"epoch": epoch, "loss": loss_sum / total, "ce": ce_sum / total, "triplet": tri_sum / total, "accuracy": correct / total}
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(f"Epoch {epoch:03d}/{args.epochs} loss={row['loss']:.4f} acc={row['accuracy']:.4f}")
        torch.save({"model": model.state_dict(), "identity_to_class": dataset.identity_to_class, "frames": args.frames, "size": args.size}, output / "last.pt")
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"Saved checkpoint: {output / 'last.pt'}")


if __name__ == "__main__":
    main()

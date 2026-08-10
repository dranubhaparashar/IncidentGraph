from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

KINETICS_MEAN = np.asarray([0.43216, 0.394666, 0.37645], dtype=np.float32)
KINETICS_STD = np.asarray([0.22803, 0.22145, 0.216989], dtype=np.float32)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def nearest_box(boxes: dict[str, list[int]] | None, frame_index: int) -> tuple[int, int, int, int] | None:
    if not boxes:
        return None
    numeric = [(abs(int(key) - frame_index), value) for key, value in boxes.items()]
    _, box = min(numeric, key=lambda item: item[0])
    if len(box) != 4:
        return None
    return tuple(int(v) for v in box)


def pad_box(box: tuple[int, int, int, int], width: int, height: int, fraction: float = 0.15) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = int(round(bw * fraction))
    py = int(round(bh * fraction))
    return max(0, x1 - px), max(0, y1 - py), min(width, x2 + px), min(height, y2 + py)


def sample_indices(start: int, end: int, frames: int, jitter: bool) -> list[int]:
    if end < start:
        start, end = end, start
    if frames <= 1:
        return [(start + end) // 2]
    points = np.linspace(start, end, frames)
    if jitter and end > start:
        step = max(1.0, (end - start) / frames)
        points += np.random.uniform(-0.35 * step, 0.35 * step, size=frames)
    return [int(np.clip(round(value), start, end)) for value in points]


def decode_frames(video_path: str, indices: list[int]) -> list[np.ndarray]:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    frames: list[np.ndarray] = []
    last_good: np.ndarray | None = None
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok or frame is None:
            if last_good is None:
                capture.release()
                raise RuntimeError(f"Unable to decode frame {index} from {video_path}")
            frame = last_good.copy()
        last_good = frame
        frames.append(frame)
    capture.release()
    return frames


def spatial_transform_clip(frames: list[np.ndarray], size: int, train: bool) -> list[np.ndarray]:
    if not frames:
        raise ValueError("Cannot transform an empty clip")
    converted = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
    height, width = converted[0].shape[:2]
    scale = size / min(height, width)
    target_width = max(size, int(round(width * scale)))
    target_height = max(size, int(round(height * scale)))
    resized = [cv2.resize(image, (target_width, target_height)) for image in converted]
    if train:
        top = random.randint(0, max(0, target_height - size))
        left = random.randint(0, max(0, target_width - size))
        flip = random.random() < 0.5
    else:
        top = max(0, (target_height - size) // 2)
        left = max(0, (target_width - size) // 2)
        flip = False
    output: list[np.ndarray] = []
    for image in resized:
        if flip:
            image = np.ascontiguousarray(image[:, ::-1])
        output.append(image[top : top + size, left : left + size])
    return output


class MevaActivityDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path,
        split: str,
        frames: int = 16,
        size: int = 112,
        actor_crop: bool = True,
        train_augment: bool = True,
    ) -> None:
        all_rows = load_jsonl(manifest)
        self.rows = [row for row in all_rows if row.get("split") == split]
        self.split = split
        self.frames = frames
        self.size = size
        self.actor_crop = actor_crop
        self.train = split == "train" and train_augment
        if not self.rows:
            raise ValueError(f"No samples for split={split!r} in {manifest}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        row = self.rows[index]
        indices = sample_indices(int(row["start_frame"]), int(row["end_frame"]), self.frames, self.train)
        frames = decode_frames(row["video_path"], indices)
        actor = row.get("primary_actor") or {}
        boxes = actor.get("boxes") if isinstance(actor, dict) else None
        cropped: list[np.ndarray] = []
        for frame_index, frame in zip(indices, frames):
            if self.actor_crop:
                box = nearest_box(boxes, frame_index)
                if box is not None:
                    height, width = frame.shape[:2]
                    x1, y1, x2, y2 = pad_box(box, width, height)
                    if x2 > x1 and y2 > y1:
                        frame = frame[y1:y2, x1:x2]
            cropped.append(frame)
        transformed = spatial_transform_clip(cropped, self.size, self.train)
        processed: list[np.ndarray] = []
        for image in transformed:
            image = image.astype(np.float32) / 255.0
            image = (image - KINETICS_MEAN) / KINETICS_STD
            processed.append(image)
        clip = np.stack(processed, axis=0)  # T,H,W,C
        tensor = torch.from_numpy(clip).permute(3, 0, 1, 2).contiguous()  # C,T,H,W
        target = torch.tensor(int(row["label_index"]), dtype=torch.long)
        metadata = {"sample_id": row["sample_id"], "label": row["label"], "video_name": row["video_name"]}
        return tensor, target, metadata

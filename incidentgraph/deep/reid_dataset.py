from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(slots=True)
class TrackInfo:
    start: int
    end: int
    person_id: int
    outfit_id: int
    camera_id: int


def read_tracks(path: str | Path) -> list[TrackInfo]:
    tracks: list[TrackInfo] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        values = [int(value) for value in line.split()]
        if len(values) != 5:
            raise ValueError(f"Malformed track row in {path}: {line}")
        tracks.append(TrackInfo(*values))
    return tracks


def read_names(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_image(root: Path, name: str) -> Path:
    candidate = root / name
    if candidate.exists():
        return candidate
    candidate = root / Path(name).name
    if candidate.exists():
        return candidate
    # MEVID archives can include one extra top-level folder.
    matches = list(root.glob(f"*/{name}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate MEVID image {name} under {root}")


def sample_track_indices(start: int, end: int, frames: int, train: bool) -> list[int]:
    count = end - start + 1
    if count <= 0:
        raise ValueError(f"Invalid track range: {start}, {end}")
    if train and count >= frames:
        bins = np.linspace(start, end + 1, frames + 1)
        return [random.randrange(int(bins[i]), max(int(bins[i]) + 1, int(bins[i + 1]))) for i in range(frames)]
    return [int(round(value)) for value in np.linspace(start, end, frames)]


def transform_frames(images: list[np.ndarray], size: int, train: bool) -> torch.Tensor:
    flip = train and random.random() < 0.5
    output: list[np.ndarray] = []
    for image in images:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if flip:
            image = np.ascontiguousarray(image[:, ::-1])
        image = cv2.resize(image, (size, size)).astype(np.float32) / 255.0
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        output.append(image)
    return torch.from_numpy(np.stack(output)).permute(0, 3, 1, 2).contiguous()  # T,C,H,W


class MevidTrackDataset(Dataset):
    def __init__(
        self,
        image_root: str | Path,
        names_file: str | Path,
        tracks_file: str | Path,
        frames: int = 8,
        size: int = 224,
        train: bool = False,
    ) -> None:
        self.image_root = Path(image_root)
        self.names = read_names(names_file)
        self.tracks = read_tracks(tracks_file)
        self.frames = frames
        self.size = size
        self.train = train
        identities = sorted({track.person_id for track in self.tracks})
        self.identity_to_class = {identity: index for index, identity in enumerate(identities)}

    def __len__(self) -> int:
        return len(self.tracks)

    def __getitem__(self, index: int):
        track = self.tracks[index]
        indices = sample_track_indices(track.start, track.end, self.frames, self.train)
        images: list[np.ndarray] = []
        for frame_index in indices:
            path = resolve_image(self.image_root, self.names[frame_index])
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Unable to decode {path}")
            images.append(image)
        clip = transform_frames(images, self.size, self.train)
        label = torch.tensor(self.identity_to_class[track.person_id], dtype=torch.long)
        meta = {
            "track_index": index,
            "person_id": track.person_id,
            "outfit_id": track.outfit_id,
            "camera_id": track.camera_id,
        }
        return clip, label, meta

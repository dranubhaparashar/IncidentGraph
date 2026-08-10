from __future__ import annotations

import numpy as np


def expected_calibration_error(confidence: np.ndarray, correctness: np.ndarray, bins: int = 10) -> float:
    confidence = np.asarray(confidence, dtype=float)
    correctness = np.asarray(correctness, dtype=float)
    if confidence.size == 0:
        return 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        mask = (confidence > left) & (confidence <= right)
        if mask.any():
            ece += mask.mean() * abs(correctness[mask].mean() - confidence[mask].mean())
    return float(ece)


def brier_score(confidence: np.ndarray, correctness: np.ndarray) -> float:
    confidence = np.asarray(confidence, dtype=float)
    correctness = np.asarray(correctness, dtype=float)
    if confidence.size == 0:
        return 0.0
    return float(np.mean((confidence - correctness) ** 2))

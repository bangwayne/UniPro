from __future__ import annotations

import numpy as np

from .inference import InferenceCore


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0 if gt.sum() == 0 else 0.0
    return 2.0 * intersection / denom


class Stage1InferenceCore(InferenceCore):
    pass

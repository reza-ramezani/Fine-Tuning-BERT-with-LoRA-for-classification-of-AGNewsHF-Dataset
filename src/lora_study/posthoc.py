"""Post-hoc statistics computed from saved predictions: no training, no GPU.

Every function is NumPy-only so the published numbers can be recomputed and tested in CI.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .diagnostics import risk_coverage
from .metrics import softmax


def ensemble_accuracy(logits: Sequence[np.ndarray], labels: np.ndarray) -> float:
    """Accuracy of the average predicted distribution of several seeds."""
    probs = np.mean([softmax(x) for x in logits], axis=0)
    return float((probs.argmax(axis=1) == labels).mean())


def selective_accuracy(logits: np.ndarray, labels: np.ndarray, coverage: float) -> float:
    """Accuracy on the ``coverage`` share of documents with the highest confidence."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    _, risk = risk_coverage(logits, labels)
    return float(1 - risk[max(1, round(coverage * len(labels))) - 1])


def holm_reject(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down correction for a family of tests; results keep the input order."""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    reject = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        reject[i] = True
    return reject


def unanimous_errors(predictions: Sequence[np.ndarray], labels: np.ndarray) -> np.ndarray:
    """Indices of documents that every model gets wrong (hard cases or label noise)."""
    wrong = np.stack([p != labels for p in predictions])
    return np.flatnonzero(wrong.all(axis=0))

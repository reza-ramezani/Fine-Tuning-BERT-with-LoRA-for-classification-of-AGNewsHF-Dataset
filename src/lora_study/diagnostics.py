"""Analyses that need no training: selective prediction, stability, similarity, perturbations.

NumPy and the standard library only, so everything here is unit-tested without a GPU.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from itertools import combinations

import numpy as np

from .metrics import softmax


def risk_coverage(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error rate among the most confident documents, at every coverage level."""
    probs = softmax(logits)
    order = np.argsort(-probs.max(axis=1), kind="stable")
    errors = (probs.argmax(axis=1) != labels)[order]
    counts = np.arange(1, len(labels) + 1)
    return counts / len(labels), np.cumsum(errors) / counts


def aurc(logits: np.ndarray, labels: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    return float(risk_coverage(logits, labels)[1].mean())


def seed_churn(predictions: Sequence[np.ndarray]) -> float:
    """Mean share of documents on which two seeds of one method disagree."""
    if len(predictions) < 2:
        return float("nan")
    return float(np.mean([(a != b).mean() for a, b in combinations(predictions, 2)]))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear centred kernel alignment of two representations (Kornblith et al., 2019)."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    cross = np.linalg.norm(y.T @ x) ** 2
    return float(cross / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def typos(text: str, rng: random.Random, rate: float = 0.1) -> str:
    """Swap two inner letters in about ``rate`` of the words."""
    words = text.split()
    for i, word in enumerate(words):
        if len(word) > 3 and rng.random() < rate:
            j = rng.randrange(1, len(word) - 2)
            words[i] = word[:j] + word[j + 1] + word[j] + word[j + 2 :]
    return " ".join(words)


def drop_words(text: str, rng: random.Random, rate: float = 0.15) -> str:
    """Delete about ``rate`` of the words, always keeping at least one."""
    words = text.split()
    kept = [w for w in words if rng.random() >= rate]
    return " ".join(kept or words[:1])


def truncate_half(text: str, rng: random.Random) -> str:
    """Keep the first half of the words."""
    words = text.split()
    return " ".join(words[: max(1, len(words) // 2)])


PERTURBATIONS = {"typos": typos, "word_drop": drop_words, "first_half": truncate_half}


def perturb(texts: Sequence[str], name: str, seed: int = 0) -> list[str]:
    """Apply one named perturbation; the same seed gives every model the same inputs."""
    rng = random.Random(seed)
    return [PERTURBATIONS[name](text, rng) for text in texts]

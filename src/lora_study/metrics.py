"""Classification and calibration metrics on logits (NumPy only).

Calibration: a classifier is calibrated if, among predictions made with confidence ``p``,
a fraction ``p`` are correct. We report Expected / Maximum Calibration Error (equal-width
bins on the top-label confidence), multiclass Brier score and NLL, and the effect of
post-hoc **temperature scaling** fitted on the validation set only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    return float((labels == preds).mean()) if len(labels) else 0.0


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(cm: np.ndarray) -> float:
    return float(per_class_f1(cm).mean())


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


@dataclass(frozen=True)
class Bin:
    lower: float
    upper: float
    count: int
    accuracy: float
    confidence: float


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[Bin]:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[Bin] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        bins.append(
            Bin(
                lo,
                hi,
                n,
                float(correct[mask].mean()) if n else 0.0,
                float(conf[mask].mean()) if n else 0.0,
            )
        )
    return bins


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: bin-mass-weighted |accuracy - confidence|."""
    total = len(labels)
    if total == 0:
        return 0.0
    return float(
        sum(
            b.count / total * abs(b.accuracy - b.confidence)
            for b in reliability_bins(probs, labels, n_bins)
        )
    )


def mce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Maximum calibration error over non-empty bins."""
    gaps = [
        abs(b.accuracy - b.confidence) for b in reliability_bins(probs, labels, n_bins) if b.count
    ]
    return float(max(gaps)) if gaps else 0.0


def fit_temperature(logits: np.ndarray, labels: np.ndarray, iterations: int = 80) -> float:
    """Temperature minimising validation NLL.

    NLL is convex in the inverse temperature ``beta = 1 / T``, so golden-section search on
    ``beta`` finds the global optimum without gradients.
    """
    golden = (np.sqrt(5.0) - 1.0) / 2.0
    lo, hi = 0.05, 20.0

    def loss(beta: float) -> float:
        return nll(softmax(logits, temperature=1.0 / beta), labels)

    c, d = hi - golden * (hi - lo), lo + golden * (hi - lo)
    fc, fd = loss(c), loss(d)
    for _ in range(iterations):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - golden * (hi - lo)
            fc = loss(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + golden * (hi - lo)
            fd = loss(d)
    return float(1.0 / ((lo + hi) / 2.0))


@dataclass(frozen=True)
class EvalMetrics:
    accuracy: float
    macro_f1: float
    per_class_f1: list[float]
    ece: float
    mce: float
    nll: float
    brier: float
    temperature: float
    ece_temp_scaled: float
    nll_temp_scaled: float


def evaluate_logits(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    n_classes: int,
    n_bins: int = 15,
) -> EvalMetrics:
    """Test-set metrics; the temperature is fitted on validation data only (no test leakage)."""
    probs = softmax(test_logits)
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(test_labels, preds, n_classes)
    temperature = fit_temperature(val_logits, val_labels)
    scaled = softmax(test_logits, temperature)
    return EvalMetrics(
        accuracy=accuracy(test_labels, preds),
        macro_f1=macro_f1(cm),
        per_class_f1=[float(x) for x in per_class_f1(cm)],
        ece=ece(probs, test_labels, n_bins),
        mce=mce(probs, test_labels, n_bins),
        nll=nll(probs, test_labels),
        brier=brier(probs, test_labels),
        temperature=temperature,
        ece_temp_scaled=ece(scaled, test_labels, n_bins),
        nll_temp_scaled=nll(scaled, test_labels),
    )

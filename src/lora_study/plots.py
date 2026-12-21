"""Figures (matplotlib, imported lazily so the core package stays light)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .metrics import reliability_bins, softmax
from .results import GroupSummary


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_params_vs_f1(summaries: Sequence[GroupSummary], path: str | Path) -> None:
    """Macro-F1 (mean ± 95% CI) against trainable-parameter count on a log axis."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for s in summaries:
        mean, half = s.metrics["macro_f1"]
        ax.errorbar(
            s.trainable_params,
            mean,
            yerr=0 if math.isnan(half) else half,
            fmt="o" if s.method == "lora" else "s",
            capsize=3,
            color="tab:blue" if s.method == "lora" else "tab:red",
        )
        ax.annotate(
            s.experiment,
            (s.trainable_params, mean),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
        )
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters")
    ax.set_ylabel("test macro-F1")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_reliability(
    val_logits: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    temperature: float,
    title: str,
    path: str | Path,
    n_bins: int = 15,
) -> None:
    """Reliability diagrams before and after temperature scaling."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (label, probs) in zip(
        axes,
        (
            ("uncalibrated", softmax(test_logits)),
            (f"T = {temperature:.2f}", softmax(test_logits, temperature)),
        ),
        strict=True,
    ):
        bins = [b for b in reliability_bins(probs, test_labels, n_bins) if b.count]
        centers = [(b.lower + b.upper) / 2 for b in bins]
        ax.bar(centers, [b.accuracy for b in bins], width=1 / n_bins, edgecolor="k", alpha=0.7)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"{title}: {label}")
        ax.set_xlabel("confidence")
    axes[0].set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

"""Error analysis: confusions, confident mistakes, and head-to-head disagreement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .metrics import confusion_matrix, softmax
from .stats import mcnemar_exact


def top_confusions(
    cm: np.ndarray, class_names: Sequence[str], k: int = 5
) -> list[tuple[str, str, int]]:
    """Largest off-diagonal cells as ``(true, predicted, count)``."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0]
    return [(class_names[i], class_names[j], int(off[i, j])) for i, j in order[:k] if off[i, j] > 0]


@dataclass(frozen=True)
class ConfidentError:
    index: int
    text: str
    true: str
    predicted: str
    confidence: float


def confident_errors(
    logits: np.ndarray,
    labels: np.ndarray,
    texts: Sequence[str],
    class_names: Sequence[str],
    k: int = 10,
) -> list[ConfidentError]:
    """The ``k`` wrong predictions made with the highest confidence (worst calibration cases)."""
    probs = softmax(logits)
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    wrong = np.flatnonzero(preds != labels)
    ranked = wrong[np.argsort(-conf[wrong])][:k]
    return [
        ConfidentError(
            int(i), texts[i], class_names[labels[i]], class_names[preds[i]], float(conf[i])
        )
        for i in ranked
    ]


@dataclass(frozen=True)
class Disagreement:
    both_correct: int
    a_only: int
    b_only: int
    both_wrong: int
    p_value: float  # exact McNemar test on the discordant pairs


def disagreement(logits_a: np.ndarray, logits_b: np.ndarray, labels: np.ndarray) -> Disagreement:
    correct_a = logits_a.argmax(axis=1) == labels
    correct_b = logits_b.argmax(axis=1) == labels
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((~correct_a & correct_b).sum())
    return Disagreement(
        both_correct=int((correct_a & correct_b).sum()),
        a_only=a_only,
        b_only=b_only,
        both_wrong=int((~correct_a & ~correct_b).sum()),
        p_value=mcnemar_exact(a_only, b_only),
    )


def _truncate(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_report(
    name_a: str,
    name_b: str,
    seed: int,
    class_names: Sequence[str],
    preds_a: dict[str, np.ndarray],
    preds_b: dict[str, np.ndarray],
    test_texts: Sequence[str],
    k: int = 8,
) -> str:
    labels = preds_a["test_labels"]
    n = len(class_names)
    lines = [f"# Error analysis: `{name_a}` vs. `{name_b}` (seed {seed})", ""]
    for name, preds in ((name_a, preds_a), (name_b, preds_b)):
        cm = confusion_matrix(labels, preds["test_logits"].argmax(axis=1), n)
        lines += [f"## `{name}`: most frequent confusions", ""]
        confusions = top_confusions(cm, class_names)
        lines += [f"- {t} -> {p}: {c}" for t, p, c in confusions] or ["- none"]
        lines += ["", f"### `{name}`: highest-confidence errors", ""]
        for e in confident_errors(preds["test_logits"], labels, test_texts, class_names, k):
            lines.append(
                f"- conf {e.confidence:.3f}, true **{e.true}**, predicted **{e.predicted}**: "
                f"{_truncate(e.text)}"
            )
        lines.append("")
    d = disagreement(preds_a["test_logits"], preds_b["test_logits"], labels)
    lines += [
        f"## Head-to-head ({len(labels)} test documents)",
        "",
        "| | `" + name_b + "` correct | `" + name_b + "` wrong |",
        "|---|---:|---:|",
        f"| `{name_a}` correct | {d.both_correct} | {d.a_only} |",
        f"| `{name_a}` wrong | {d.b_only} | {d.both_wrong} |",
        "",
        f"Exact McNemar test on the {d.a_only + d.b_only} discordant documents: "
        f"p = {d.p_value:.4g}.",
        "",
    ]
    return "\n".join(lines)

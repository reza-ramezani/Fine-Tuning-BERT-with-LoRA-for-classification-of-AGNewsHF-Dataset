"""Markdown / CSV tables for READMEs and papers."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence

from .results import GroupSummary
from .stats import format_ci


def _params(s: GroupSummary) -> str:
    return f"{s.trainable_params / 1e6:.2f}M ({s.trainable_pct:.2f}%)"


def _minutes(mean_half: tuple[float, float]) -> str:
    return format_ci(
        mean_half[0] / 60.0, mean_half[1] / 60.0 if not math.isnan(mean_half[1]) else math.nan, 1
    )


def _gigabytes(mean_half: tuple[float, float]) -> str:
    if math.isnan(mean_half[0]):
        return "n/a"
    half = mean_half[1] / 1024.0 if not math.isnan(mean_half[1]) else math.nan
    return format_ci(mean_half[0] / 1024.0, half, 2)


def main_table(summaries: Sequence[GroupSummary]) -> str:
    """Accuracy / F1 / calibration / cost, each as mean ± 95% CI over seeds."""
    lines = [
        "| Experiment | Trainable params | Accuracy | Macro-F1 | ECE | ECE (T-scaled) "
        "| Train time (min) | Peak GPU mem (GB) | Seeds |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    for s in summaries:
        m = s.metrics
        lines.append(
            f"| {s.experiment} | {_params(s)} | {format_ci(*m['accuracy'])} "
            f"| {format_ci(*m['macro_f1'])} "
            f"| {format_ci(*m['ece'])} | {format_ci(*m['ece_temp_scaled'])} "
            f"| {_minutes(m['train_seconds'])} | {_gigabytes(m['peak_memory_mb'])} | {s.n_seeds} |"
        )
    return "\n".join(lines) + "\n"


def per_class_table(summaries: Sequence[GroupSummary]) -> str:
    if not summaries:
        return ""
    names = summaries[0].class_names
    lines = ["| Experiment | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s in summaries:
        lines.append(
            f"| {s.experiment} | " + " | ".join(format_ci(*c) for c in s.per_class_f1) + " |"
        )
    return "\n".join(lines) + "\n"


def paired_table(diffs: dict[str, tuple[float, float, int]], reference: str, metric: str) -> str:
    lines = [
        f"| Experiment | Δ {metric} vs. {reference} (paired, 95% CI) | Pairs |",
        "|---|---|---:|",
    ]
    for name, (mean, half, n) in diffs.items():
        sig = ""
        if n >= 2 and not math.isnan(half):
            sig = " *" if abs(mean) > half else ""
        lines.append(f"| {name} | {format_ci(mean, half, 4)}{sig} | {n} |")
    lines.append("")
    lines.append("`*` = interval excludes zero.")
    return "\n".join(lines) + "\n"


def summaries_csv(summaries: Sequence[GroupSummary]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    metric_names = list(summaries[0].metrics) if summaries else []
    writer.writerow(
        ["experiment", "method", "factor", "level", "n_seeds", "trainable_params", "total_params"]
        + [f"{m}_{part}" for m in metric_names for part in ("mean", "ci95")]
    )
    for s in summaries:
        row = [
            s.experiment,
            s.method,
            s.factor,
            s.level,
            s.n_seeds,
            s.trainable_params,
            s.total_params,
        ]
        for m in metric_names:
            row += list(s.metrics[m])
        writer.writerow(row)
    return buf.getvalue()

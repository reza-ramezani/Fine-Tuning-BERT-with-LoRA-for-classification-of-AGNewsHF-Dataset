"""Per-run result records, their on-disk layout, and cross-seed aggregation.

Layout::

    <output_dir>/<suite>/<experiment>/seed_<seed>/
        result.json        metrics, parameter counts, time, memory
        predictions.npz    validation and test logits + labels (for calibration/error analysis)
"""

from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from .experiments import Experiment
from .stats import mean_ci, paired_difference


@dataclass
class RunResult:
    experiment: str
    seed: int
    method: str
    factor: str
    level: str
    learning_rate: float
    rank: int
    alpha: float
    dropout: float
    target_modules: list[str]
    class_names: list[str]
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
    trainable_params: int
    total_params: int
    train_seconds: float
    peak_memory_mb: float | None
    best_epoch: int
    best_val_accuracy: float
    extra: dict = field(default_factory=dict)

    @property
    def trainable_pct(self) -> float:
        return 100.0 * self.trainable_params / self.total_params


def run_dir(suite_dir: Path, experiment: str, seed: int) -> Path:
    return suite_dir / experiment / f"seed_{seed}"


def save_result(directory: Path, result: RunResult) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    # Written through a temporary file so an interrupted session cannot leave half a record.
    tmp = directory / "result.json.tmp"
    tmp.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    tmp.replace(directory / "result.json")


def load_result(path: Path) -> RunResult:
    raw = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in fields(RunResult)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path}: unexpected keys {sorted(unknown)}")
    return RunResult(**raw)


def load_suite_results(suite_dir: Path) -> list[RunResult]:
    return [load_result(p) for p in sorted(suite_dir.glob("*/seed_*/result.json"))]


def find_reusable(output_dir: Path, fingerprint: str, seed: int) -> Path | None:
    """Directory of a finished run, in any suite, with the same training fingerprint."""
    for path in sorted(output_dir.glob(f"*/*/seed_{seed}/result.json")):
        if load_result(path).extra.get("fingerprint") == fingerprint:
            if (path.parent / "predictions.npz").exists():
                return path.parent
    return None


def reuse_run(source: Path, target: Path, exp: Experiment) -> RunResult:
    """Copy a finished identical run under the name and role of ``exp``."""
    old = load_result(source / "result.json")
    extra = {**old.extra, "reused_from": f"{source.parent.parent.name}/{source.parent.name}"}
    result = replace(old, experiment=exp.name, factor=exp.factor, level=exp.level, extra=extra)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "predictions.npz", target / "predictions.npz")
    save_result(target, result)
    return result


def result_from(exp: Experiment, seed: int, **kwargs) -> RunResult:
    return RunResult(
        experiment=exp.name,
        seed=seed,
        method=exp.method,
        factor=exp.factor,
        level=exp.level,
        learning_rate=exp.learning_rate,
        rank=exp.rank,
        alpha=exp.alpha,
        dropout=exp.dropout,
        target_modules=list(exp.target_modules),
        **kwargs,
    )


SCALAR_METRICS = (
    "accuracy",
    "macro_f1",
    "ece",
    "mce",
    "nll",
    "brier",
    "ece_temp_scaled",
    "nll_temp_scaled",
    "temperature",
    "train_seconds",
    "peak_memory_mb",
    "best_val_accuracy",
)


@dataclass
class GroupSummary:
    experiment: str
    method: str
    factor: str
    level: str
    n_seeds: int
    trainable_params: int
    total_params: int
    metrics: dict[str, tuple[float, float]]  # name -> (mean, 95% half-width)
    per_class_f1: list[tuple[float, float]]
    class_names: list[str]

    @property
    def trainable_pct(self) -> float:
        return 100.0 * self.trainable_params / self.total_params


def summarize(
    results: Sequence[RunResult], order: Sequence[str] | None = None
) -> list[GroupSummary]:
    """Mean and 95% t-interval across seeds for every experiment."""
    groups: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        groups[r.experiment].append(r)
    names = [n for n in (order or sorted(groups)) if n in groups]
    summaries = []
    for name in names:
        runs = sorted(groups[name], key=lambda r: r.seed)
        first = runs[0]
        metrics: dict[str, tuple[float, float]] = {}
        for metric in SCALAR_METRICS:
            values = [getattr(r, metric) for r in runs if getattr(r, metric) is not None]
            metrics[metric] = mean_ci(values) if values else (math.nan, math.nan)
        per_class = [
            mean_ci([r.per_class_f1[i] for r in runs]) for i in range(len(first.class_names))
        ]
        summaries.append(
            GroupSummary(
                experiment=name,
                method=first.method,
                factor=first.factor,
                level=first.level,
                n_seeds=len(runs),
                trainable_params=first.trainable_params,
                total_params=first.total_params,
                metrics=metrics,
                per_class_f1=per_class,
                class_names=first.class_names,
            )
        )
    return summaries


def paired_vs_reference(
    results: Sequence[RunResult], reference: str, metric: str = "macro_f1"
) -> dict[str, tuple[float, float, int]]:
    """Paired (by seed) difference ``experiment - reference`` for every other experiment."""
    by_exp: dict[str, dict[int, float]] = defaultdict(dict)
    for r in results:
        value = getattr(r, metric)
        if value is not None:
            by_exp[r.experiment][r.seed] = value
    if reference not in by_exp:
        raise KeyError(f"reference experiment {reference!r} has no results")
    return {
        name: paired_difference(vals, by_exp[reference])
        for name, vals in by_exp.items()
        if name != reference
    }


def save_predictions(
    directory: Path,
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
) -> None:
    np.savez_compressed(
        directory / "predictions.npz",
        val_logits=val_logits.astype(np.float32),
        val_labels=val_labels.astype(np.int64),
        test_logits=test_logits.astype(np.float32),
        test_labels=test_labels.astype(np.int64),
    )


def load_predictions(directory: Path) -> dict[str, np.ndarray]:
    with np.load(directory / "predictions.npz") as data:
        return {k: data[k] for k in data.files}

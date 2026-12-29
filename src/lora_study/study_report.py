"""Rebuild the published tables and figures from the committed artifacts.

Input is a study directory (``results/study_v2``); nothing is trained or downloaded, so anyone
can regenerate every number in the documentation on a laptop.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import confusion_matrix, fit_temperature, reliability_bins, softmax
from .posthoc import ensemble_accuracy, holm_reject, selective_accuracy, unanimous_errors
from .results import load_predictions, load_suite_results, run_dir
from .stats import mean_ci

METHODS = ("full_ft", "lora_r4", "lora_r8", "lora_r16", "lora_r32")
NAMES = dict(
    zip(METHODS, ("Full FT", "LoRA r=4", "LoRA r=8", "LoRA r=16", "LoRA r=32"), strict=True)
)
# Okabe-Ito palette (colour-blind safe).
COLORS = dict(zip(METHODS, ("#000000", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"), strict=True))
PERTURBED = ("typos", "word_drop", "first_half", "back_translation")


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _ci(values, scale: float = 1.0, digits: int = 2) -> str:
    mean, half = mean_ci([v * scale for v in values])
    if np.isnan(half):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {half:.{digits}f}"


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


class Study:
    """All runs, predictions and diagnostics of one study directory."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.results, self.preds = {}, {}
        for suite in ("main", "ablation"):
            suite_dir = self.root / "results" / suite
            self.results[suite] = load_suite_results(suite_dir)
            if not self.results[suite]:
                raise FileNotFoundError(f"no results in {suite_dir}")
            for r in self.results[suite]:
                key = (suite, r.experiment, r.seed)
                self.preds[key] = load_predictions(run_dir(suite_dir, r.experiment, r.seed))
        diag = self.root / "results" / "main" / "diagnostics"
        self.efficiency = _read_csv(diag / "efficiency.csv")
        self.robustness = _read_csv(diag / "robustness.csv")
        self.cka = _read_csv(diag / "representation.csv")

    def runs(self, method: str, suite: str = "main"):
        return sorted(
            (r for r in self.results[suite] if r.experiment == method), key=lambda r: r.seed
        )

    def pred(self, method: str, seed: int, key: str = "test_logits", suite: str = "main"):
        return self.preds[(suite, method, seed)][key]

    @property
    def labels(self) -> np.ndarray:
        r = self.results["main"][0]
        return self.pred(r.experiment, r.seed, "test_labels")

    def timing(self, method: str, form: str, batch: int, column: str) -> list[float]:
        return [
            float(row[column])
            for row in self.efficiency
            if (row["experiment"], row["form"], int(row["batch_size"])) == (method, form, batch)
        ]

    def drops(self, method: str, variant: str) -> list[float]:
        """Accuracy change per seed, in points, relative to the clean subset."""
        acc = {
            (int(r["seed"]), r["variant"]): float(r["accuracy"])
            for r in self.robustness
            if r["experiment"] == method
        }
        return [100 * (acc[s, variant] - acc[s, "clean"]) for s, v in sorted(acc) if v == "clean"]


def quality_table(study: Study) -> str:
    rows = []
    for m in METHODS:
        runs = study.runs(m)
        logits = [study.pred(m, r.seed) for r in runs]
        rows.append(
            [
                NAMES[m],
                _ci([r.accuracy for r in runs], 100),
                _ci([r.macro_f1 for r in runs], 100),
                _ci([r.nll for r in runs], digits=3),
                _ci([r.brier for r in runs], digits=3),
                _ci([r.ece for r in runs], 100),
                _ci([r.ece_temp_scaled for r in runs], 100),
                _ci([r.temperature for r in runs]),
                f"{100 * ensemble_accuracy(logits, study.labels):.2f}",
                _ci([selective_accuracy(x, study.labels, 0.9) for x in logits], 100),
            ]
        )
    header = ["Method", "Accuracy %", "Macro-F1 %", "NLL", "Brier", "ECE %", "ECE % (T-scaled)"]
    header += ["Temperature", "5-seed ensemble acc. %", "Acc. % at 90% coverage"]
    return _table(header, rows)


def cost_table(study: Study) -> str:
    rows = []
    for m in METHODS:
        runs = study.runs(m)
        form = "full" if m == "full_ft" else "adapter"
        fast = "full" if m == "full_ft" else "merged"
        rows.append(
            [
                NAMES[m],
                f"{runs[0].trainable_params:,}",
                f"{runs[0].trainable_pct:.2f}",
                _ci([r.train_seconds / 60 for r in runs], digits=1),
                _ci([r.peak_memory_mb / 1024 for r in runs]),
                f"{np.mean(study.timing(m, form, 1, 'saved_mb')):.1f}",
                f"{np.mean(study.timing(m, form, 1, 'latency_ms')):.1f}",
                f"{np.mean(study.timing(m, fast, 1, 'latency_ms')):.1f}",
                f"{np.mean(study.timing(m, fast, 32, 'docs_per_second')):.0f}",
                f"{np.mean(study.timing(m, form, 1, 'train_cost_usd')):.3f}",
            ]
        )
    header = ["Method", "Trainable params", "Trainable %", "Train min", "Peak GPU GB", "Saved MB"]
    header += [
        "Latency ms (as saved)",
        "Latency ms (merged)",
        "Docs/s (batch 32)",
        "Train cost USD",
    ]
    return _table(header, rows)


def robustness_table(study: Study) -> str:
    rows = [[NAMES[m], *(_ci(study.drops(m, v)) for v in PERTURBED)] for m in METHODS]
    return _table(["Method", "Typos", "Word drop", "First half only", "Back-translation"], rows)


def significance_table(study: Study) -> str:
    rows = _read_csv(study.root / "report" / "mcnemar.csv")
    reject = holm_reject([float(r["p_value"]) for r in rows])
    groups = defaultdict(list)
    for row, significant in zip(rows, reject, strict=True):
        groups[row["b"]].append((row, significant))
    table = []
    for m in METHODS[1:]:
        items = groups[m]
        table.append(
            [
                NAMES[m],
                _ci(
                    [(int(r["b_only"]) - int(r["a_only"])) / len(study.labels) for r, _ in items],
                    100,
                ),
                f"{sum(float(r['p_value']) < 0.05 for r, _ in items)}/{len(items)}",
                f"{sum(s for _, s in items)}/{len(items)}",
            ]
        )
    header = ["vs. Full FT", "Δ accuracy (points, paired 95% CI)", "McNemar p<0.05 (seeds)"]
    return _table([*header, f"after Holm over {len(rows)} tests"], table)


def per_class_table(study: Study) -> str:
    classes = study.results["main"][0].class_names
    rows = [
        [
            NAMES[m],
            *(_ci([r.per_class_f1[i] for r in study.runs(m)], 100) for i in range(len(classes))),
        ]
        for m in METHODS
    ]
    return _table(["Method (F1 %)", *classes], rows)


def ablation_table(study: Study) -> str:
    groups = defaultdict(list)
    for r in study.results["ablation"]:
        groups[r.experiment].append(r)
    ordered = sorted(groups.items(), key=lambda kv: -np.mean([r.best_val_accuracy for r in kv[1]]))
    rows = [
        [
            f"`{name}`",
            len(runs),
            _ci([r.best_val_accuracy for r in runs], 100),
            _ci([r.accuracy for r in runs], 100),
            _ci([r.ece for r in runs], 100),
            f"{runs[0].trainable_params:,}",
        ]
        for name, runs in ordered
    ]
    header = ["Experiment", "Seeds", "Validation acc. %", "Test acc. %", "Test ECE %", "Trainable"]
    return _table(header, rows)


def results_markdown(study: Study) -> str:
    seeds = [r for r in study.results["main"]]
    preds = [study.pred(r.experiment, r.seed).argmax(1) for r in seeds]
    hard = unanimous_errors(preds, study.labels)
    trained = [r for s in study.results.values() for r in s if "reused_from" not in r.extra]
    hours = sum(r.train_seconds for r in trained) / 3600
    parts = [
        "# Full results\n",
        "Generated by `lora-study report` from `results/study_v2`; do not edit by hand. "
        "Intervals are 95% t-intervals over seeds. Definitions are in "
        "[METHODOLOGY.md](METHODOLOGY.md).\n",
        f"{len(trained)} training runs, {hours:.1f} GPU-hours in optimisation steps.\n",
        "## Quality and calibration\n",
        quality_table(study),
        "## Per-class F1\n",
        per_class_table(study),
        "## Significance\n",
        significance_table(study),
        "## Cost and efficiency\n",
        cost_table(study),
        "## Robustness (accuracy change in points, 1,000 test documents)\n",
        robustness_table(study),
        "## Ablation (sorted by validation accuracy)\n",
        "Single-seed rows are screening results and carry no interval.\n",
        ablation_table(study),
        "## Hard documents\n",
        f"{len(hard)} of {len(study.labels):,} test documents "
        f"({100 * len(hard) / len(study.labels):.1f}%) are misclassified by all "
        f"{len(preds)} main-suite models. They are candidates for label noise or genuinely "
        "ambiguous topics; this was not verified by hand.\n",
    ]
    return "\n".join(parts)


def make_figures(study: Study, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 9,
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    x = np.arange(len(METHODS))
    short = ["Full", "r=4", "r=8", "r=16", "r=32"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        saved.append(out / f"{name}.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    specs = [
        ("Test accuracy (%)", lambda r: 100 * r.accuracy),
        ("Training time (min)", lambda r: r.train_seconds / 60),
        ("Peak GPU memory (GB)", lambda r: r.peak_memory_mb / 1024),
    ]
    for ax, (title, value) in zip(axes, specs, strict=True):
        for i, m in enumerate(METHODS):
            mean, half = mean_ci([value(r) for r in study.runs(m)])
            ax.errorbar(i, mean, yerr=half, fmt="o", color=COLORS[m], capsize=4)
        ax.set_xticks(x, short)
        ax.set_title(title)
    axes[1].set_ylim(0)
    axes[2].set_ylim(0)
    save(fig, "tradeoff")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, scaled in zip(axes, (False, True), strict=True):
        ax.plot([0.5, 1], [0.5, 1], "--", color="grey", linewidth=1)
        for m in ("full_ft", "lora_r32"):
            probs, labels = [], []
            for r in study.runs(m):
                t = 1.0
                if scaled:
                    t = fit_temperature(
                        study.pred(m, r.seed, "val_logits"), study.pred(m, r.seed, "val_labels")
                    )
                probs.append(softmax(study.pred(m, r.seed), t))
                labels.append(study.labels)
            bins = [
                b
                for b in reliability_bins(np.concatenate(probs), np.concatenate(labels), 10)
                if b.count >= 30
            ]
            ax.plot(
                [b.confidence for b in bins],
                [b.accuracy for b in bins],
                "o-",
                color=COLORS[m],
                label=NAMES[m],
            )
        ax.set_title("After temperature scaling" if scaled else "Raw probabilities")
        ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy (bins with ≥30 predictions, seeds pooled)")
    axes[0].legend(frameon=False)
    save(fig, "reliability")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, m in enumerate(METHODS):
        stats = [mean_ci(study.drops(m, v)) for v in PERTURBED]
        ax.bar(
            np.arange(4) + (i - 2) * 0.16,
            [-s[0] for s in stats],
            0.16,
            yerr=[s[1] for s in stats],
            color=COLORS[m],
            label=NAMES[m],
            capsize=2,
        )
    ax.set_xticks(np.arange(4), ["Typos", "Word drop", "First half only", "Back-translation"])
    ax.set_ylabel("Accuracy lost (points)")
    ax.set_ylim(0)
    ax.legend(frameon=False, ncol=5, fontsize=8)
    save(fig, "robustness")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m in METHODS:
        by_layer = defaultdict(list)
        for row in study.cka:
            if row["experiment"] == m:
                by_layer[int(row["layer"])].append(float(row["cka_to_pretrained"]))
        layers = sorted(by_layer)
        ax.plot(
            layers,
            [np.mean(by_layer[k]) for k in layers],
            "o-",
            color=COLORS[m],
            label=NAMES[m],
            markersize=3,
        )
    ax.set_xlabel("Layer (0 = embeddings)")
    ax.set_ylabel("Linear CKA to pretrained BERT ([CLS])")
    ax.legend(frameon=False)
    save(fig, "representation_cka")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    grid = np.linspace(0.5, 1, 101)
    for m in METHODS:
        curves = []
        for r in study.runs(m):
            logits = study.pred(m, r.seed)
            curves.append([100 * (1 - selective_accuracy(logits, study.labels, c)) for c in grid])
        ax.plot(100 * grid, np.mean(curves, axis=0), color=COLORS[m], label=NAMES[m])
    ax.set_xlabel("Coverage: most confident documents answered (%)")
    ax.set_ylabel("Error rate (%)")
    ax.legend(frameon=False)
    save(fig, "risk_coverage")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, key, title in zip(
        axes, ("train_loss", "val_loss"), ("Training loss", "Validation loss"), strict=True
    ):
        for m in METHODS:
            values = np.array([[h[key] for h in r.extra["history"]] for r in study.runs(m)])
            ax.plot(
                range(1, values.shape[1] + 1), values.mean(0), "o-", color=COLORS[m], label=NAMES[m]
            )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xticks([1, 2, 3])
    axes[0].legend(frameon=False)
    save(fig, "learning_curves")

    groups = defaultdict(list)
    for r in study.results["ablation"]:
        groups[r.experiment].append(r)
    names = sorted(groups, key=lambda n: np.mean([r.best_val_accuracy for r in groups[n]]))
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, color, offset, label in (
        ("best_val_accuracy", "#0072B2", 0.15, "validation"),
        ("accuracy", "#D55E00", -0.15, "test"),
    ):
        for i, name in enumerate(names):
            values = [100 * getattr(r, key) for r in groups[name]]
            mean, half = mean_ci(values)
            ax.errorbar(
                mean,
                i + offset,
                xerr=None if np.isnan(half) else half,
                fmt="o" if len(values) > 1 else "D",
                mfc=color if len(values) > 1 else "white",
                color=color,
                capsize=3,
                label=label if i == 0 else None,
            )
    ax.set_yticks(range(len(names)), [f"{n} (n={len(groups[n])})" for n in names])
    ax.set_xlabel("Accuracy (%)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "ablation")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for offset, batch_form, label, color in (
        (-0.2, "adapter", "as saved", "#0072B2"),
        (0.2, "merged", "LoRA merged", "#009E73"),
    ):
        values = [
            np.mean(study.timing(m, "full" if m == "full_ft" else batch_form, 1, "latency_ms"))
            for m in METHODS
        ]
        ax.bar(x + offset, values, 0.4, label=label, color=color)
    ax.set_xticks(x, short)
    ax.set_ylabel("Median latency, batch size 1 (ms, T4)")
    ax.legend(frameon=False)
    save(fig, "latency")

    classes = study.results["main"][0].class_names
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, m in zip(axes, ("full_ft", "lora_r32"), strict=True):
        cm = np.mean(
            [
                confusion_matrix(study.labels, study.pred(m, r.seed).argmax(1), 4)
                for r in study.runs(m)
            ],
            axis=0,
        )
        rates = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{rates[i, j]:.1f}",
                    ha="center",
                    va="center",
                    color="white" if rates[i, j] > 50 else "black",
                )
        ax.set_xticks(range(4), classes)
        ax.set_yticks(range(4), classes)
        ax.set_title(f"{NAMES[m]} (% of true class)")
        ax.grid(False)
    save(fig, "confusion")
    return saved


def build_report(study_dir: Path, out: Path) -> None:
    study = Study(study_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS.md").write_text(results_markdown(study), encoding="utf-8")
    make_figures(study, out / "figures")

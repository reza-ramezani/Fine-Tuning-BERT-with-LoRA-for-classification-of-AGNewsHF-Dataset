"""Two-stage ablation: screen every level once, then confirm the best on more seeds.

Levels that are identical to a main-suite run are references: they cost nothing extra and
do not take part in the ranking. Selection uses validation accuracy only, never test scores.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .config import StudyConfig
from .experiments import ablation_experiments, main_experiments
from .results import RunResult


def reference_names(cfg: StudyConfig) -> list[str]:
    """Ablation experiments that duplicate a main-suite experiment."""
    main = {e.signature() for e in main_experiments(cfg)}
    return [e.name for e in ablation_experiments(cfg) if e.signature() in main]


def select_top(cfg: StudyConfig, results: Sequence[RunResult]) -> dict:
    """Rank the screened levels by validation accuracy (ties broken by name)."""
    references = set(reference_names(cfg))
    candidates = [e.name for e in ablation_experiments(cfg) if e.name not in references]
    seed = cfg.screen_seed
    scores = {r.experiment: r.best_val_accuracy for r in results if r.seed == seed}
    missing = [name for name in candidates if name not in scores]
    if missing:
        raise ValueError(f"screening is incomplete; missing seed {seed} for {missing}")
    ranking = sorted(candidates, key=lambda name: (-scores[name], name))
    return {
        "rule": "best validation accuracy at the screening seed",
        "screen_seed": seed,
        "selected": ranking[: cfg.ablation.confirm_top_k],
        "ranking": [{"experiment": n, "val_accuracy": scores[n]} for n in ranking],
    }


def save_selection(path: Path, selection: dict) -> None:
    """Write the selection once; a different later selection is an error."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != selection:
            raise ValueError(f"{path} already holds a different selection")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection, indent=2), encoding="utf-8")


def confirm_names(cfg: StudyConfig, selection_path: Path) -> list[str]:
    """References plus selected levels: what gets all seeds."""
    if not selection_path.exists():
        raise FileNotFoundError(f"{selection_path} not found; run `lora-study select` first")
    selected = json.loads(selection_path.read_text(encoding="utf-8"))["selected"]
    return reference_names(cfg) + selected

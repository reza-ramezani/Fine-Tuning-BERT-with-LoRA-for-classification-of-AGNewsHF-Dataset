"""Experiment grids: the main comparison and the one-factor-at-a-time ablation.

Pure Python (no ML imports), so grids can be inspected and unit-tested anywhere.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from .config import TARGET_PRESETS, StudyConfig

SUITES = ("main", "ablation")


@dataclass(frozen=True)
class Experiment:
    """One training configuration; ``factor``/``level`` describe its role in the ablation."""

    name: str
    method: str  # "full" or "lora"
    learning_rate: float
    rank: int = 0
    alpha: float = 0.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ()
    factor: str = "main"
    level: str = ""

    def signature(self) -> tuple:
        """Everything that affects training (name and role excluded)."""
        return (
            self.method,
            self.learning_rate,
            self.rank,
            self.alpha,
            self.dropout,
            self.target_modules,
        )


def _lora(cfg: StudyConfig, name: str, rank: int, **overrides) -> Experiment:
    kwargs = {
        "learning_rate": cfg.lora.learning_rate,
        "alpha": cfg.lora.alpha_ratio * rank,
        "dropout": cfg.lora.dropout,
        "target_modules": tuple(TARGET_PRESETS[cfg.lora.target_preset]),
    }
    kwargs.update(overrides)
    return Experiment(name=name, method="lora", rank=rank, **kwargs)


def main_experiments(cfg: StudyConfig) -> list[Experiment]:
    """Full fine-tuning plus LoRA at each configured rank."""
    exps: list[Experiment] = []
    if cfg.full.enabled:
        exps.append(Experiment("full_ft", "full", cfg.full.learning_rate))
    exps += [_lora(cfg, f"lora_r{r}", r) for r in cfg.lora.ranks]
    return exps


def ablation_experiments(cfg: StudyConfig) -> list[Experiment]:
    """One-factor-at-a-time sweeps around a base LoRA configuration.

    The base point is run once (``base_r<rank>``, factor ``base``); every sweep omits its
    own base level, and reports re-attach the base row to each factor's table.
    """
    a = cfg.ablation
    rank = a.base_rank
    base = _lora(cfg, f"base_r{rank}", rank, factor="base", level="base")
    exps = [base]
    seen = {base.signature()}

    def add(exp: Experiment) -> None:
        if exp.signature() not in seen:
            seen.add(exp.signature())
            exps.append(exp)

    for preset in a.target_presets:
        add(
            _lora(
                cfg,
                f"abl_modules-{preset}",
                rank,
                target_modules=tuple(TARGET_PRESETS[preset]),
                factor="target_modules",
                level=preset,
            )
        )
    for ratio in a.alpha_ratios:
        add(
            _lora(
                cfg,
                f"abl_alpha-{ratio:g}",
                rank,
                alpha=ratio * rank,
                factor="alpha_ratio",
                level=f"{ratio:g}",
            )
        )
    for lr in a.learning_rates:
        add(
            _lora(
                cfg,
                f"abl_lr-{lr:g}",
                rank,
                learning_rate=lr,
                factor="learning_rate",
                level=f"{lr:g}",
            )
        )
    for p in a.dropouts:
        add(_lora(cfg, f"abl_dropout-{p:g}", rank, dropout=p, factor="dropout", level=f"{p:g}"))
    for lr in a.full_learning_rates:
        add(
            Experiment(
                f"abl_full_lr-{lr:g}", "full", lr, factor="full_learning_rate", level=f"{lr:g}"
            )
        )
    names = [e.name for e in exps]
    if len(names) != len(set(names)):
        raise ValueError("experiment names must be unique")
    return exps


def experiments_for(cfg: StudyConfig, suite: str) -> list[Experiment]:
    if suite == "main":
        return main_experiments(cfg)
    if suite == "ablation":
        return ablation_experiments(cfg)
    raise ValueError(f"unknown suite {suite!r}; choose from {SUITES}")


def fingerprint(cfg: StudyConfig, exp: Experiment, seed: int) -> str:
    """Hash of everything that affects a trained run.

    Two runs with the same fingerprint are the same training job, even if they belong to
    different suites; a changed setting gives a new fingerprint.
    """
    payload = {
        "model": cfg.model_name,
        "data": asdict(cfg.data),
        "train": asdict(cfg.train),
        "experiment": exp.signature(),
        "seed": seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

"""Strictly validated YAML configuration for the study."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# Module-name suffixes understood by PEFT for Hugging Face BERT models.
TARGET_PRESETS: dict[str, list[str]] = {
    "qv": ["query", "value"],
    "qkv": ["query", "key", "value"],
    "attention": ["query", "key", "value", "attention.output.dense"],
    "all_linear": [
        "query",
        "key",
        "value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    ],
}


class ConfigError(ValueError):
    """Raised for invalid configuration files."""


@dataclass
class DataConfig:
    dataset_name: str = "ag_news"
    val_size: int = 5000  # carved from the training set, stratified, fixed split seed
    train_size: int | None = None  # optional subsample (smoke tests, compute budgets)
    test_size: int | None = None
    max_length: int = 128
    split_seed: int = 0  # independent of the training seeds: all runs share one split


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 32
    eval_batch_size: int = 128
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    mixed_precision: str = "no"  # "no", "bf16" or "fp16"


@dataclass
class FullConfig:
    enabled: bool = True
    learning_rate: float = 2e-5


@dataclass
class LoraSettings:
    ranks: list[int] = field(default_factory=lambda: [4, 8, 16, 32])
    alpha_ratio: float = 2.0  # lora_alpha = alpha_ratio * rank
    dropout: float = 0.1
    target_preset: str = "qv"
    learning_rate: float = 3e-4


@dataclass
class AblationSettings:
    """One-factor-at-a-time sweeps around a single base LoRA configuration."""

    base_rank: int = 8
    screen_seed: int | None = None  # seed of the screening stage; default: the first seed
    confirm_top_k: int = 3  # best levels by validation accuracy get the remaining seeds
    target_presets: list[str] = field(
        default_factory=lambda: ["qv", "qkv", "attention", "all_linear"]
    )
    alpha_ratios: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0])
    learning_rates: list[float] = field(default_factory=lambda: [1e-4, 3e-4, 1e-3])
    dropouts: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.2])
    full_learning_rates: list[float] = field(default_factory=lambda: [1e-5, 2e-5, 5e-5])


@dataclass
class StudyConfig:
    model_name: str = "bert-base-uncased"
    seeds: list[int] = field(default_factory=lambda: [13, 14, 15, 16, 17])
    output_dir: str = "outputs"
    gpu_price_per_hour: float = 0.35  # USD, placeholder for cost estimates; edit it
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    full: FullConfig = field(default_factory=FullConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    ablation: AblationSettings = field(default_factory=AblationSettings)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StudyConfig:
        raw = dict(raw)
        sections = {
            "data": DataConfig,
            "train": TrainConfig,
            "full": FullConfig,
            "lora": LoraSettings,
            "ablation": AblationSettings,
        }
        built = {
            name: _construct(kind, raw.pop(name, {}) or {}, name) for name, kind in sections.items()
        }
        _reject_unknown(cls, raw, "top level")
        cfg = cls(**raw, **built)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ConfigError("seeds must be a non-empty list of distinct integers")
        if any(r <= 0 for r in self.lora.ranks) or self.ablation.base_rank <= 0:
            raise ConfigError("LoRA ranks must be positive")
        if self.train.mixed_precision not in ("no", "bf16", "fp16"):
            raise ConfigError("train.mixed_precision must be 'no', 'bf16' or 'fp16'")
        for preset in [self.lora.target_preset, *self.ablation.target_presets]:
            if preset not in TARGET_PRESETS:
                raise ConfigError(
                    f"unknown target preset {preset!r}; choose from {sorted(TARGET_PRESETS)}"
                )
        if self.screen_seed not in self.seeds or self.ablation.confirm_top_k < 1:
            raise ConfigError("ablation needs screen_seed in seeds and confirm_top_k >= 1")
        if self.data.val_size <= 0:
            raise ConfigError("data.val_size must be positive")

    @property
    def screen_seed(self) -> int:
        seed = self.ablation.screen_seed
        return self.seeds[0] if seed is None else seed

    def suite_dir(self, suite: str) -> Path:
        return Path(self.output_dir) / suite


def _reject_unknown(kind: type, raw: dict[str, Any], where: str) -> None:
    unknown = set(raw) - {f.name for f in fields(kind)}
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {sorted(unknown)}")


def _construct(kind: type, raw: dict[str, Any], where: str):
    if not isinstance(raw, dict):
        raise ConfigError(f"section {where!r} must be a mapping")
    _reject_unknown(kind, raw, where)
    return kind(**raw)


def load_config(path: str | Path) -> StudyConfig:
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return StudyConfig.from_dict(raw)

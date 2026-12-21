import pytest

from lora_study.config import ConfigError, StudyConfig, load_config
from lora_study.experiments import ablation_experiments, experiments_for, main_experiments


def test_main_grid_contains_full_and_every_rank():
    cfg = StudyConfig()
    names = [e.name for e in main_experiments(cfg)]
    assert names == ["full_ft", "lora_r4", "lora_r8", "lora_r16", "lora_r32"]
    r16 = next(e for e in main_experiments(cfg) if e.name == "lora_r16")
    assert r16.alpha == 32 and r16.target_modules == ("query", "value")


def test_full_ft_can_be_disabled():
    cfg = StudyConfig.from_dict({"full": {"enabled": False}})
    assert "full_ft" not in [e.name for e in main_experiments(cfg)]


def test_ablation_is_one_factor_at_a_time_and_deduplicated():
    exps = ablation_experiments(StudyConfig())
    base = exps[0]
    assert base.factor == "base" and base.rank == 8
    assert len({e.signature() for e in exps}) == len(exps)
    for e in exps[1:]:
        if e.method == "full":
            continue
        differing = sum(
            getattr(e, f) != getattr(base, f)
            for f in ("learning_rate", "alpha", "dropout", "target_modules")
        )
        assert differing == 1, e.name  # exactly one hyper-parameter changed vs. the base
    assert "abl_modules-qv" not in [e.name for e in exps]  # base level is not repeated


def test_unknown_suite_rejected():
    with pytest.raises(ValueError):
        experiments_for(StudyConfig(), "nope")


def test_config_validation():
    with pytest.raises(ConfigError):
        StudyConfig.from_dict({"seeds": []})
    with pytest.raises(ConfigError):
        StudyConfig.from_dict({"seeds": [1, 1]})
    with pytest.raises(ConfigError):
        StudyConfig.from_dict({"lora": {"target_preset": "nope"}})
    with pytest.raises(ConfigError):
        StudyConfig.from_dict({"lora": {"rnaks": [4]}})
    with pytest.raises(ConfigError):
        StudyConfig.from_dict({"train": {"mixed_precision": "fp16"}})


def test_shipped_configs_load():
    for name in ("main", "ablation", "smoke"):
        cfg = load_config(f"configs/{name}.yaml")
        assert main_experiments(cfg) and ablation_experiments(cfg)

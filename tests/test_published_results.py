"""Integrity of the committed study: the documentation's numbers must be backed by these files."""

from pathlib import Path

import numpy as np
import pytest

from lora_study.config import load_config
from lora_study.experiments import experiments_for, fingerprint
from lora_study.metrics import evaluate_logits
from lora_study.results import load_predictions, load_result, run_dir

STUDY = Path(__file__).resolve().parents[1] / "results" / "study_v2"
KEYS = ("val_logits", "val_labels", "test_logits", "test_labels")


@pytest.fixture(scope="module")
def runs():
    found = []
    for suite in ("main", "ablation"):
        cfg = load_config(STUDY / "configs" / f"{suite}.yaml")
        for exp in experiments_for(cfg, suite):
            for seed in cfg.seeds:
                directory = run_dir(STUDY / "results" / suite, exp.name, seed)
                if (directory / "result.json").exists():
                    found.append(
                        (cfg, exp, seed, directory, load_result(directory / "result.json"))
                    )
    return found


def test_run_counts(runs):
    reused = sum("reused_from" in r.extra for *_, r in runs)
    assert (len(runs), reused) == (49, 6)


def test_every_run_matches_its_config(runs):
    for cfg, exp, seed, directory, result in runs:
        assert result.extra["fingerprint"] == fingerprint(cfg, exp, seed), directory


def test_metrics_recompute_from_predictions(runs):
    for *_, directory, result in runs:
        p = load_predictions(directory)
        again = evaluate_logits(*(p[k] for k in KEYS), len(result.class_names))
        assert np.isclose(again.accuracy, result.accuracy), directory
        assert np.isclose(again.macro_f1, result.macro_f1), directory
        assert np.isclose(again.ece, result.ece, atol=1e-6), directory

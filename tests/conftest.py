import numpy as np
import pytest

from lora_study.experiments import Experiment
from lora_study.results import RunResult, result_from

CLASSES = ["World", "Sports", "Business", "Sci/Tech"]


def make_result(exp: Experiment, seed: int, macro_f1: float, **over) -> RunResult:
    base = dict(
        class_names=CLASSES,
        accuracy=macro_f1,
        macro_f1=macro_f1,
        per_class_f1=[macro_f1] * 4,
        ece=0.05,
        mce=0.2,
        nll=0.3,
        brier=0.2,
        temperature=1.3,
        ece_temp_scaled=0.02,
        nll_temp_scaled=0.28,
        trainable_params=300_000 if exp.method == "lora" else 110_000_000,
        total_params=110_000_000,
        train_seconds=120.0,
        peak_memory_mb=2048.0,
        best_epoch=2,
        best_val_accuracy=macro_f1,
    )
    base.update(over)
    return result_from(exp, seed, **base)


@pytest.fixture
def rng():
    return np.random.default_rng(0)

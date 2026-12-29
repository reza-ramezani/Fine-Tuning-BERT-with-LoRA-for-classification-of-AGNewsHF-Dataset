import numpy as np
import pytest

from lora_study.hub import run_path
from lora_study.posthoc import ensemble_accuracy, holm_reject, selective_accuracy, unanimous_errors


def test_ensemble_averages_probabilities():
    a = np.array([[4.0, 0.0], [0.0, 1.0]])
    b = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert ensemble_accuracy([a, b], np.array([0, 1])) == 1.0


def test_selective_accuracy():
    logits = np.array([[5.0, 0.0], [3.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
    labels = np.array([0, 0, 1, 0])
    assert selective_accuracy(logits, labels, 0.5) == 1.0
    assert selective_accuracy(logits, labels, 1.0) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        selective_accuracy(logits, labels, 0)


def test_holm_stops_at_first_failure():
    # thresholds: 0.05/4, 0.05/3, then 0.03 > 0.05/2 ends the procedure
    assert holm_reject([0.03, 0.001, 0.04, 0.015]) == [False, True, False, True]


def test_unanimous_errors():
    labels = np.array([0, 1, 1])
    assert unanimous_errors([np.array([1, 0, 1]), np.array([1, 1, 0])], labels).tolist() == [0]


def test_run_path():
    assert run_path("lora_r4", 13) == "main/lora_r4/seed_13"
    with pytest.raises(ValueError):
        run_path("lora_r4", 13, "other")

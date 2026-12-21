import math

import numpy as np
import pytest

from lora_study.metrics import (
    brier,
    confusion_matrix,
    ece,
    evaluate_logits,
    fit_temperature,
    macro_f1,
    mce,
    nll,
    per_class_f1,
    reliability_bins,
    softmax,
)
from lora_study.stats import mcnemar_exact, mean_ci, paired_difference, t_critical_95


def test_mean_ci_matches_hand_calculation():
    mean, half = mean_ci([0.90, 0.92, 0.94])
    assert mean == pytest.approx(0.92)
    # sd = 0.02, n = 3, t(df=2) = 4.303 -> 4.303 * 0.02 / sqrt(3)
    assert half == pytest.approx(4.303 * 0.02 / math.sqrt(3), rel=1e-3)


def test_mean_ci_single_value_has_no_interval():
    mean, half = mean_ci([0.5])
    assert mean == 0.5 and math.isnan(half)


def test_t_critical_tail_and_bounds():
    assert t_critical_95(4) == pytest.approx(2.776)
    assert t_critical_95(500) == pytest.approx(1.96)
    with pytest.raises(ValueError):
        t_critical_95(0)


def test_paired_difference_uses_shared_seeds_only():
    a = {1: 0.90, 2: 0.92, 3: 0.95}
    b = {1: 0.88, 2: 0.91, 9: 0.50}
    mean, _, n = paired_difference(a, b)
    assert n == 2 and mean == pytest.approx(0.015)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)  # 2 * (1/2^10)


def test_softmax_rows_sum_to_one_and_temperature_flattens():
    logits = np.array([[2.0, 0.0, -1.0]])
    assert softmax(logits).sum() == pytest.approx(1.0)
    assert softmax(logits, 5.0).max() < softmax(logits, 1.0).max()


def test_confusion_and_f1():
    labels = np.array([0, 0, 1, 1, 2])
    preds = np.array([0, 1, 1, 1, 2])
    cm = confusion_matrix(labels, preds, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    f1 = per_class_f1(cm)
    assert f1[0] == pytest.approx(2 / 3) and f1[2] == 1.0
    assert macro_f1(cm) == pytest.approx(f1.mean())


def test_f1_zero_for_absent_class():
    cm = np.array([[0, 0], [0, 3]])
    assert per_class_f1(cm)[0] == 0.0


def test_perfect_confident_model_has_zero_ece_and_brier():
    labels = np.array([0, 1, 2])
    probs = np.eye(3)
    assert ece(probs, labels) == 0.0 and mce(probs, labels) == 0.0
    assert brier(probs, labels) == 0.0 and nll(probs, labels) == pytest.approx(0.0, abs=1e-9)


def test_overconfident_wrong_model_has_large_ece():
    labels = np.array([0, 0, 0, 0])
    probs = np.tile([0.0, 1.0], (4, 1))  # confident and always wrong
    assert ece(probs, labels) == pytest.approx(1.0)


def test_ece_known_two_bin_example():
    labels = np.array([0, 0, 0, 0])
    # two predictions at confidence 0.9 (both right), two at 0.6 (one right, one wrong)
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.4, 0.6]])
    assert sum(b.count for b in reliability_bins(probs, labels, n_bins=10)) == 4
    # bin(0.9): gap |1.0 - 0.9| = 0.1; bin(0.6): gap |0.5 - 0.6| = 0.1; each holds half the mass
    assert ece(probs, labels, n_bins=10) == pytest.approx(0.1)
    assert mce(probs, labels, n_bins=10) == pytest.approx(0.1)


def test_temperature_scaling_fixes_overconfidence(rng):
    n, k = 4000, 4
    labels = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k))
    logits[np.arange(n), labels] += 1.0  # informative but noisy
    overconfident = logits * 4.0
    t = fit_temperature(overconfident, labels)
    assert t > 2.0
    before = ece(softmax(overconfident), labels)
    after = ece(softmax(overconfident, t), labels)
    assert after < before


def test_temperature_is_one_for_calibrated_data(rng):
    n = 6000
    logits = rng.normal(size=(n, 3)) * 1.5
    probs = softmax(logits)
    labels = np.array([rng.choice(3, p=p) for p in probs])  # labels drawn from the model itself
    assert fit_temperature(logits, labels) == pytest.approx(1.0, abs=0.1)


def test_evaluate_logits_end_to_end(rng):
    n, k = 500, 4
    labels = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k))
    logits[np.arange(n), labels] += 2.0
    m = evaluate_logits(logits, labels, logits, labels, k)
    assert 0.0 < m.accuracy <= 1.0 and len(m.per_class_f1) == k
    assert m.ece_temp_scaled <= m.ece + 1e-9

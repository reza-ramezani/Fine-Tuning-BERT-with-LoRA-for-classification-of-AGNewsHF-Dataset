import random

import numpy as np
import pytest

from lora_study.diagnostics import aurc, linear_cka, perturb, risk_coverage, seed_churn, typos


def test_risk_coverage_hand_computed():
    logits = np.array([[5.0, 0.0], [3.0, 0.0], [1.0, 0.0]])
    labels = np.array([0, 1, 0])
    coverage, risk = risk_coverage(logits, labels)
    assert coverage == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert risk == pytest.approx([0.0, 0.5, 1 / 3])
    assert aurc(logits, labels) == pytest.approx((0.0 + 0.5 + 1 / 3) / 3)


def test_seed_churn():
    a, b = np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0])
    assert seed_churn([a, b]) == pytest.approx(0.25)
    assert np.isnan(seed_churn([a]))


def test_cka_is_one_for_rotated_copy():
    x = np.random.default_rng(0).normal(size=(50, 4))
    rotation, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(4, 4)))
    assert linear_cka(x, 3 * x @ rotation) == pytest.approx(1.0)


def test_perturbations_are_reproducible_and_non_empty():
    texts = ["Stocks rallied strongly after the announcement", "Go"]
    for name in ("typos", "word_drop", "first_half"):
        assert perturb(texts, name) == perturb(texts, name)
        assert all(perturb(texts, name))


def test_typos_keep_word_ends_and_letters():
    word = "announcement"
    out = typos(word, random.Random(0), rate=1.0)
    assert out[0] == word[0] and out[-1] == word[-1]
    assert sorted(out) == sorted(word)

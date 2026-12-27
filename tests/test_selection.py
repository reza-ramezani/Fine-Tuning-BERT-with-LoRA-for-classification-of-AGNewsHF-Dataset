from types import SimpleNamespace

import pytest

from lora_study.config import StudyConfig
from lora_study.experiments import ablation_experiments
from lora_study.selection import reference_names, save_selection, select_top


def _results(cfg):
    return [
        SimpleNamespace(experiment=e.name, seed=13, best_val_accuracy=i / 100)
        for i, e in enumerate(ablation_experiments(cfg))
    ]


def test_selects_best_non_reference_levels():
    cfg = StudyConfig()
    selection = select_top(cfg, _results(cfg))
    assert len(selection["ranking"]) == 12
    assert len(selection["selected"]) == 3
    assert not set(selection["selected"]) & set(reference_names(cfg))
    scores = [row["val_accuracy"] for row in selection["ranking"]]
    assert scores == sorted(scores, reverse=True)


def test_incomplete_screening_is_an_error():
    cfg = StudyConfig()
    with pytest.raises(ValueError, match="incomplete"):
        select_top(cfg, _results(cfg)[:5])


def test_selection_cannot_be_silently_changed(tmp_path):
    path = tmp_path / "selection.json"
    save_selection(path, {"selected": ["a"]})
    save_selection(path, {"selected": ["a"]})
    with pytest.raises(ValueError, match="different"):
        save_selection(path, {"selected": ["b"]})

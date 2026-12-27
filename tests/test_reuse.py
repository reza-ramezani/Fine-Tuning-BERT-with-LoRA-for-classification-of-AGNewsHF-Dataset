from dataclasses import replace

import numpy as np

from lora_study.config import StudyConfig
from lora_study.experiments import ablation_experiments, fingerprint, main_experiments
from lora_study.results import (
    find_reusable,
    load_result,
    result_from,
    reuse_run,
    run_dir,
    save_predictions,
    save_result,
)


def test_ablation_shares_exactly_two_runs_with_main():
    cfg = StudyConfig()
    main = {fingerprint(cfg, e, 13) for e in main_experiments(cfg)}
    shared = [e.name for e in ablation_experiments(cfg) if fingerprint(cfg, e, 13) in main]
    assert shared == ["base_r8", "abl_full_lr-2e-05"]


def test_fingerprint_changes_with_settings_and_seed():
    cfg = StudyConfig()
    exp = main_experiments(cfg)[0]
    changed = replace(cfg, train=replace(cfg.train, epochs=4))
    assert fingerprint(cfg, exp, 13) != fingerprint(changed, exp, 13)
    assert fingerprint(cfg, exp, 13) != fingerprint(cfg, exp, 14)


def test_reuse_copies_run_under_new_name(tmp_path):
    cfg = StudyConfig()
    full = main_experiments(cfg)[0]
    twin = next(e for e in ablation_experiments(cfg) if e.name == "abl_full_lr-2e-05")
    fp = fingerprint(cfg, full, 13)
    source = run_dir(tmp_path / "main", full.name, 13)
    result = result_from(
        full,
        13,
        class_names=["a", "b"],
        accuracy=0.9,
        macro_f1=0.9,
        per_class_f1=[0.9, 0.9],
        ece=0.1,
        mce=0.2,
        nll=0.3,
        brier=0.1,
        temperature=1.0,
        ece_temp_scaled=0.1,
        nll_temp_scaled=0.3,
        trainable_params=1,
        total_params=2,
        train_seconds=1.0,
        peak_memory_mb=None,
        best_epoch=1,
        best_val_accuracy=0.9,
        extra={"fingerprint": fp},
    )
    save_result(source, result)
    z = np.zeros((2, 2))
    save_predictions(source, z, np.zeros(2), z, np.zeros(2))

    found = find_reusable(tmp_path, fp, 13)
    assert found == source
    target = run_dir(tmp_path / "ablation", twin.name, 13)
    reuse_run(found, target, twin)
    copied = load_result(target / "result.json")
    assert (copied.experiment, copied.factor) == (twin.name, "full_learning_rate")
    assert copied.extra["reused_from"] == "main/full_ft"
    assert find_reusable(tmp_path, "nothing", 13) is None

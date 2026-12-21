import json
import math

import numpy as np
import pytest
from conftest import make_result

from lora_study.analysis import confident_errors, disagreement, render_report, top_confusions
from lora_study.cli import main
from lora_study.config import StudyConfig
from lora_study.experiments import main_experiments
from lora_study.metrics import confusion_matrix
from lora_study.results import (
    load_suite_results,
    paired_vs_reference,
    run_dir,
    save_predictions,
    save_result,
    summarize,
)


@pytest.fixture
def study(tmp_path):
    cfg = StudyConfig.from_dict({"output_dir": str(tmp_path), "seeds": [1, 2, 3]})
    suite_dir = cfg.suite_dir("main")
    scores = {
        "full_ft": 0.940,
        "lora_r4": 0.925,
        "lora_r8": 0.930,
        "lora_r16": 0.935,
        "lora_r32": 0.936,
    }
    for exp in main_experiments(cfg):
        for i, seed in enumerate(cfg.seeds):
            save_result(
                run_dir(suite_dir, exp.name, seed),
                make_result(exp, seed, scores[exp.name] + 0.001 * i),
            )
    return cfg, tmp_path


def test_results_roundtrip_and_summary(study):
    cfg, tmp = study
    results = load_suite_results(cfg.suite_dir("main"))
    assert len(results) == 15
    summaries = summarize(results, [e.name for e in main_experiments(cfg)])
    assert [s.experiment for s in summaries][0] == "full_ft"
    full = summaries[0]
    assert full.n_seeds == 3 and full.metrics["macro_f1"][0] == pytest.approx(0.941)
    assert not math.isnan(full.metrics["macro_f1"][1])
    lora = summaries[1]
    assert lora.trainable_pct == pytest.approx(100 * 300_000 / 110_000_000)


def test_paired_difference_against_full_ft(study):
    cfg, _ = study
    diffs = paired_vs_reference(load_suite_results(cfg.suite_dir("main")), "full_ft")
    mean, half, n = diffs["lora_r4"]
    assert n == 3 and mean == pytest.approx(-0.015)
    assert half == pytest.approx(0.0, abs=1e-9)  # constant offset -> zero-width interval


def test_cli_plan_and_aggregate(study, tmp_path, capsys):
    cfg, out = study
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(f"output_dir: {out}\nseeds: [1, 2, 3]\n", encoding="utf-8")
    assert main(["plan", "--config", str(config_file)]) == 0
    assert "5 experiments x 3 seeds = 15" in capsys.readouterr().out
    assert main(["aggregate", "--config", str(config_file)]) == 0
    report = (out / "main" / "report.md").read_text()
    assert "full_ft" in report and "Paired difference in macro_f1" in report
    assert (out / "main" / "summary.csv").exists()
    assert json.loads((out / "main" / "summary.json").read_text())[0]["experiment"] == "full_ft"


def test_cli_aggregate_without_results_is_a_clean_error(tmp_path, capsys):
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(f"output_dir: {tmp_path / 'empty'}\n", encoding="utf-8")
    assert main(["aggregate", "--config", str(config_file)]) == 2
    assert "no results" in capsys.readouterr().err


def test_analysis_helpers(rng):
    names = ["World", "Sports", "Business", "Sci/Tech"]
    labels = np.array([0, 0, 1, 2, 3, 3])
    logits_a = np.eye(4)[[0, 0, 1, 2, 3, 3]] * 5.0  # perfect
    logits_b = np.eye(4)[[0, 2, 1, 2, 2, 3]] * 5.0  # two errors
    d = disagreement(logits_a, logits_b, labels)
    assert (d.both_correct, d.a_only, d.b_only, d.both_wrong) == (4, 2, 0, 0)
    assert d.p_value == pytest.approx(0.5)

    cm = confusion_matrix(labels, logits_b.argmax(1), 4)
    assert top_confusions(cm, names, k=2) == [("World", "Business", 1), ("Sci/Tech", "Business", 1)]

    texts = [f"doc {i}" for i in range(6)]
    errs = confident_errors(logits_b, labels, texts, names, k=5)
    assert {e.index for e in errs} == {1, 4}

    preds = lambda lg: {"test_logits": lg, "test_labels": labels}  # noqa: E731
    report = render_report("a", "b", 13, names, preds(logits_a), preds(logits_b), texts)
    assert "McNemar" in report and "doc 1" in report


def test_predictions_roundtrip(tmp_path, rng):
    from lora_study.results import load_predictions

    v, y = rng.normal(size=(5, 4)), rng.integers(0, 4, 5)
    save_predictions(tmp_path, v, y, v, y)
    loaded = load_predictions(tmp_path)
    assert loaded["test_logits"].shape == (5, 4) and loaded["val_labels"].dtype == np.int64


def test_plots_render(study, tmp_path, rng):
    pytest.importorskip("matplotlib")
    from lora_study.plots import plot_params_vs_f1, plot_reliability

    cfg, _ = study
    summaries = summarize(load_suite_results(cfg.suite_dir("main")))
    plot_params_vs_f1(summaries, tmp_path / "a.png")
    logits = rng.normal(size=(200, 4))
    labels = rng.integers(0, 4, 200)
    plot_reliability(logits, logits, labels, 1.4, "demo", tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 0 and (tmp_path / "b.png").stat().st_size > 0

"""Command-line interface: ``lora-study <command>``.

plan       list the experiments of a suite and the number of training runs
run        train every (experiment, seed) pair that has no result yet
select     pick the ablation levels to confirm, from the screening runs
aggregate  mean ± 95% CI tables across seeds, paired differences, CSV/JSON
plot       parameter-efficiency and reliability figures
analyze    error analysis and head-to-head comparison of two experiments
report     rebuild published tables and figures from committed results
predict    classify text with a published run
diagnose   latency, cost, robustness, stability and representation analyses
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .config import ConfigError, StudyConfig, load_config
from .experiments import SUITES, experiments_for
from .reporting import main_table, paired_table, per_class_table, summaries_csv
from .results import (
    load_predictions,
    load_suite_results,
    paired_vs_reference,
    run_dir,
    summarize,
)
from .selection import confirm_names, save_selection, select_top
from .utils import get_logger

log = get_logger("lora_study.cli")


def _select(cfg: StudyConfig, suite: str, only: list[str] | None):
    exps = experiments_for(cfg, suite)
    if only:
        unknown = set(only) - {e.name for e in exps}
        if unknown:
            raise ConfigError(f"unknown experiment(s) {sorted(unknown)}; see `lora-study plan`")
        exps = [e for e in exps if e.name in only]
    return exps


def _cmd_plan(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    exps = experiments_for(cfg, args.suite)
    print(
        f"suite '{args.suite}': {len(exps)} experiments x {len(cfg.seeds)} seeds "
        f"= {len(exps) * len(cfg.seeds)} training runs ({cfg.train.epochs} epochs each)\n"
    )
    print(
        f"{'name':28s}{'method':8s}{'lr':>9s}{'rank':>6s}{'alpha':>7s}{'drop':>6s}  target modules"
    )
    for e in exps:
        print(
            f"{e.name:28s}{e.method:8s}{e.learning_rate:9.1e}{e.rank or '-':>6}"
            f"{e.alpha or '-':>7}{e.dropout if e.method == 'lora' else '-':>6}  "
            f"{','.join(e.target_modules) or '-'}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seeds = args.seeds or cfg.seeds
    exps = _select(cfg, args.suite, args.only)
    if args.stage:
        if args.suite != "ablation" or args.only or args.seeds:
            raise ConfigError("--stage works with --suite ablation and without --only/--seeds")
        if args.stage == "screen":
            seeds = [cfg.screen_seed]
        else:
            path = cfg.suite_dir(args.suite) / "selection.json"
            exps = _select(cfg, args.suite, confirm_names(cfg, path))
    try:
        from .data import prepare_data
        from .training import run_experiment
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise SystemExit(
            f"Training needs the ML extras ({exc}). Install with: pip install -e '.[train]'"
        ) from exc
    data = prepare_data(cfg)
    suite_dir = cfg.suite_dir(args.suite)
    for exp in exps:
        for seed in seeds:
            model_dir = None
            if args.models_dir:
                model_dir = Path(args.models_dir) / args.suite / exp.name / f"seed_{seed}"
            result = run_experiment(
                cfg, exp, seed, suite_dir, data, force=args.force, model_dir=model_dir
            )
            log.info(
                "%s seed %d: acc %.4f macro-F1 %.4f ECE %.4f (%.0fs)",
                exp.name,
                seed,
                result.accuracy,
                result.macro_f1,
                result.ece,
                result.train_seconds,
            )
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    suite_dir = cfg.suite_dir("ablation")
    selection = select_top(cfg, load_suite_results(suite_dir))
    save_selection(suite_dir / "selection.json", selection)
    print("\n".join(selection["selected"]))
    return 0


def _ordered_names(cfg: StudyConfig, suite: str) -> list[str]:
    return [e.name for e in experiments_for(cfg, suite)]


def _nan_to_none(value):
    """NaN is not valid JSON (single-seed intervals, memory on CPU)."""
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_nan_to_none(v) for v in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def _cmd_aggregate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    suite_dir = cfg.suite_dir(args.suite)
    results = load_suite_results(suite_dir)
    if not results:
        raise FileNotFoundError(f"no results under {suite_dir}; run `lora-study run` first")
    summaries = summarize(results, _ordered_names(cfg, args.suite))
    sections = [
        f"# Results: {args.suite}\n",
        main_table(summaries),
        "## Per-class F1\n",
        per_class_table(summaries),
    ]

    if args.suite == "main":
        reference = args.reference or "full_ft"
    else:
        reference = args.reference or next(
            (s.experiment for s in summaries if s.factor == "base"), None
        )
    if reference and any(s.experiment == reference for s in summaries):
        for metric in ("macro_f1", "ece"):
            diffs = paired_vs_reference(results, reference, metric)
            sections += [
                f"## Paired difference in {metric}\n",
                paired_table(diffs, reference, metric),
            ]

    if args.suite == "ablation":
        base = [s for s in summaries if s.factor == "base"]
        for factor in dict.fromkeys(s.factor for s in summaries if s.factor != "base"):
            rows = base + [s for s in summaries if s.factor == factor]
            sections += [f"## Ablation: {factor}\n", main_table(rows)]

    out = suite_dir / "report.md"
    out.write_text("\n".join(sections), encoding="utf-8")
    (suite_dir / "summary.csv").write_text(summaries_csv(summaries), encoding="utf-8")
    (suite_dir / "summary.json").write_text(
        json.dumps(_nan_to_none([asdict(s) for s in summaries]), indent=2), encoding="utf-8"
    )
    print("\n".join(sections))
    print(f"written: {out}, summary.csv, summary.json")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from .plots import plot_params_vs_f1, plot_reliability

    cfg = load_config(args.config)
    suite_dir = cfg.suite_dir(args.suite)
    results = load_suite_results(suite_dir)
    summaries = summarize(results, _ordered_names(cfg, args.suite))
    plot_params_vs_f1(summaries, suite_dir / "params_vs_macro_f1.png")
    print(f"wrote {suite_dir / 'params_vs_macro_f1.png'}")
    for name in args.reliability or []:
        run = next((r for r in results if r.experiment == name and r.seed == args.seed), None)
        if run is None:
            raise FileNotFoundError(f"no result for {name} seed {args.seed}")
        preds = load_predictions(run_dir(suite_dir, name, args.seed))
        path = suite_dir / f"reliability_{name}_seed{args.seed}.png"
        plot_reliability(
            preds["val_logits"],
            preds["test_logits"],
            preds["test_labels"],
            run.temperature,
            name,
            path,
        )
        print(f"wrote {path}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from .analysis import render_report
    from .data import load_splits

    cfg = load_config(args.config)
    suite_dir = cfg.suite_dir(args.suite)
    splits = load_splits(cfg)
    preds = {}
    for name in (args.a, args.b):
        directory = run_dir(suite_dir, name, args.seed)
        if not (directory / "predictions.npz").exists():
            raise FileNotFoundError(f"no predictions for {name} seed {args.seed} in {directory}")
        preds[name] = load_predictions(directory)
    report = render_report(
        args.a,
        args.b,
        args.seed,
        splits.class_names,
        preds[args.a],
        preds[args.b],
        list(splits.test["text"]),
        k=args.examples,
    )
    out = suite_dir / f"error_analysis_{args.a}_vs_{args.b}_seed{args.seed}.md"
    out.write_text(report, encoding="utf-8")
    print(f"wrote {out}")
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    from .evaluate import model_diagnostics

    cfg = load_config(args.config)
    out = model_diagnostics(
        cfg,
        args.suite,
        Path(args.models_dir),
        n_docs=args.docs,
        backtranslation=args.back_translation,
        paraphrases=Path(args.paraphrases) if args.paraphrases else None,
    )
    print(f"wrote {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from .study_report import build_report

    build_report(Path(args.results), Path(args.out))
    print(f"wrote {args.out}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from .hub import classify, fetch_run

    model_dir = (
        Path(args.model_dir)
        if args.model_dir
        else fetch_run(args.experiment, args.seed, args.suite)
    )
    for text, out in zip(args.text, classify(model_dir, args.text), strict=True):
        scores = ", ".join(f"{k}={v:.3f}" for k, v in out["probabilities"].items())
        print(f"{out['label']}\t{text}\n\t{scores}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lora-study", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", required=True)
        p.add_argument("--suite", choices=SUITES, default="main")

    p = sub.add_parser("plan", help="list experiments and run counts")
    common(p)
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser("run", help="train experiments")
    common(p)
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="override config seeds")
    p.add_argument("--only", nargs="*", default=None, help="restrict to these experiment names")
    p.add_argument("--force", action="store_true", help="retrain even if a result exists")
    p.add_argument("--stage", choices=("screen", "confirm"), help="two-stage ablation")
    p.add_argument("--models-dir", default=None, help="save each trained model here")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("select", help="choose ablation levels to confirm")
    p.add_argument("--config", required=True)
    p.set_defaults(func=_cmd_select)

    p = sub.add_parser("aggregate", help="tables across seeds")
    common(p)
    p.add_argument("--reference", default=None, help="experiment for paired differences")
    p.set_defaults(func=_cmd_aggregate)

    p = sub.add_parser("plot", help="figures")
    common(p)
    p.add_argument("--reliability", nargs="*", default=None, help="experiments to plot")
    p.add_argument("--seed", type=int, default=15)
    p.set_defaults(func=_cmd_plot)

    p = sub.add_parser("analyze", help="error analysis of two experiments")
    common(p)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--seed", type=int, default=15)
    p.add_argument("--examples", type=int, default=8)
    p.set_defaults(func=_cmd_analyze)
    p = sub.add_parser("report", help="rebuild tables and figures from committed results")
    p.add_argument("--results", default="results/study_v2")
    p.add_argument("--out", default="docs")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("predict", help="classify text with a published run")
    p.add_argument("text", nargs="+")
    p.add_argument("--experiment", default="lora_r32")
    p.add_argument("--seed", type=int, default=15)
    p.add_argument("--suite", choices=("main", "ablation"), default="main")
    p.add_argument("--model-dir", default=None, help="use a local run folder instead of the Hub")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("diagnose", help="inference-only analyses of saved models")
    common(p)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--docs", type=int, default=1000, help="test documents for robustness")
    p.add_argument("--back-translation", action="store_true")
    p.add_argument("--paraphrases", default=None, help="CSV with columns index,text")
    p.set_defaults(func=_cmd_diagnose)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

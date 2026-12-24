# lora-study: full fine-tuning vs. LoRA on AG News

[![CI](https://github.com/reza-ramezani/Fine-Tuning-BERT-with-LoRA-for-classification-of-AGNewsHF-Dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/reza-ramezani/Fine-Tuning-BERT-with-LoRA-for-classification-of-AGNewsHF-Dataset/actions)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A controlled, reproducible comparison of **full fine-tuning** and **LoRA** (Hu et al., 2022) for
BERT-base text classification, going beyond accuracy: parameter efficiency, training time, peak
GPU memory, per-class F1, **calibration** (ECE, Brier, NLL, temperature scaling), **error
analysis**, and a **one-factor-at-a-time ablation** of the LoRA hyper-parameters. Every number
is reported as mean ± 95% confidence interval over seeds.

## Questions

1. How much accuracy and macro-F1, if any, does LoRA give up relative to full fine-tuning, and
   does the gap depend on the rank (4, 8, 16, 32)? Is the gap larger than seed-to-seed noise?
2. What does it save: trainable parameters, peak GPU memory, wall-clock time?
3. Does parameter-efficient adaptation change **calibration**, and does post-hoc temperature
   scaling close any gap?
4. Do the two methods make different mistakes (head-to-head disagreement, confident errors)?
5. Which LoRA design choices matter: target modules, `alpha/r` scaling, learning rate, dropout?

## Experimental protocol

| Aspect | Design |
|---|---|
| Data | AG News (4 classes). A stratified validation set is carved from the training set once (`data.split_seed`) and shared by **all** runs; the official test set is used only for final scoring. |
| Model | `bert-base-uncased` + linear classification head (configurable). |
| Seeds | Seeds control head/adapter initialisation, dropout and data order. Equal seeds share data order and head initialisation across methods, enabling **paired** comparisons. |
| Selection | The checkpoint with the best **validation** accuracy is restored; the test set is scored once. Temperature is fitted on validation logits only. |
| Fairness | Each method has its own learning rate (LoRA typically needs a larger one). The ablation sweeps learning rate for both methods on the same validation split so neither is under-tuned by default. |
| Statistics | 95% Student-t intervals over seeds; paired differences by seed; exact McNemar test for two models on the same test documents. |
| Cost | Training time is measured around optimisation steps only (CUDA-synchronised); peak memory is `torch.cuda.max_memory_allocated` over the whole run. Both are only comparable within one machine and one precision setting. |

Trainable-parameter percentages are `trainable / total`, where PEFT's total includes the
adapters and the (trainable) classification head.

## Installation

```bash
git clone https://github.com/reza-ramezani/Fine-Tuning-BERT-with-LoRA-for-classification-of-AGNewsHF-Dataset && cd lora-vs-full-finetuning
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,report,dev]"       # reporting/tests only: pip install -e ".[report,dev]"
```

## Usage

```bash
lora-study plan      --config configs/main.yaml --suite main       # experiments x seeds = runs
lora-study run       --config configs/main.yaml --suite main       # resumable; skips finished runs
lora-study aggregate --config configs/main.yaml --suite main       # tables, CSV, JSON
lora-study plot      --config configs/main.yaml --suite main --reliability full_ft lora_r8
lora-study analyze   --config configs/main.yaml --suite main --a full_ft --b lora_r8 --seed 13

lora-study run       --config configs/ablation.yaml --suite ablation
lora-study aggregate --config configs/ablation.yaml --suite ablation
```

`configs/smoke.yaml` is a minutes-long end-to-end check with a toy BERT; its numbers are
meaningless. Run `make smoke` to verify your environment before a real run.

The number of training runs is `experiments x seeds` (`lora-study plan` prints it). Run a
subset with `--only` and `--seeds`; results are stored per `(experiment, seed)` so interrupted
jobs resume where they stopped.

## Ablation design

One factor varies at a time around a rank-8 LoRA base (`query`+`value`, `alpha = 2r`,
dropout 0.1, lr 3e-4); the base point is trained once and re-attached to every factor table.

| Factor | Levels |
|---|---|
| Target modules | `qv`, `qkv`, `attention` (+ output projection), `all_linear` (+ FFN) |
| `alpha / r` | 0.5, 1, 2, 4 |
| Learning rate (LoRA) | 1e-4, 3e-4, 1e-3 |
| Dropout | 0.0, 0.1, 0.2 |
| Learning rate (full FT) | 1e-5, 2e-5, 5e-5 |

One-factor-at-a-time sweeps are cheap and interpretable but cannot reveal interactions
(e.g. the best learning rate may depend on the target modules).

## Results

> Fill in from your own runs: copy the tables from `outputs/main/report.md` and
> `outputs/ablation/report.md`. Do not report numbers the tool did not produce.

| Experiment | Trainable params | Accuracy | Macro-F1 | ECE | ECE (T-scaled) | Train time (min) | Peak GPU mem (GB) |
|---|---|---|---|---|---|---|---|
| full_ft | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| lora_r4 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| lora_r8 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| lora_r16 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| lora_r32 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Record the GPU model, precision (`mixed_precision`), library versions
(`pip freeze > outputs/requirements.lock`) and the seeds beside the table.

## Repository layout

```
src/lora_study/
  config.py       strict YAML configuration + target-module presets
  experiments.py  main grid and one-factor-at-a-time ablation grid
  data.py         AG News splits and tokenisation
  modeling.py     full / LoRA model construction (PEFT), parameter counting
  training.py     training loop with timing, memory and best-checkpoint selection
  metrics.py      accuracy, F1, ECE/MCE, Brier, NLL, temperature scaling
  stats.py        t-intervals, paired differences, exact McNemar test
  results.py      run records, aggregation across seeds, paired comparisons
  analysis.py     confusions, confident errors, head-to-head disagreement
  reporting.py / plots.py / cli.py
configs/          main, ablation, smoke
tests/            unit tests for everything except the GPU training loop
```

## Testing

`pytest` covers the metrics (including hand-computed ECE and temperature-scaling checks), the
statistics, the experiment grids (e.g. that each ablation run differs from the base in exactly
one hyper-parameter), aggregation, reporting, plotting and the CLI, without any GPU or model
download. The training loop itself is exercised by `make smoke`.

## Limitations

- One dataset, one encoder, three epochs: conclusions may not transfer to harder tasks, larger
  models or decoder-only LLMs.
- AG News is close to saturated, so differences between methods may be small relative to noise;
  intervals with few seeds are wide.
- Time and memory depend on hardware, precision, sequence length and batch size.
- One-factor-at-a-time ablations miss interactions between hyper-parameters.

## References

Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
Guo, C., et al. (2017). On Calibration of Modern Neural Networks. *ICML*.
Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level Convolutional Networks for Text
Classification. *NeurIPS*. (AG News)

Released under the MIT licence; see `CITATION.cff`.

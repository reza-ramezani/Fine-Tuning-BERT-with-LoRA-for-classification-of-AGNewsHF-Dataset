# lora-study: what does LoRA really trade away?

[![CI](https://github.com/reza-ramezani/Fine-Tuning-BERT-with-LoRA-for-classification-of-AGNewsHF-Dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/reza-ramezani/Fine-Tuning-BERT-with-LoRA-for-classification-of-AGNewsHF-Dataset/actions)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-43%20trained%20runs-yellow)](https://huggingface.co/reza-ramezani/bert-agnews-full-vs-lora)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A controlled comparison of **full fine-tuning** and **LoRA** (Hu et al., 2022) for BERT-base on
AG News, measured beyond accuracy: calibration, statistical significance, cost, latency,
robustness, selective prediction, seed stability and representation drift. Every published
number can be regenerated from files in this repository, without a GPU.

## Results at a glance

| Method (5 seeds) | Trainable params | Accuracy % | ECE % | Train min | Peak GPU GB | Saved size |
|---|---|---|---|---|---|---|
| Full fine-tuning | 109.5M (100%) | 94.75 ± 0.13 | 2.53 ± 0.82 | 34.1 | 3.01 | 418 MB |
| LoRA r=4 | 0.15M (0.14%) | 93.73 ± 0.16 | 1.38 ± 0.22 | 23.1 | 1.84 | 0.6 MB |
| LoRA r=8 | 0.30M (0.27%) | 94.12 ± 0.13 | 1.46 ± 0.12 | 23.0 | 1.84 | 1.1 MB |
| LoRA r=16 | 0.59M (0.54%) | 94.18 ± 0.34 | 1.61 ± 0.38 | 23.0 | 1.84 | 2.3 MB |
| LoRA r=32 | 1.18M (1.07%) | 94.59 ± 0.14 | 1.51 ± 0.17 | 22.7 | 1.86 | 4.5 MB |

Tesla T4, fp16, mean ± 95% CI. Full tables: [docs/RESULTS.md](docs/RESULTS.md).

![Accuracy, training time and memory](docs/figures/tradeoff.png)

## Findings

**1. The accuracy gap is small and shrinks with rank.** LoRA trails full fine-tuning by 1.02
points at r=4 and 0.16 points at r=32 (paired by seed). The r=32 gap is consistent across
seeds (± 0.05), yet McNemar's test cannot detect it on 7,600 documents for any single seed. At
r=4, all five seeds remain significant after Holm correction over 20 tests.

**2. LoRA saves a third of the training time, not 99%.** Training 0.1–1% of the parameters cuts
time by about one third and peak memory by about 39%, because the whole encoder still runs
forward and most of the backward pass. The large saving is storage: adapters are 90–720 times
smaller than the full model.

**3. Merge adapters before serving.** At batch size 1, an unmerged adapter takes about 12 ms
against 8 ms for full fine-tuning. After `merge_and_unload()` the difference disappears.

**4. LoRA is better calibrated out of the box; temperature scaling narrows the gap.** Raw ECE is
1.4–1.6% for LoRA and 2.5% for full fine-tuning. After fitting one temperature on validation
data, all methods are below 1%, and full fine-tuning then has the lower NLL than r=4, 8 and 16.

![Reliability before and after temperature scaling](docs/figures/reliability.png)

**5. The preset LoRA learning rate was probably too low.** For r=8, raising it from 3e-4 to
1e-3 improved validation accuracy by 0.55 points (3 seeds); the test gain, 0.32 points, has an
interval that includes zero. 1e-3 was the largest value tried, and LoRA's validation loss was
still falling at epoch 3 while full fine-tuning's had started to rise. **The gaps above are
therefore specific to this schedule and may overstate what a tuned LoRA would give up.**

![Ablation](docs/figures/ablation.png)

**6. Truncation hurts far more than noise.** Keeping only the first half of each document costs
3–4 points, against about 1 point for dropped words and about 0.5 for typos or
English→German→English back-translation. Full fine-tuning loses least under truncation and word
drop on average, but the intervals overlap.

![Robustness](docs/figures/robustness.png)

**7. LoRA moves the lower layers further from pretrained BERT.** Linear CKA of the `[CLS]` vector
is lower for LoRA than for full fine-tuning in layers 2–6, and similar or slightly higher from
layer 7 on. This is descriptive: the two methods also use different learning rates.

![Representation similarity](docs/figures/representation_cka.png)

**8. Errors are shared.** Business and Sci/Tech account for the most confusions. 195 test
documents (2.6%) are misclassified by all 25 main-suite models, and two seeds of one method
disagree on 2.0–2.4% of documents. Averaging five seeds adds 0.25–0.37 points.

## Method

```mermaid
flowchart LR
    A[AG News] --> B[Fixed stratified split<br/>115k train · 5k validation]
    B --> C{Adaptation}
    C -->|all weights| D[Full fine-tuning]
    C -->|rank-r updates to query and value<br/>plus classifier| E[LoRA]
    D --> F[Best epoch on validation]
    E --> F
    F --> G[Single test-set scoring<br/>logits saved]
    G --> H[Calibration · significance · error analysis]
    F --> I[Saved weights<br/>latency · robustness · CKA]
```

LoRA replaces a frozen weight `W` with `W + (α/r)·BA`, where `A` and `B` have rank `r`. Protocol,
metric definitions and threats to validity are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Quick start

```bash
git clone https://github.com/reza-ramezani/Fine-Tuning-BERT-with-LoRA-for-classification-of-AGNewsHF-Dataset
cd Fine-Tuning-BERT-with-LoRA-for-classification-of-AGNewsHF-Dataset
pip install -e ".[train,report,dev]"

# classify text with a published model (downloads only that run)
lora-study predict --experiment lora_r32 --seed 15 "Oil prices climb as supply fears grow"

# rebuild every table and figure from the committed results (CPU, no downloads)
lora-study report --results results/study_v2 --out docs
```

## Reproducing the training

```bash
lora-study run    --config configs/main.yaml     --suite main     --models-dir models
lora-study run    --config configs/ablation.yaml --suite ablation --stage screen
lora-study select --config configs/ablation.yaml
lora-study run    --config configs/ablation.yaml --suite ablation --stage confirm
lora-study aggregate --config configs/main.yaml  --suite main
lora-study diagnose  --config configs/main.yaml  --suite main --models-dir models --back-translation
```

The published study used commit `ab1537b`, Python 3.13, torch 2.14.1 (CUDA 13.0), transformers
5.27.1, peft 0.22.0 and datasets 5.2.0 on Tesla T4 GPUs: 43 training runs, 18.7 GPU-hours in
optimisation steps. Exact package lists are in `results/study_v2/report/`. Runs are resumable,
identical configurations are reused across suites, and each result carries a fingerprint of its
settings, so results from different settings cannot be mixed silently.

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

**Two-stage protocol, fixed before any results.** Every level is first trained with one seed
(13). The three levels with the highest **validation** accuracy (ties broken by name) are then
trained with seeds 14 and 15. The other levels are reported as single-seed screening results,
without intervals. The base and full-FT 2e-5 points are identical to main-suite runs and are
reused, so they are not part of the ranking. Test scores play no role in the selection.

The default settings give 43 training runs: 25 main, 12 screening and 6 confirmation.

One-factor-at-a-time sweeps are cheap and interpretable but cannot reveal interactions
(e.g. the best learning rate may depend on the target modules).

## Repository layout

```
src/lora_study/     package: config, data, modelling, training, statistics, diagnostics,
                    reporting, Hub inference and command-line interface
configs/            main, ablation and smoke configurations
results/study_v2/   per-run metrics and logits, logs, configs, aggregated reports and figures
docs/               generated results, methodology, figures
notebooks/          analysis notebook (as executed), and an archived first exploration
tests/              unit tests, and integrity tests for the published results
```

## Engineering notes

- Strict YAML configuration: unknown keys and invalid values fail early.
- Atomic result writes, so an interrupted session cannot leave half a record.
- Heavy dependencies are optional; CI runs on Python 3.10 and 3.12 without a GPU stack.
- CI recomputes accuracy, macro-F1 and ECE of all 49 published result records from their logits.

## Limitations and future work

One dataset, one encoder and three epochs. AG News is close to saturated. Screening rows of the
ablation have one seed. LoRA's learning rate and schedule were not tuned in the main comparison.
Cost uses an assumed price of 0.35 USD per GPU-hour. Batched inference gave only about 1.2 times
the throughput of single documents, which is unusually low and unexplained, so treat throughput
as a relative measurement.

Not yet implemented: longer LoRA schedules with a learning-rate search per rank, DoRA and QLoRA,
a decoder-only LLM, and a multilingual or Persian task.

## References

- Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
- Guo, C., et al. (2017). On Calibration of Modern Neural Networks. *ICML*.
- Kornblith, S., et al. (2019). Similarity of Neural Network Representations Revisited. *ICML*.
- Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level Convolutional Networks for Text
  Classification. *NeurIPS*. (AG News)

Released under the MIT licence; see `CITATION.cff`.

# Methodology

## Protocol

| Aspect | Design |
|---|---|
| Data | AG News, 4 balanced classes. 5,000 validation documents are split off the 120,000 training documents once, stratified, with `split_seed` 0. 7,600 test documents. Truncation at 128 tokens. |
| Model | `bert-base-uncased` with a linear classification head. |
| Training | 3 epochs, batch 32, weight decay 0.01, warm-up 6%, gradient clipping, fp16 with loss scaling. |
| Learning rates | Full fine-tuning 2e-5; LoRA 3e-4; set before the runs. |
| LoRA | Ranks 4, 8, 16, 32; alpha = 2r; dropout 0.1; `query` and `value`. BERT's pooler stays frozen, unlike in full fine-tuning. |
| Seeds | 13–17 (main), 13–15 (ablation). A seed fixes head initialisation and data order across methods, so comparisons are paired. |
| Checkpoint | Best validation accuracy. |
| Ablation | One factor at a time, screened with seed 13; the best three by validation accuracy get seeds 14 and 15. |

## Metric definitions

| Metric | Definition |
|---|---|
| Accuracy, macro-F1 | On the test set; macro-F1 is the unweighted mean of per-class F1. |
| NLL, Brier | Mean negative log-likelihood; mean squared error of the probability vector. |
| ECE, MCE | Confidence–accuracy gap over 15 equal-width bins: weighted mean and maximum. MCE is noisy here because some bins hold few documents. |
| Temperature scaling | One scalar fitted on validation logits (Guo et al., 2017). It does not change predictions. |
| Interval | 95% Student-t over seeds. Paired differences use matching seeds. |
| McNemar | Exact two-sided test per seed, full fine-tuning against each rank; Holm correction over all 20. |
| Ensemble accuracy | Argmax of the mean probabilities of five seeds. |
| Accuracy at 90% coverage | Accuracy on the 90% of documents with the highest confidence. |
| AURC | Mean selective error over all coverage levels. |
| Churn | Mean share of documents on which two seeds of a method disagree. |
| Robustness | Accuracy change on a fixed sample of 1,000 test documents: letter swaps in about 10% of words, deletion of about 15% of words, first half only, back-translation through German (Opus-MT). |
| Linear CKA | `[CLS]` vectors of 512 test documents, tuned against pretrained model, per layer. |
| Train time | Optimisation steps only, CUDA-synchronised. |
| Peak memory | `torch.cuda.max_memory_allocated` over the run. |
| Latency | Median forward-pass time after warm-up; tokenisation excluded. |
| Cost | GPU-hours times an assumed 0.35 USD per hour. |

## Threats to validity

- The main comparison does not tune hyper-parameters per method or rank.
- Twelve ablation levels were screened with one seed, so their ranking is noisy.
- Many intervals and tests are reported; only the McNemar family is corrected.
- Time, memory and latency apply to this hardware and software only.
- Training time was measured in separate cloud sessions, so it includes machine-to-machine variation.
- CKA on `[CLS]` vectors does not show that representations are better or worse, only different.

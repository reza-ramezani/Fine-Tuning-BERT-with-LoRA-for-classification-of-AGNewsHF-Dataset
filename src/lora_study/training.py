"""Single-run training loop (needs ``torch``).

A deliberately plain PyTorch loop (rather than ``Trainer``) so that wall-clock training
time and peak GPU memory are measured around exactly the optimisation steps, evaluation is
under our control, and the best-on-validation checkpoint is restored before the test set is
scored once.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

from .config import StudyConfig
from .data import PreparedData
from .experiments import Experiment
from .metrics import evaluate_logits
from .modeling import build_model, count_parameters
from .results import RunResult, load_result, result_from, run_dir, save_predictions, save_result
from .utils import get_logger, set_seed

log = get_logger(__name__)


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def predict_logits(
    model, loader: DataLoader, device: str, bf16: bool
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for batch in loader:
        labels.append(batch["labels"].numpy())
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
            out = model(**batch).logits
        logits.append(out.float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels)


def run_experiment(
    cfg: StudyConfig,
    exp: Experiment,
    seed: int,
    suite_dir: Path,
    data: PreparedData,
    force: bool = False,
) -> RunResult:
    """Train one ``(experiment, seed)`` pair and persist its result and predictions."""
    out = run_dir(suite_dir, exp.name, seed)
    if (out / "result.json").exists() and not force:
        log.info("skipping %s seed %d (result exists)", exp.name, seed)
        return load_result(out / "result.json")

    t = cfg.train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = t.mixed_precision == "bf16" and device == "cuda"
    set_seed(seed)  # seeds head init, LoRA init, dropout
    model = build_model(cfg.model_name, exp, len(data.class_names))
    trainable, total = count_parameters(model)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.to(device)

    collator = DataCollatorWithPadding(data.tokenizer, pad_to_multiple_of=8)
    shuffle_rng = torch.Generator().manual_seed(seed)  # same data order for equal seeds
    train_loader = DataLoader(
        data.train,
        batch_size=t.batch_size,
        shuffle=True,
        generator=shuffle_rng,
        collate_fn=collator,
    )
    val_loader = DataLoader(data.val, batch_size=t.eval_batch_size, collate_fn=collator)
    test_loader = DataLoader(data.test, batch_size=t.eval_batch_size, collate_fn=collator)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=exp.learning_rate, weight_decay=t.weight_decay)
    total_steps = len(train_loader) * t.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(t.warmup_ratio * total_steps), total_steps
    )

    train_seconds = 0.0
    best_acc, best_epoch, best_state = -1.0, 0, {}
    for epoch in range(1, t.epochs + 1):
        model.train()
        _sync(device)
        start = time.perf_counter()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, t.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        _sync(device)
        train_seconds += time.perf_counter() - start

        val_logits, val_labels = predict_logits(model, val_loader, device, bf16)
        acc = float((val_logits.argmax(1) == val_labels).mean())
        log.info("%s seed %d epoch %d: val acc %.4f", exp.name, seed, epoch, acc)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_state = {
                n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
            }

    peak_mb = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best_state:
                p.copy_(best_state[n].to(p.device))

    val_logits, val_labels = predict_logits(model, val_loader, device, bf16)
    test_logits, test_labels = predict_logits(model, test_loader, device, bf16)
    m = evaluate_logits(val_logits, val_labels, test_logits, test_labels, len(data.class_names))
    result = result_from(
        exp,
        seed,
        class_names=data.class_names,
        accuracy=m.accuracy,
        macro_f1=m.macro_f1,
        per_class_f1=m.per_class_f1,
        ece=m.ece,
        mce=m.mce,
        nll=m.nll,
        brier=m.brier,
        temperature=m.temperature,
        ece_temp_scaled=m.ece_temp_scaled,
        nll_temp_scaled=m.nll_temp_scaled,
        trainable_params=trainable,
        total_params=total,
        train_seconds=train_seconds,
        peak_memory_mb=peak_mb,
        best_epoch=best_epoch,
        best_val_accuracy=best_acc,
        extra={"device": device, "torch": torch.__version__},
    )
    save_result(out, result)
    save_predictions(out, val_logits, val_labels, test_logits, test_labels)

    del model, optimizer, scheduler, best_state
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result

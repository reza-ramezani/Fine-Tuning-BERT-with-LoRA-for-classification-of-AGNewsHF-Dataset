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
from .experiments import Experiment, fingerprint
from .metrics import evaluate_logits, nll, softmax
from .modeling import build_model, count_parameters
from .results import (
    RunResult,
    find_reusable,
    load_result,
    result_from,
    reuse_run,
    run_dir,
    save_predictions,
    save_result,
)
from .utils import get_logger, set_seed

log = get_logger(__name__)


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def predict_logits(
    model, loader: DataLoader, device: str, amp: torch.dtype | None
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for batch in loader:
        labels.append(batch["labels"].numpy())
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device, dtype=amp, enabled=amp is not None):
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
    model_dir: Path | None = None,
) -> RunResult:
    """Train one ``(experiment, seed)`` pair and persist its result and predictions.

    An identical finished run in a sibling suite is copied instead of trained again. With
    ``model_dir``, the best-on-validation model (adapter only for LoRA) is saved there.
    ``result.json`` is written last, so its presence means the run is complete.
    """
    out = run_dir(suite_dir, exp.name, seed)
    run_id = fingerprint(cfg, exp, seed)
    if not force:
        if (out / "result.json").exists():
            existing = load_result(out / "result.json")
            if existing.extra.get("fingerprint") != run_id:
                raise ValueError(
                    f"{out} was produced with different settings; use a new output_dir or --force"
                )
            log.info("skipping %s seed %d (result exists)", exp.name, seed)
            return existing
        source = find_reusable(suite_dir.parent, run_id, seed)
        if source is not None:
            log.info("reusing %s for %s seed %d", source, exp.name, seed)
            return reuse_run(source, out, exp)

    t = cfg.train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(t.mixed_precision)
    if device != "cuda":
        amp = None
    # fp16 needs loss scaling to avoid gradient underflow; disabled it is a no-op.
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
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
    history: list[dict] = []
    for epoch in range(1, t.epochs + 1):
        model.train()
        # Summed on the device to avoid a GPU synchronisation at every step.
        loss_sum = torch.zeros((), device=device)
        _sync(device)
        start = time.perf_counter()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=amp, enabled=amp is not None):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, t.max_grad_norm)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:  # the optimiser step was not skipped
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.detach().float()
        _sync(device)
        epoch_seconds = time.perf_counter() - start
        train_seconds += epoch_seconds

        val_logits, val_labels = predict_logits(model, val_loader, device, amp)
        acc = float((val_logits.argmax(1) == val_labels).mean())
        steps_per_second = len(train_loader) / epoch_seconds
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum.item() / len(train_loader),
                "val_loss": nll(softmax(val_logits), val_labels),
                "val_accuracy": acc,
                "steps_per_second": steps_per_second,
            }
        )
        log.info(
            "%s seed %d epoch %d: val acc %.4f (%.1f steps/s)",
            exp.name,
            seed,
            epoch,
            acc,
            steps_per_second,
        )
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

    val_logits, val_labels = predict_logits(model, val_loader, device, amp)
    test_logits, test_labels = predict_logits(model, test_loader, device, amp)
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
        extra={
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "torch": torch.__version__,
            "mixed_precision": t.mixed_precision if amp is not None else "no",
            "fingerprint": run_id,
            "history": history,
        },
    )
    if model_dir is not None:
        model.config.id2label = dict(enumerate(data.class_names))
        model.config.label2id = {name: i for i, name in enumerate(data.class_names)}
        model.save_pretrained(model_dir)
        data.tokenizer.save_pretrained(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_predictions(out, val_logits, val_labels, test_logits, test_labels)
    save_result(out, result)

    del model, optimizer, scheduler, best_state
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result

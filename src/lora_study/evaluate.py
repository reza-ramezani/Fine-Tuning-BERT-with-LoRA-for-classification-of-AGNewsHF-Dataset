"""Inference-only evaluation of saved models: latency, size, cost, robustness, representations.

Needs ``torch``, ``transformers`` and ``peft``, and the models saved by ``lora-study run
--models-dir``.
"""

from __future__ import annotations

import csv
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .config import StudyConfig
from .data import load_splits
from .diagnostics import PERTURBATIONS, aurc, linear_cka, perturb, seed_churn
from .results import load_predictions, load_suite_results, run_dir
from .utils import get_logger

log = get_logger(__name__)


def load_model(model_dir: Path, base_name: str, n_classes: int, method: str):
    if method == "full":
        return AutoModelForSequenceClassification.from_pretrained(model_dir)
    from peft import PeftModel

    base = AutoModelForSequenceClassification.from_pretrained(base_name, num_labels=n_classes)
    return PeftModel.from_pretrained(base, model_dir)


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _encode(tokenizer, texts, max_length: int, device: str):
    batch = tokenizer(
        list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt"
    )
    return {k: v.to(device) for k, v in batch.items()}


@torch.inference_mode()
def predict(model, tokenizer, texts, max_length: int, device: str, batch_size: int = 64):
    preds = []
    for i in range(0, len(texts), batch_size):
        batch = _encode(tokenizer, texts[i : i + batch_size], max_length, device)
        preds.append(model(**batch).logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


@torch.inference_mode()
def latency(model, tokenizer, texts, max_length: int, device: str, batch_size: int) -> dict:
    """Median time per batch of the forward pass (tokenisation excluded), after warm-up."""
    batches = [
        _encode(tokenizer, texts[i : i + batch_size], max_length, device)
        for i in range(0, len(texts) - batch_size + 1, batch_size)
    ]
    if not batches:
        raise ValueError(f"need at least {batch_size} texts to time batch size {batch_size}")
    for batch in batches[:5]:
        model(**batch)
    times = []
    for batch in batches:
        _sync(device)
        start = time.perf_counter()
        model(**batch)
        _sync(device)
        times.append(time.perf_counter() - start)
    median = float(np.median(times))
    return {
        "batch_size": batch_size,
        "latency_ms": 1000 * median,
        "docs_per_second": batch_size / median,
    }


@torch.inference_mode()
def cls_states(model, tokenizer, texts, max_length: int, device: str) -> list[np.ndarray]:
    """[CLS] vector of every layer for every text."""
    chunks = []
    for i in range(0, len(texts), 64):
        batch = _encode(tokenizer, texts[i : i + 64], max_length, device)
        states = model(**batch, output_hidden_states=True).hidden_states
        chunks.append([h[:, 0].float().cpu().numpy() for h in states])
    return [np.concatenate(layer) for layer in zip(*chunks, strict=True)]


def back_translate(texts, device: str, pivot: str = "de") -> list[str]:
    """Paraphrase by translating English -> pivot -> English (needs ``sentencepiece``)."""
    from transformers import MarianMTModel, MarianTokenizer

    out = list(texts)
    for direction in (f"en-{pivot}", f"{pivot}-en"):
        name = f"Helsinki-NLP/opus-mt-{direction}"
        tokenizer = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name).to(device).eval()
        translated = []
        for i in range(0, len(out), 32):
            batch = _encode(tokenizer, out[i : i + 32], 256, device)
            with torch.inference_mode():
                ids = model.generate(**batch, max_new_tokens=256)
            translated += tokenizer.batch_decode(ids, skip_special_tokens=True)
        out = translated
    return out


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prediction_diagnostics(suite_dir: Path, out_dir: Path) -> None:
    """Selective prediction and seed stability, from saved logits alone."""
    selective, by_exp = [], defaultdict(list)
    for r in load_suite_results(suite_dir):
        p = load_predictions(run_dir(suite_dir, r.experiment, r.seed))
        score = aurc(p["test_logits"], p["test_labels"])
        selective.append({"experiment": r.experiment, "seed": r.seed, "aurc": score})
        by_exp[r.experiment].append(p["test_logits"].argmax(1))
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "selective.csv", selective)
    _write(
        out_dir / "stability.csv",
        [{"experiment": k, "seeds": len(v), "churn": seed_churn(v)} for k, v in by_exp.items()],
    )


def model_diagnostics(
    cfg: StudyConfig,
    suite: str,
    models_dir: Path,
    n_docs: int = 1000,
    backtranslation: bool = False,
    paraphrases: Path | None = None,
) -> Path:
    """Run every analysis; model-based rows cover the runs whose weights are in ``models_dir``."""
    suite_dir = cfg.suite_dir(suite)
    out_dir = suite_dir / "diagnostics"
    prediction_diagnostics(suite_dir, out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = load_splits(cfg)
    texts, labels = list(splits.test["text"]), np.array(splits.test["label"])
    subset = sorted(random.Random(0).sample(range(len(texts)), min(n_docs, len(texts))))
    clean = [texts[i] for i in subset]
    variants = {"clean": (clean, labels[subset])}
    for name in PERTURBATIONS:
        variants[name] = (perturb(clean, name), labels[subset])
    if backtranslation:
        variants["back_translation"] = (back_translate(clean, device), labels[subset])
    if paraphrases is not None:  # CSV with columns: index (test-set row), text
        with paraphrases.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        ids = [int(row["index"]) for row in rows]
        variants["paraphrase_original"] = ([texts[i] for i in ids], labels[ids])
        variants["paraphrase_rewritten"] = ([row["text"] for row in rows], labels[ids])

    probe = clean[:512]
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    base = AutoModel.from_pretrained(cfg.model_name).to(device).eval()
    base_states = cls_states(base, tokenizer, probe, cfg.data.max_length, device)
    del base

    efficiency, robustness, representation = [], [], []
    for r in load_suite_results(suite_dir):
        model_dir = models_dir / suite / r.experiment / f"seed_{r.seed}"
        if not model_dir.exists():
            log.warning("no saved model for %s seed %d", r.experiment, r.seed)
            continue
        key = {"experiment": r.experiment, "seed": r.seed}
        model = load_model(model_dir, cfg.model_name, len(r.class_names), r.method)
        model = model.to(device).eval()

        for variant, (inputs, target) in variants.items():
            preds = predict(model, tokenizer, inputs, cfg.data.max_length, device)
            robustness.append(
                {
                    **key,
                    "variant": variant,
                    "n": len(target),
                    "accuracy": float((preds == target).mean()),
                }
            )
        states = cls_states(model, tokenizer, probe, cfg.data.max_length, device)
        representation += [
            {**key, "layer": layer, "cka_to_pretrained": linear_cka(a, b)}
            for layer, (a, b) in enumerate(zip(base_states, states, strict=True))
        ]

        size = sum(f.stat().st_size for f in model_dir.glob("*.safetensors"))
        forms = {"adapter" if r.method == "lora" else "full": model}
        for form, candidate in list(forms.items()) + [("merged", None)]:
            if form == "merged":
                if r.method != "lora":
                    continue
                candidate = model.merge_and_unload()  # LoRA folded into the base weights
            for batch_size in (1, 32):
                timing = latency(
                    candidate, tokenizer, clean[:640], cfg.data.max_length, device, batch_size
                )
                hours = r.train_seconds / 3600
                efficiency.append(
                    {
                        **key,
                        "form": form,
                        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                        **timing,
                        "saved_mb": size / 2**20,
                        "train_gpu_hours": hours,
                        "train_cost_usd": hours * cfg.gpu_price_per_hour,
                        "usd_per_million_docs": 1e6
                        / timing["docs_per_second"]
                        / 3600
                        * cfg.gpu_price_per_hour,
                    }
                )
        del model, forms, candidate
        if device == "cuda":
            torch.cuda.empty_cache()

    _write(out_dir / "efficiency.csv", efficiency)
    _write(out_dir / "robustness.csv", robustness)
    _write(out_dir / "representation.csv", representation)
    return out_dir

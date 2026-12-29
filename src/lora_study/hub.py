"""Load any published run from the Hugging Face Hub and classify text with it."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .results import load_result

DEFAULT_REPO = "reza-ramezani/bert-agnews-full-vs-lora"
BASE_MODEL = "bert-base-uncased"


def run_path(experiment: str, seed: int, suite: str = "main") -> str:
    """Folder of one run inside the model repository."""
    if suite not in ("main", "ablation"):
        raise ValueError(f"unknown suite {suite!r}")
    return f"{suite}/{experiment}/seed_{seed}"


def fetch_run(experiment: str, seed: int, suite: str = "main", repo_id: str = DEFAULT_REPO) -> Path:
    """Download the files of one run only (the repository holds several gigabytes)."""
    from huggingface_hub import snapshot_download

    rel = run_path(experiment, seed, suite)
    root = Path(snapshot_download(repo_id, allow_patterns=[f"{rel}/*"]))
    if not (root / rel / "result.json").exists():
        raise FileNotFoundError(f"{repo_id} has no run {rel}")
    return root / rel


def classify(model_dir: Path, texts: Sequence[str], base_model: str = BASE_MODEL) -> list[dict]:
    """Label and class probabilities for each text, using a saved run."""
    import torch
    from transformers import AutoTokenizer

    from .evaluate import load_model

    info = load_result(model_dir / "result.json")
    model = load_model(model_dir, base_model, len(info.class_names), info.method).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    batch = tokenizer(
        list(texts), truncation=True, max_length=128, padding=True, return_tensors="pt"
    )
    with torch.inference_mode():
        probs = model(**batch).logits.softmax(dim=-1)
    return [
        {
            "label": info.class_names[int(row.argmax())],
            "probabilities": dict(zip(info.class_names, row.tolist(), strict=True)),
        }
        for row in probs
    ]

"""Model construction: full fine-tuning or LoRA via PEFT (needs ``torch``/``peft``)."""

from __future__ import annotations

from .experiments import Experiment


def build_model(model_name: str, exp: Experiment, num_labels: int):
    """Sequence-classification model; LoRA adapters on ``exp.target_modules`` if requested.

    For ``TaskType.SEQ_CLS`` PEFT keeps the randomly initialised classification head fully
    trainable alongside the adapters, so the two methods differ only in how the encoder
    is adapted. Classifier-head initialisation depends only on the seed, which keeps runs
    with equal seeds comparable.
    """
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    if exp.method == "full":
        return model
    from peft import LoraConfig, TaskType, get_peft_model

    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=exp.rank,
        lora_alpha=exp.alpha,
        lora_dropout=exp.dropout,
        target_modules=list(exp.target_modules),
        bias="none",
    )
    return get_peft_model(model, config)


def count_parameters(model) -> tuple[int, int]:
    """``(trainable, total)`` parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

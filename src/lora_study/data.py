"""AG News loading, stratified validation split, and tokenisation (needs ``datasets``).

One fixed split (``data.split_seed``) is shared by *every* run, so training seeds vary only
initialisation and data order, never the data itself. The test set is touched once per run,
at the checkpoint selected on validation accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import StudyConfig


@dataclass
class RawSplits:
    class_names: list[str]
    train: object  # datasets.Dataset with columns text, label
    val: object
    test: object


def load_splits(cfg: StudyConfig) -> RawSplits:
    from datasets import load_dataset

    d = cfg.data
    raw = load_dataset(d.dataset_name)
    class_names = list(raw["train"].features["label"].names)
    split = raw["train"].train_test_split(
        test_size=d.val_size, seed=d.split_seed, stratify_by_column="label"
    )
    train, val, test = split["train"], split["test"], raw["test"]
    if d.train_size is not None:
        train = train.shuffle(seed=d.split_seed).select(range(min(d.train_size, len(train))))
    if d.test_size is not None:
        test = test.shuffle(seed=d.split_seed).select(range(min(d.test_size, len(test))))
    return RawSplits(class_names, train, val, test)


@dataclass
class PreparedData:
    class_names: list[str]
    tokenizer: object
    train: object
    val: object
    test: object
    test_texts: list[str]


def prepare_data(cfg: StudyConfig) -> PreparedData:
    from transformers import AutoTokenizer

    splits = load_splits(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=cfg.data.max_length)

    def encode(ds):
        return ds.map(tokenize, batched=True, remove_columns=["text"]).rename_column(
            "label", "labels"
        )

    return PreparedData(
        class_names=splits.class_names,
        tokenizer=tokenizer,
        train=encode(splits.train),
        val=encode(splits.val),
        test=encode(splits.test),
        test_texts=list(splits.test["text"]),
    )

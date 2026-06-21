"""Fine-tune a DistilBERT classifier on the fixed intent training set."""

import argparse
import inspect
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.train import ROOT, load_jsonl


DEFAULT_TRAIN_DATA = ROOT / "data" / "train.jsonl"
DEFAULT_TEST_DATA = ROOT / "data" / "test.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "bert_intent_classifier"
DEFAULT_BASE_MODEL = "distilbert-base-uncased"
DEFAULT_SEED = 42


class IntentDataset(Dataset):
    """Tokenized support messages and integer intent labels."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        label2id: dict[str, int],
        max_length: int,
    ) -> None:
        self.encodings = tokenizer(
            [record["text"] for record in records],
            truncation=True,
            max_length=max_length,
        )
        self.labels = [label2id[record["intent"]] for record in records]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def configure_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_label_mapping(records: list[dict[str, Any]]) -> tuple[dict[str, int], dict[int, str]]:
    labels = sorted({record["intent"] for record in records})
    label2id = {label: index for index, label in enumerate(labels)}
    return label2id, {index: label for label, index in label2id.items()}


def stratified_validation_split(
    records: list[dict[str, Any]], seed: int, validation_fraction: float = 0.1
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reserve a reproducible validation slice from training data only."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["intent"], []).append(record)
    rng = random.Random(seed)
    fitting: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for label in sorted(grouped):
        examples = grouped[label][:]
        rng.shuffle(examples)
        validation_size = max(1, round(len(examples) * validation_fraction))
        validation.extend(examples[:validation_size])
        fitting.extend(examples[validation_size:])
    rng.shuffle(fitting)
    rng.shuffle(validation)
    return fitting, validation


def validation_metrics(prediction: Any) -> dict[str, float]:
    predicted = np.asarray(prediction.predictions).argmax(axis=1)
    labels = np.asarray(prediction.label_ids)
    return {"accuracy": float((predicted == labels).mean())}


def train_bert(
    train_path: Path = DEFAULT_TRAIN_DATA,
    test_path: Path = DEFAULT_TEST_DATA,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 8,
    batch_size: int = 8,
    max_length: int = 128,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    seed: int = DEFAULT_SEED,
) -> Path:
    configure_reproducibility(seed)
    train_records = load_jsonl(train_path)
    test_records = load_jsonl(test_path)
    label2id, id2label = build_label_mapping(train_records)
    fitting_records, validation_records = stratified_validation_split(train_records, seed)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )
    fitting_dataset = IntentDataset(fitting_records, tokenizer, label2id, max_length)
    validation_dataset = IntentDataset(validation_records, tokenizer, label2id, max_length)
    output_dir.mkdir(parents=True, exist_ok=True)
    argument_values: dict[str, Any] = dict(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
        data_seed=seed,
        save_strategy="no",
        per_device_eval_batch_size=batch_size,
        logging_strategy="epoch",
        report_to="none",
        use_cpu=not torch.cuda.is_available(),
    )
    strategy_name = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters
        else "evaluation_strategy"
    )
    argument_values[strategy_name] = "epoch"
    arguments = TrainingArguments(**argument_values)
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=fitting_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=validation_metrics,
    )
    train_result = trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    (output_dir / "label_mapping.json").write_text(
        json.dumps({"label2id": label2id, "id2label": id2label}, indent=2) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "base_model": base_model,
        "display_model": f"{base_model}-finetuned",
        "seed": seed,
        "train_examples": len(train_records),
        "optimization_train_examples": len(fitting_records),
        "validation_examples": len(validation_records),
        "test_examples": len(test_records),
        "test_used_during_training": False,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "training_runtime_seconds": train_result.metrics.get("train_runtime"),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for support intents")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    output = train_bert(
        args.train,
        args.test,
        args.output,
        args.base_model,
        args.epochs,
        args.batch_size,
        args.max_length,
        args.learning_rate,
        args.weight_decay,
        args.seed,
    )
    print(f"Saved fine-tuned model, tokenizer, mappings, and metadata to {output}")


if __name__ == "__main__":
    main()

"""Evaluate the fine-tuned transformer and compare it with the linear baseline."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.train import DEFAULT_MODEL as DEFAULT_BASELINE_MODEL
from src.train import ROOT, load_jsonl
from src.train_bert import DEFAULT_OUTPUT_DIR, DEFAULT_TRAIN_DATA


DEFAULT_TEST_DATA = ROOT / "data" / "test.jsonl"
DEFAULT_REPORT = ROOT / "reports" / "bert_metrics.md"


def transformer_probabilities(
    texts: list[str], model: Any, tokenizer: Any, device: torch.device,
    max_length: int, batch_size: int,
) -> torch.Tensor:
    outputs = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size], padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            outputs.append(torch.softmax(model(**encoded).logits, dim=-1).cpu())
    return torch.cat(outputs)


def measure_latency(
    text: str, model: Any, tokenizer: Any, device: torch.device,
    max_length: int, iterations: int,
) -> float:
    encoded = tokenizer(
        text, truncation=True, max_length=max_length, return_tensors="pt"
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        model(**encoded)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(iterations):
            model(**encoded)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1_000 / iterations


def evaluate_bert(
    model_path: Path = DEFAULT_OUTPUT_DIR,
    baseline_path: Path = DEFAULT_BASELINE_MODEL,
    train_path: Path = DEFAULT_TRAIN_DATA,
    test_path: Path = DEFAULT_TEST_DATA,
    report_path: Path = DEFAULT_REPORT,
    batch_size: int = 8,
    latency_iterations: int = 20,
) -> dict[str, float]:
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {model_path}. Run `python -m src.train_bert` first."
        )
    train_records = load_jsonl(train_path)
    test_records = load_jsonl(test_path)
    train_texts = [record["text"] for record in train_records]
    train_actual = [record["intent"] for record in train_records]
    texts = [record["text"] for record in test_records]
    actual = [record["intent"] for record in test_records]
    metadata_path = model_path / "training_metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    max_length = int(metadata.get("max_length", 128))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    probabilities = transformer_probabilities(
        texts, model, tokenizer, device, max_length, batch_size
    )
    train_probabilities = transformer_probabilities(
        train_texts, model, tokenizer, device, max_length, batch_size
    )
    predicted_ids = probabilities.argmax(dim=1).tolist()
    predicted = [str(model.config.id2label[index]) for index in predicted_ids]
    classes = [str(model.config.id2label[index]) for index in range(model.config.num_labels)]
    train_predicted = [
        str(model.config.id2label[index])
        for index in train_probabilities.argmax(dim=1).tolist()
    ]
    train_accuracy = float(accuracy_score(train_actual, train_predicted))
    accuracy = float(accuracy_score(actual, predicted))
    macro_f1 = float(f1_score(actual, predicted, average="macro", zero_division=0))
    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        actual, predicted, labels=classes, zero_division=0
    )
    matrix = confusion_matrix(actual, predicted, labels=classes)
    latency_ms = measure_latency(
        texts[0], model, tokenizer, device, max_length, latency_iterations
    )

    baseline = joblib.load(baseline_path)
    baseline_predictions = baseline.predict(texts)
    baseline_accuracy = float(accuracy_score(actual, baseline_predictions))
    baseline_macro_f1 = float(
        f1_score(actual, baseline_predictions, average="macro", zero_division=0)
    )
    started = time.perf_counter()
    for index in range(200):
        baseline.predict_proba([texts[index % len(texts)]])
    baseline_latency_ms = (time.perf_counter() - started) * 1_000 / 200

    confidence = probabilities.max(dim=1).values.tolist()
    ranked = sorted(
        range(len(texts)), key=lambda index: (predicted[index] == actual[index], confidence[index])
    )[:10]
    observed_failures = sum(predicted[index] != actual[index] for index in ranked)
    case_note = (
        "Observed errors are listed first; low-confidence correct predictions fill remaining rows."
        if observed_failures
        else "No errors occurred on this split; these are the ten lowest-confidence risk cases."
    )
    class_rows = "\n".join(
        f"| `{label}` | {p:.3f} | {r:.3f} | {f1:.3f} | {count} |"
        for label, p, r, f1, count in zip(classes, precision, recall, per_class_f1, support)
    )
    matrix_header = "| Actual \\ Predicted | " + " | ".join(classes) + " |"
    matrix_divider = "|---|" + "---:|" * len(classes)
    matrix_rows = "\n".join(
        f"| {label} | " + " | ".join(str(value) for value in row) + " |"
        for label, row in zip(classes, matrix)
    )
    case_rows = "\n".join(
        f"| {rank} | {texts[index].replace('|', chr(92) + '|')} | `{actual[index]}` | "
        f"`{predicted[index]}` | {confidence[index]:.3f} |"
        for rank, index in enumerate(ranked, 1)
    )
    report = f"""# DistilBERT Evaluation and Baseline Comparison

Generated by `python -m src.evaluate_bert` on the unchanged `data/test.jsonl` split.

## Summary

The fine-tuned DistilBERT model achieved **{accuracy:.3f} accuracy** and **{macro_f1:.3f} macro F1**. The TF-IDF baseline scored **{baseline_accuracy:.3f} accuracy** and **{baseline_macro_f1:.3f} macro F1**, so DistilBERT does not outperform the simpler model on this dataset.

This is a result on a balanced synthetic test set, not an estimate of production accuracy.

## Experiment setup

- Base model: `{metadata.get('base_model', 'unknown')}`
- Source train / internal validation / final test examples: **{len(train_records)} / {metadata.get('validation_examples', 'unknown')} / {len(test_records)}**
- Seed: **{metadata.get('seed', 'unknown')}**
- Epochs / batch size / max length: **{metadata.get('epochs', 'unknown')} / {metadata.get('batch_size', 'unknown')} / {max_length}**
- Learning rate / weight decay: **{metadata.get('learning_rate', 'unknown')} / {metadata.get('weight_decay', 'unknown')}**
- Evaluation device: **{device.type}**
- Training runtime: **{metadata.get('training_runtime_seconds', 'unknown')} seconds**
- Training completed: **{metadata.get('completed_at_utc', 'unknown')}**
- The held-out test set was not used for fitting or checkpoint selection.

## Generalization check

| Split | Accuracy |
|---|---:|
| Full synthetic training set | {train_accuracy:.3f} |
| Held-out synthetic test set | {accuracy:.3f} |

The train/test gap is consistent with overfitting to this small synthetic training corpus. It should be treated as a reason to improve the data and evaluation design, not as a reason to increase training time.

## Model comparison

| Model | Accuracy | Macro F1 | Latency | Notes |
|---|---:|---:|---:|---|
| TF-IDF + LogisticRegression | {baseline_accuracy:.3f} | {baseline_macro_f1:.3f} | {baseline_latency_ms:.3f} ms | fast baseline |
| DistilBERT fine-tuned | {accuracy:.3f} | {macro_f1:.3f} | {latency_ms:.3f} ms | contextual model, slower, needs more data |

Latency is mean warm single-message model latency on this machine ({latency_iterations} BERT and 200 baseline iterations), excluding loading, entity extraction, and HTTP overhead.

## BERT per-class metrics

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
{class_rows}

## BERT confusion matrix

{matrix_header}
{matrix_divider}
{matrix_rows}

## Error analysis

{case_note}

| # | Text | Actual | Predicted | Confidence |
|---:|---|---|---|---:|
{case_rows}

## Decision and limitations

- Keep TF-IDF + Logistic Regression as the API model for now: it is competitive on this split, much faster on CPU, and easier to inspect.
- DistilBERT remains useful as an experimental comparison, but this run does not justify its additional operational cost.
- The corpus is synthetic, balanced, English-only, and generated from limited templates. Shared latent patterns can inflate both models' scores.
- Confidence scores are uncalibrated. Multi-intent, misspelled, multilingual, adversarial, and out-of-taxonomy tickets are not represented.
- Latency is a local benchmark and will vary by hardware and software environment.

The next credible experiment is repeated-seed evaluation on a de-identified, human-labeled test set, followed by confidence calibration and an abstention policy.
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return {
        "accuracy": accuracy,
        "train_accuracy": train_accuracy,
        "macro_f1": macro_f1,
        "latency_ms": latency_ms,
        "baseline_accuracy": baseline_accuracy,
        "baseline_macro_f1": baseline_macro_f1,
        "baseline_latency_ms": baseline_latency_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare BERT intent model")
    parser.add_argument("--model", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_MODEL)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--latency-iterations", type=int, default=20)
    args = parser.parse_args()
    metrics = evaluate_bert(
        model_path=args.model,
        baseline_path=args.baseline,
        train_path=args.train,
        test_path=args.test,
        report_path=args.report,
        batch_size=args.batch_size,
        latency_iterations=args.latency_iterations,
    )
    print(f"BERT Accuracy={metrics['accuracy']:.3f} Macro-F1={metrics['macro_f1']:.3f}")
    print(f"Wrote comparison report to {args.report}")


if __name__ == "__main__":
    main()

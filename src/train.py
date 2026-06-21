"""Train and persist the intent classifier."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocess import normalize_text


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "train.jsonl"
DEFAULT_MODEL = ROOT / "models" / "intent_classifier.joblib"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    max_features=12_000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1_000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def train(data_path: Path = DEFAULT_DATA, model_path: Path = DEFAULT_MODEL) -> Pipeline:
    records = load_jsonl(data_path)
    model = build_pipeline()
    model.fit([record["text"] for record in records], [record["intent"] for record in records])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the support intent classifier")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    train(args.data, args.output)
    print(f"Saved trained model to {args.output}")


if __name__ == "__main__":
    main()


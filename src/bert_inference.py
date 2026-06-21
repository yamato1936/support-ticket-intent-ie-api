"""Local inference for the fine-tuned BERT-family intent classifier."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.entity_extractor import extract_entities
from src.train import ROOT


DEFAULT_BERT_MODEL_PATH = ROOT / "models" / "bert_intent_classifier"


class BertIntentPredictor:
    """Load a saved transformer once and perform CPU/GPU-aware inference."""

    def __init__(self, model_path: Path | str = DEFAULT_BERT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not (self.model_path / "config.json").exists():
            raise FileNotFoundError(
                f"BERT model not found at {self.model_path}. "
                "Run `python -m src.train_bert` first."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        metadata_path = self.model_path / "training_metadata.json"
        self.metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )

    def predict(self, text: str) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("text must not be empty")
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=int(self.metadata.get("max_length", 128)),
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(**encoded).logits, dim=-1)[0]
        best_index = int(torch.argmax(probabilities).item())
        intent = str(self.model.config.id2label[best_index])
        return {
            "intent": intent,
            "confidence": round(float(probabilities[best_index].item()), 4),
            "model": str(
                self.metadata.get("display_model", "distilbert-base-uncased-finetuned")
            ),
            "entities": extract_entities(text),
        }


@lru_cache(maxsize=1)
def _default_predictor() -> BertIntentPredictor:
    return BertIntentPredictor()


def predict_bert(text: str) -> dict[str, Any]:
    """Predict one intent with the default saved model."""
    return _default_predictor().predict(text)

from pathlib import Path

import pytest


MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "bert_intent_classifier"


def test_bert_inference_returns_intent_and_confidence_when_trained() -> None:
    if not (MODEL_DIR / "config.json").exists():
        pytest.skip("BERT model has not been trained")

    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.bert_inference import predict_bert

    result = predict_bert("My confirmed USDT deposit is still missing")

    assert isinstance(result["intent"], str)
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["model"].endswith("-finetuned")
    assert isinstance(result["entities"], dict)
    assert (MODEL_DIR / "label_mapping.json").exists()

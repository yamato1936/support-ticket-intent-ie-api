from src.inference import IntentPredictor


def test_predictor_returns_intent_and_confidence() -> None:
    result = IntentPredictor().predict(
        "My USDT deposit is confirmed but missing. TxID: abc123xyz"
    )

    assert result["intent"] == "deposit_not_credited"
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["recommended_route"] == "deposit_support"


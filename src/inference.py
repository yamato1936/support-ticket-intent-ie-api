"""Combined intent prediction and entity extraction."""

from pathlib import Path
from typing import Any

import joblib

from src.entity_extractor import extract_entities


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "intent_classifier.joblib"

ROUTES = {
    "deposit_not_credited": "deposit_support",
    "withdrawal_delay": "withdrawal_support",
    "api_key_permission": "api_support",
    "order_not_filled": "trading_support",
    "kyc_verification": "identity_verification",
    "account_security": "security_response",
    "funding_fee_question": "derivatives_support",
    "network_selection": "blockchain_operations",
}

EXPLANATIONS = {
    "deposit_not_credited": "The message contains language associated with a missing or uncredited deposit.",
    "withdrawal_delay": "The message indicates a withdrawal is pending, delayed, or incomplete.",
    "api_key_permission": "The message concerns API key access or permissions.",
    "order_not_filled": "The message describes an order that did not execute as expected.",
    "kyc_verification": "The message concerns identity verification or a KYC review.",
    "account_security": "The message indicates a possible account-access or security issue.",
    "funding_fee_question": "The message asks about perpetual-contract funding fees or rates.",
    "network_selection": "The message asks which blockchain network to use or reports a network mismatch.",
}


class IntentPredictor:
    """Load a trained classifier once and serve repeated predictions."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Run `python -m src.train` first."
            )
        self.model = joblib.load(self.model_path)

    def predict(self, text: str) -> dict[str, Any]:
        probabilities = self.model.predict_proba([text])[0]
        best_index = int(probabilities.argmax())
        intent = str(self.model.classes_[best_index])
        confidence = float(probabilities[best_index])
        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "entities": extract_entities(text),
            "recommended_route": ROUTES[intent],
            "explanation": EXPLANATIONS[intent],
        }


# Support Ticket Intent & Information Extraction API

A compact, production-oriented NLP baseline for triaging English-language crypto exchange support tickets. The service predicts one of eight operational intents, extracts routing-relevant entities with deterministic rules, and exposes the result through FastAPI.

No real customer data or paid external API is used. The repository is designed as a reproducible portfolio artifact for NLP / AI Algorithm Engineering work—not as a claim of production readiness based on synthetic scores.

## Why this project matters

Support automation is useful only when it connects language understanding to an operational decision. This project therefore covers the complete path from labeled data and offline evaluation to a typed inference API, tests, routing, and explicit limitations. It favors an interpretable linear baseline that is inexpensive to train, fast on CPU, and straightforward to debug.

## Architecture

```text
Support message
      |
      +--> TF-IDF + Logistic Regression --> intent + confidence
      |
      +--> regex / dictionaries ----------> entities
                                                |
                         intent-to-queue map ---+--> API response
```

The model is loaded once during FastAPI startup. Intent inference and entity extraction remain separate so extraction rules can be audited and changed without retraining the classifier.

## Task formulation

The classifier performs single-label classification over:

- `deposit_not_credited`
- `withdrawal_delay`
- `api_key_permission`
- `order_not_filled`
- `kyc_verification`
- `account_security`
- `funding_fee_question`
- `network_selection`

The extractor recognizes the requested assets (`BTC`, `ETH`, `USDT`, `USDC`, `XRP`, `SOL`), networks (`ERC20`, `TRC20`, `BEP20`, `Arbitrum`, `Optimism`, `Solana`), transaction IDs, order IDs, API permission phrases, and KYC levels. Entity values are omitted when no supported pattern is present.

## Data

The fixed corpus contains 96 training examples and 32 held-out test examples, balanced across eight classes. All examples are synthetic. Train and test use different sentence templates and reference IDs.

The checked-in files are:

- `data/train.jsonl`
- `data/test.jsonl`

They can be reproduced with `python scripts/generate_dataset.py`. Each JSONL record contains `text`, `intent`, and an `entities` object.

## Model choice

The baseline uses word unigram/bigram `TfidfVectorizer` features and class-balanced `LogisticRegression`. This combination is a strong first model for a small, well-defined routing taxonomy: it trains quickly, has low CPU latency, returns class probabilities, and gives maintainers a transparent vocabulary-driven system before more expensive models are considered.

## Setup and commands

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.train
python -m src.evaluate
python -m uvicorn src.api:app --reload
python -m pytest
```

Training writes `models/intent_classifier.joblib`. Evaluation rewrites `reports/metrics.md`, including dataset sizes, accuracy, macro F1, per-class F1, confusion matrix, five failure/risk cases, and local model latency.

## API usage

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"My USDT deposit on TRC20 has not arrived. TxID is abc123."}'
```

Example response:

```json
{
  "intent": "deposit_not_credited",
  "confidence": 0.91,
  "entities": {
    "asset": "USDT",
    "network": "TRC20",
    "tx_id": "abc123"
  },
  "recommended_route": "deposit_support",
  "explanation": "The message contains language associated with a missing or uncredited deposit."
}
```

The exact confidence depends on the trained artifact. Interactive OpenAPI documentation is available at `/docs` while the server is running. Requests are constrained to non-empty text of at most 10,000 characters.

## Evaluation results and failure analysis

Run `python -m src.evaluate` to reproduce results for the checked-in model and test split. The complete generated report is in [`reports/metrics.md`](reports/metrics.md).

Synthetic held-out performance is a pipeline sanity check, not evidence of live accuracy. Template-generated examples have less ambiguity, noise, class overlap, and language variation than real tickets. The report therefore includes the lowest-confidence cases when there are fewer than five true errors. This makes uncertainty visible without inventing failures.

The most important production risks are multi-intent messages, unseen assets and chains, misspellings, code-switching, ambiguous references, and distribution shift. Probability calibration and an abstention route would be required before automated routing.

## Relation to a real support AI system

In a production stack, this service would sit behind message ingestion and ahead of a ticket queue or agent-assist interface. Recommended routes should be treated as suggestions with policy controls, observability, and human fallback—not as irreversible actions. A mature system would add de-identification, annotation quality checks, calibrated confidence thresholds, drift monitoring, entity-level metrics, multilingual handling, and feedback from corrected agent decisions.

The rule-based extractor is intentionally conservative: predictable false negatives are safer to inspect than silent extraction guesses. The linear classifier is similarly a baseline against which larger language models or embedding systems should demonstrate measurable value in realistic evaluation slices.

## Repository layout

```text
data/                 Synthetic train and test JSONL
models/               Serialized scikit-learn pipeline
reports/metrics.md    Reproducible offline report
scripts/              Deterministic dataset generator
src/                  Training, evaluation, inference, IE, and API code
tests/                Entity, predictor, and API tests
```

## Testing

`python -m pytest` checks core asset/network/transaction extraction, additional order/API/KYC extraction, classifier output, both API endpoints, and request validation. Running pytest through the active Python interpreter ensures that it uses the dependencies installed in the virtual environment. Retrain the model before running tests if the serialized artifact is absent or intentionally deleted.

## Responsible use and limitations

This is an educational baseline built from synthetic English data. It must not be deployed as the sole decision-maker for account security, identity verification, asset recovery, or other high-impact support workflows. Never log secrets such as API credentials; transaction and order references should be handled according to the deployment's privacy and retention policy.

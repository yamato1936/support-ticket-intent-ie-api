# Support Ticket Intent & Information Extraction API

An end-to-end NLP project for triaging English-language crypto exchange support tickets. It predicts one of eight intents, extracts routing-relevant entities, recommends a support queue, and exposes the result through FastAPI.

The repository also compares two intent classifiers on the same fixed dataset:

- a production-friendly TF-IDF + Logistic Regression baseline;
- a fine-tuned `distilbert-base-uncased` experiment.

All data is synthetic. The reported scores demonstrate that the pipeline works; they are not estimates of performance on real customer traffic.

## What the system does

```text
support message
   |
   +-- TF-IDF + Logistic Regression -- intent + confidence --+
   |                                                         |
   +-- deterministic entity extraction -- entities ----------+--> API response
                                                             |
                                      intent-to-queue mapping +

   DistilBERT is evaluated offline as a comparison model.
```

The API currently serves the linear baseline. Keeping intent classification and entity extraction separate makes the extraction rules easy to inspect and update without retraining the classifier.

### Supported intents

- `deposit_not_credited`
- `withdrawal_delay`
- `api_key_permission`
- `order_not_filled`
- `kyc_verification`
- `account_security`
- `funding_fee_question`
- `network_selection`

The extractor recognizes supported assets, networks, transaction IDs, order IDs, API permission phrases, and KYC levels. Unknown or absent entities are omitted rather than guessed.

## Results

Both models were evaluated on the same 80-example held-out synthetic test set.

| Model | Accuracy | Macro F1 | Role |
|---|---:|---:|---|
| TF-IDF + Logistic Regression | **0.900** | **0.900** | API model and operational baseline |
| Fine-tuned DistilBERT | 0.887 | 0.887 | offline comparison experiment |

The linear model is slightly more accurate on this split and is substantially faster on CPU. DistilBERT reaches perfect accuracy on the training set but 0.887 on the held-out set, which suggests that additional model complexity does not yet provide a measurable benefit for this small synthetic corpus.

Latency is hardware-dependent and is regenerated on each evaluation run. See the detailed reports for current measurements, per-class scores, confusion matrices, and error cases:

- [Baseline evaluation](reports/metrics.md)
- [DistilBERT comparison](reports/bert_metrics.md)
- [Dataset diagnostics](reports/dataset_diagnostics.md)
- [BERT overfit sanity check](reports/bert_sanity_check.md)

## Dataset

The fixed corpus contains 400 synthetic examples:

| Split | Examples per intent | Total |
|---|---:|---:|
| Training | 40 | 320 |
| Test | 10 | 80 |

The split is balanced across all eight intents and has no exact text overlap. Records in `data/train.jsonl` and `data/test.jsonl` contain `text`, `intent`, and `entities` fields.

Regenerate and audit the data with:

```bash
python scripts/generate_dataset.py
python -m src.analyze_dataset
```

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.train
python -m src.evaluate
python -m uvicorn src.api:app --reload
```

The baseline model is written to `models/intent_classifier.joblib`. Interactive API documentation is available at `http://127.0.0.1:8000/docs` while the server is running.

### Train and evaluate DistilBERT

```bash
python -m src.bert_sanity_check
python -m src.train_bert
python -m src.evaluate_bert
```

Training defaults to eight epochs, batch size 8, maximum sequence length 128, learning rate `2e-5`, weight decay `0.01`, and seed 42. A stratified validation slice is taken only from the training data; the test set is reserved for final evaluation.

The model, tokenizer, label mapping, and training metadata are written to `models/bert_intent_classifier/`. This directory is intentionally ignored by Git because the artifact is large and reproducible.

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

Confidence depends on the trained artifact. Input must be non-empty and no longer than 10,000 characters.

## Testing

```bash
python -m pytest
```

The suite covers dataset balance and leakage, entity extraction, baseline and BERT inference, API responses, and request validation. The BERT inference test is skipped when no fine-tuned model directory is present.

Latest local result: **8 passed**. The remaining Starlette `TestClient` deprecation warning comes from the installed dependency stack and does not indicate a test failure.

## Repository layout

```text
data/       synthetic training and test data
models/     trained model artifacts
reports/    generated diagnostics and evaluation reports
scripts/    deterministic dataset generation
src/        training, evaluation, inference, extraction, and API code
tests/      unit and integration tests
```

## Limitations and responsible use

This project is an educational prototype built from balanced, English-only synthetic data. Real support tickets contain more ambiguity, multilingual text, annotation noise, distribution shift, unsupported entities, and multiple intents in one message.

Before production use, the system would need human-labeled evaluation data, confidence calibration, an abstention policy, entity-level metrics, privacy controls, drift monitoring, and a human fallback. It must not be the sole decision-maker for account security, identity verification, or asset-recovery workflows, and secrets such as API credentials must never be logged.

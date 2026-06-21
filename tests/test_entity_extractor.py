from src.entity_extractor import extract_entities


def test_extracts_asset_network_and_tx_id() -> None:
    entities = extract_entities(
        "My USDT deposit on TRC20 has not arrived. TxID is abc123xyz."
    )

    assert entities["asset"] == "USDT"
    assert entities["network"] == "TRC20"
    assert entities["tx_id"] == "abc123xyz"


def test_extracts_order_permissions_and_kyc_level() -> None:
    entities = extract_entities(
        "Order ID: ORD-99881. My API should be read-only, no trade permission. KYC level 2."
    )

    assert entities["order_id"] == "ORD-99881"
    assert "read-only" in entities["api_permissions"]
    assert "trade" in entities["api_permissions"]
    assert entities["kyc_level"] == "2"


"""Rule-based extraction of operationally useful support entities."""

import re
from typing import Any


ASSETS = ("BTC", "ETH", "USDT", "USDC", "XRP", "SOL")
NETWORKS = {
    "ERC20": r"\bERC[ -]?20\b|\bEthereum(?: network)?\b",
    "TRC20": r"\bTRC[ -]?20\b|\bTron(?: network)?\b",
    "BEP20": r"\bBEP[ -]?20\b|\bBSC\b|\bBNB Smart Chain\b",
    "Arbitrum": r"\bArbitrum(?: One)?\b",
    "Optimism": r"\bOptimism\b|\bOP Mainnet\b",
    "Solana": r"\bSolana(?: network)?\b",
}

TX_PATTERN = re.compile(
    r"\b(?:tx(?:\s*id| hash)?|transaction(?: id| hash)?)(?:\s+is)?[\s:#=-]+([A-Za-z0-9_-]{5,128})\b",
    re.IGNORECASE,
)
ORDER_PATTERN = re.compile(
    r"\b(?:order(?:\s*id| number)?)[\s:#=-]+([A-Za-z0-9_-]{4,64})\b",
    re.IGNORECASE,
)


def extract_entities(text: str) -> dict[str, Any]:
    """Extract known entities without sending text to an external service."""
    entities: dict[str, Any] = {}

    asset_match = re.search(rf"\b({'|'.join(ASSETS)})\b", text, re.IGNORECASE)
    if asset_match:
        entities["asset"] = asset_match.group(1).upper()

    network_matches = []
    for canonical, pattern in NETWORKS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            network_matches.append((match.start(), canonical))
    if network_matches:
        entities["network"] = min(network_matches)[1]

    tx_match = TX_PATTERN.search(text)
    if tx_match:
        entities["tx_id"] = tx_match.group(1)

    order_match = ORDER_PATTERN.search(text)
    if order_match:
        entities["order_id"] = order_match.group(1)

    permissions = []
    permission_patterns = {
        "read-only": r"\bread[ -]?only\b|\bread permission\b",
        "trade": r"\btrad(?:e|ing) permission\b|\bpermission to trade\b|\btrade enabled\b",
        "withdraw": r"\bwithdraw(?:al)? permission\b|\bpermission to withdraw\b|\bwithdraw enabled\b",
    }
    for permission, pattern in permission_patterns.items():
        if re.search(pattern, text, re.IGNORECASE):
            permissions.append(permission)
    if permissions:
        entities["api_permissions"] = permissions

    kyc_match = re.search(
        r"\b(?:kyc|verification)(?:\s+verification)?\s*(?:level|tier)?\s*[:#-]?\s*(1|2|3|basic|advanced)\b",
        text,
        re.IGNORECASE,
    )
    if kyc_match:
        entities["kyc_level"] = kyc_match.group(1).lower()

    return entities

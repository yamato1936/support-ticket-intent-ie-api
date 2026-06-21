"""Generate the fixed, balanced synthetic train/test corpus."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ["BTC", "ETH", "USDT", "USDC", "XRP", "SOL"]
NETWORKS = ["ERC20", "TRC20", "BEP20", "Arbitrum", "Optimism", "Solana"]

# Ten distinct scenarios per class are rendered in four tones. This gives every
# intent short, polite, urgent, and longer messages without copying test text.
TRAIN_SCENARIOS = {
    "deposit_not_credited": [
        "My {asset} transfer has twelve confirmations but my balance is unchanged. TxID {tx}.",
        "The funds reached my {network} address and still do not appear in the exchange wallet.",
        "I sent {asset} yesterday; the explorer says success while the account shows zero credit.",
        "Could you trace incoming transaction {tx}? It seems to have vanished after confirmation.",
        "A payment to my assigned address completed, but the available balance never updated.",
        "My {asset} top-up is missng even though the chain marked it final.",
        "The sender completed a {network} transfer and I cannot use the funds yet.",
        "I can see transaction {tx} on-chain, not in my funding account.",
        "An incoming {asset} payment arrived at the correct address but was not posted.",
        "Explorer status is successful for {tx}; please reconcile the absent account credit.",
    ],
    "withdrawal_delay": [
        "My {asset} withdrawal has remained processing for three hours.",
        "The approved withdrawal has not been broadcast to {network}.",
        "I requested a withdrawal to my wallet yesterday and there is still no transaction hash.",
        "Why has the recipient not received the outgoing {asset} transfer?",
        "The withdrawal status has been stuck under review since this morning.",
        "My withdrawl is pendng much longer than the estimate.",
        "The balance was deducted, but nothing arrived at the destination wallet.",
        "Can support release my queued {network} payout?",
        "An outgoing transfer passed security review and then stopped moving.",
        "I need an update on a delayed cash-out with no blockchain record.",
    ],
    "api_key_permission": [
        "My bot can read balances but cannot place orders with this API key.",
        "How can I restrict these credentials to read-only access?",
        "The endpoint returns permission denied although trading is enabled.",
        "I need trade scope without any ability to move funds.",
        "Where can I remove withdrawal permission from an existing key?",
        "API acces says invalid permision when the strategy submits an order.",
        "Can one key read positions while another key executes trades?",
        "The credentials authenticate successfully, but every order request is rejected.",
        "Please explain the read, trade, and withdraw scopes for API credentials.",
        "I want to rotate my key and preserve only the minimum required privileges.",
    ],
    "order_not_filled": [
        "Price crossed my limit, but order {order} is still open.",
        "My {asset} buy received no execution despite visible liquidity.",
        "The conditional instruction triggered and remained unfilled.",
        "Only a small part executed; the rest of order {order} is waiting.",
        "The order book traded through my price without matching me.",
        "My sell ordder got zero fills and is stuck as New.",
        "Why did my take-profit activate without closing the position?",
        "Order {order} has sufficient margin and still has no trade record.",
        "A market move reached my requested level, yet nothing executed.",
        "My {asset} instruction is active but has not matched any counterparty.",
    ],
    "kyc_verification": [
        "My identity review has been pending since yesterday.",
        "The document check keeps rejecting a clear passport photo.",
        "I cannot finish level 2 because the selfie step loops.",
        "Which proof of address is accepted for advanced verification?",
        "The form says my document is already linked to another profile.",
        "KYC verificaton fails after I submit the front and back images.",
        "My legal name is displayed incorrectly during the identity check.",
        "Can I retry verification after replacing an expired ID?",
        "The face scan completes, then the application returns to pending.",
        "I need help understanding why the compliance review was declined.",
    ],
    "account_security": [
        "I received a login alert from a device I do not recognize.",
        "Suspicious trades appeared after I opened a phishing message.",
        "Please revoke every session because my credentials may be stolen.",
        "I lost my phone and cannot access the authenticator for 2FA.",
        "Someone changed the email on my profile without permission.",
        "My acount is loked after several login attempts I did not make.",
        "A password reset arrived that I never requested.",
        "I can no longer sign in and think another person took control.",
        "How do I freeze access while support investigates an unknown login?",
        "My security settings changed overnight and I need a safe 2FA reset.",
    ],
    "funding_fee_question": [
        "Why was a funding charge taken from my {asset} perpetual position?",
        "How is the payment calculated when the funding rate is positive?",
        "When does the next settlement occur for perpetual contracts?",
        "I closed before the timestamp but still see a funding debit.",
        "Where can I find the history behind yesterday's funding payment?",
        "The fundng fee is larger than the rate shown before settlement.",
        "Does a short receive or pay when the predicted rate is above zero?",
        "Is the periodic charge deducted from margin or available balance?",
        "Please explain why the estimated rate changed near the interval boundary.",
        "I need a breakdown of the fee applied to my {asset} perp position.",
    ],
    "network_selection": [
        "Should I use ERC20 or TRC20 to send {asset} to this address?",
        "The sending wallet offers {network}, but the exchange shows another chain.",
        "I selected the wrong network and need to know whether recovery is possible.",
        "Does this destination require a memo or tag as well as the address?",
        "Can a BEP20 transfer arrive at an ERC20 deposit address?",
        "Which chain is compatible with this {asset} wallet?",
        "I am confusd between Arbitrum, Optimism, and Ethereum for this transfer.",
        "The app marks {network} unsupported even though my wallet offers it.",
        "Do the withdrawal and receiving networks need to match exactly?",
        "I want the lowest-fee route without sending assets to an incompatible chain.",
    ],
}

TRAIN_STYLES = [
    "{message}",
    "Hello, could you please help? {message}",
    "URGENT: {message} I need this resolved as soon as possible.",
    "I checked the app and explorer twice before contacting support. {message} I can provide more details if needed.",
]

# Held-out wording is curated separately so no train/test text can be identical.
TEST_TEXTS = {
    "deposit_not_credited": [
        "Thirty confirmations later, my BTC balance is still zero. TxID {tx}.",
        "A completed BEP20 payment never landed in my funding wallet.",
        "Please locate incoming USDT transaction {tx}; the credit is absent.",
        "The sender's wallet shows success, but I have no usable funds.",
        "My SOL arrived at the assigned address and disappeared from view.",
        "Chain finality was reached hours ago without an account update.",
        "Why is the completed transfer missing from my transaction history?",
        "The explorer confirms {tx}, while the exchange has not posted it.",
        "Money came in over Arbitrum but the available amount did not change.",
        "I recieved the on-chain confirmation, not the expected wallet credit.",
    ],
    "withdrawal_delay": [
        "My outgoing XRP transfer has shown processing all morning.",
        "No blockchain transaction was created for yesterday's payout.",
        "The recipient still has not received my approved USDC cash-out.",
        "A transfer to my external wallet is frozen in review.",
        "My balance decreased, yet the destination has nothing.",
        "How much longer will this queued BTC payment take?",
        "The security check passed but the funds were never sent.",
        "I have no hash for a withdrawal requested six hours ago.",
        "Please check the delayed transfer to my TRC20 wallet.",
        "Cashout says procesing forever; can someone investigate?",
    ],
    "api_key_permission": [
        "My trading bot reports that the key lacks order permission.",
        "I only want read access on these credentials.",
        "Where do I disable permission to transfer funds?",
        "Authentication works, but the order endpoint rejects the scope.",
        "Can I allow positions and deny all trading actions?",
        "The new key cannot submit a limit order.",
        "What is the safest privilege set for a portfolio tracker?",
        "API error says this operation is outside the allowed access.",
        "How do I add trading rights without enabling withdrawals?",
        "My key permisions look correct but the bot is blocked.",
    ],
    "order_not_filled": [
        "The market passed my limit and {order} remains open.",
        "My ETH purchase received zero fills.",
        "A triggered conditional order did not execute.",
        "There was liquidity at my price, but the sell stayed waiting.",
        "Only ten percent matched and the remainder is still active.",
        "The candle touched my level without producing a trade.",
        "Why is my take-profit triggered but my position unchanged?",
        "Order {order} shows New after the price moved through it.",
        "My BTC instruction is sitting on the book with no match.",
        "Limit ordder didnt fill even with enough balance.",
    ],
    "kyc_verification": [
        "Level 2 review has not finished after two days.",
        "The identity check refuses my driver's license.",
        "How can I retry a declined verification application?",
        "My face scan fails at the final step.",
        "The system will not accept my current proof of address.",
        "A valid passport is reported as expired.",
        "Why does the compliance screen keep returning to pending?",
        "I need to correct my name before completing the ID check.",
        "Verification says this document belongs to another account.",
        "My identty photos upload, then the process errors out.",
    ],
    "account_security": [
        "I did not authorize a new device login; lock the account.",
        "Unknown trades appeared after I clicked a suspicious link.",
        "My credentials may be exposed, so revoke all sessions.",
        "An unfamiliar person reset my password.",
        "I lost access to 2FA after my phone was stolen.",
        "The email address on my profile changed overnight.",
        "Please freeze everything while an intrusion is investigated.",
        "A login code arrived when I was not trying to sign in.",
        "I am locked out and security settings are different.",
        "Someone may be inside my acount right now.",
    ],
    "funding_fee_question": [
        "Can you explain the funding debit on my BTC perp?",
        "At what time is the next perpetual settlement?",
        "How does a positive rate affect a short position?",
        "I want a breakdown of yesterday's periodic payment.",
        "Why did margin decrease while I held the contract?",
        "Does closing one minute early avoid the funding charge?",
        "The amount paid differs from the predicted rate I saw.",
        "Who receives the fee when perpetuals trade above spot?",
        "Is this charge based on position value or collateral?",
        "I dont understand the eight-hour perp adjustment.",
    ],
    "network_selection": [
        "Should I use TRC20 or ERC20 to move my USDT?",
        "Are Arbitrum transfers compatible with this address?",
        "I accidentally chose BEP20 instead of Ethereum.",
        "Which chain must the receiving wallet support?",
        "Does XRP require a destination tag for this account?",
        "My wallet offers Solana but the deposit page does not.",
        "Can an Optimism address receive tokens sent over ERC20?",
        "What happens when the source and destination chains differ?",
        "I need help choosing a supported low-fee route.",
        "Wrong netwrk selected—are the coins recoverable?",
    ],
}


def render(template: str, split: str, intent_index: int, example_index: int) -> str:
    asset = ASSETS[(intent_index + example_index) % len(ASSETS)]
    network = NETWORKS[(intent_index * 2 + example_index) % len(NETWORKS)]
    return template.format(
        asset=asset,
        network=network,
        tx=f"{split}tx{intent_index}{example_index:03d}a9f",
        order=f"{split.upper()}-ORD-{intent_index}{example_index:04d}",
    )


def extract_entities(text: str) -> dict[str, str]:
    entities: dict[str, str] = {}
    for asset in ASSETS:
        if asset in text:
            entities["asset"] = asset
            break
    for network in NETWORKS:
        if network in text:
            entities["network"] = network
            break
    for token in text.replace(".", "").replace(",", "").split():
        if token.startswith(("traintx", "testtx")):
            entities["tx_id"] = token
        if token.startswith(("TRAIN-ORD-", "TEST-ORD-")):
            entities["order_id"] = token
    return entities


def make_train_records() -> list[dict]:
    records = []
    for intent_index, (intent, scenarios) in enumerate(TRAIN_SCENARIOS.items()):
        for scenario_index, scenario in enumerate(scenarios):
            for style_index, style in enumerate(TRAIN_STYLES):
                index = scenario_index * len(TRAIN_STYLES) + style_index
                message = render(scenario, "train", intent_index, index)
                text = style.format(message=message)
                records.append({"text": text, "intent": intent, "entities": extract_entities(text)})
    return records


def make_test_records() -> list[dict]:
    records = []
    for intent_index, (intent, templates) in enumerate(TEST_TEXTS.items()):
        for index, template in enumerate(templates):
            text = render(template, "test", intent_index, index)
            records.append({"text": text, "intent": intent, "entities": extract_entities(text)})
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    train = make_train_records()
    test = make_test_records()
    write_jsonl(ROOT / "data" / "train.jsonl", train)
    write_jsonl(ROOT / "data" / "test.jsonl", test)
    print(f"Wrote {len(train)} training and {len(test)} test examples")

"""Generate the fixed synthetic train/test corpus used by this project."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TRAIN_TEXTS = {
    "deposit_not_credited": [
        "My {asset} deposit on {network} has not arrived. TxID is {tx}.",
        "I sent {asset} through {network}, but the balance is still missing. Transaction ID: {tx}",
        "Deposit of {asset} is confirmed on-chain but not credited to my account, tx hash {tx}.",
        "Why is my incoming {asset} transfer via {network} not showing? TxID: {tx}",
        "The blockchain says complete, yet my {asset} deposit remains absent. Transaction {tx}",
        "Can you locate my uncredited {asset} deposit? It used {network}; tx id {tx}.",
        "My wallet transfer reached the exchange but my {asset} balance did not update. TxID {tx}",
        "A {asset} deposit has enough confirmations and is still not credited on {network}. Tx hash: {tx}",
        "Incoming {asset} payment missing after confirmation, transaction id {tx}.",
        "I deposited {asset} yesterday using {network} and cannot see the funds. TxID={tx}",
        "The deposit page does not list my {asset} transfer. Here is the transaction hash: {tx}",
        "Please check a completed {network} deposit of {asset} that never appeared, TxID #{tx}.",
    ],
    "withdrawal_delay": [
        "My {asset} withdrawal has been pending for hours on {network}.",
        "Why has my {asset} withdrawal not been sent yet?",
        "The withdrawal status is processing since yesterday.",
        "I requested a {asset} payout but it is still under review.",
        "My outgoing transfer on {network} is delayed and has no tx hash.",
        "How long does a pending {asset} withdrawal usually take?",
        "The app says withdrawal processing and the funds have not reached my wallet.",
        "Please investigate my stuck {asset} withdrawal.",
        "My withdrawal was approved but has not been broadcast to {network}.",
        "A {asset} cash-out is frozen at pending status.",
        "I have waited six hours for my withdrawal to complete.",
        "The recipient still has not received my exchange withdrawal.",
    ],
    "api_key_permission": [
        "How do I make my API key read-only?",
        "My API key has trade permission but orders are rejected.",
        "Can I enable withdraw permission for this API key?",
        "The API says permission denied when I place an order.",
        "I need an API key with read-only and trade permission.",
        "Where can I change API key access settings?",
        "My bot cannot trade even though trade permission is enabled.",
        "Does this API key support withdrawal permission?",
        "I want to remove withdraw access from my API credentials.",
        "The endpoint returns an insufficient API permissions error.",
        "How can I restrict my API key to read-only access?",
        "Please explain the read-only, trade, and withdraw API scopes.",
    ],
    "order_not_filled": [
        "My {asset} limit order has not filled. Order ID: {order}",
        "Why is my buy order still open even after price crossed it?",
        "The market touched my limit price but order {order} did not execute.",
        "My {asset} sell order remains unfilled.",
        "Only part of my order was filled; order id {order}.",
        "I placed a limit order and it is stuck in New status.",
        "Can you check why order #{order} received no fill?",
        "My take-profit order did not execute at the displayed price.",
        "There is no trade fill for my open {asset} order.",
        "Order ID={order} was skipped while the market moved through my price.",
        "Why did my conditional order trigger but not fill?",
        "The order book shows liquidity but my order is still waiting.",
    ],
    "kyc_verification": [
        "My KYC verification level 1 is still pending.",
        "Why was my identity verification rejected?",
        "I cannot complete KYC level 2 with my passport.",
        "The verification selfie step keeps failing.",
        "How long does advanced KYC review take?",
        "My proof of address was not accepted for verification.",
        "I need help upgrading to verification level 2.",
        "The KYC page says my document is already in use.",
        "Can I redo basic KYC after a failed attempt?",
        "Identity review is pending for more than a day.",
        "Which documents are allowed for KYC level 1?",
        "My legal name is wrong on the verification form.",
    ],
    "account_security": [
        "I see an unknown login and think my account was compromised.",
        "Someone changed my password without permission.",
        "Please freeze my account because I was hacked.",
        "I received a login alert from a device I do not recognize.",
        "My email was changed and I cannot access the account.",
        "How do I secure my account after a phishing message?",
        "There are trades on my account that I did not make.",
        "I lost my phone and need to disable account access.",
        "An attacker may have obtained my login credentials.",
        "Please reset 2FA after suspicious account activity.",
        "I was unexpectedly logged out and my password no longer works.",
        "Can you revoke all active sessions on my account?",
    ],
    "funding_fee_question": [
        "Why was I charged a funding fee on my {asset} perpetual position?",
        "How is the perpetual funding rate calculated?",
        "When is the next funding payment for {asset} contracts?",
        "I received a negative funding payment and do not understand it.",
        "Where can I view my funding fee history?",
        "Does a closed perpetual position pay funding fees?",
        "The funding charge is larger than I expected.",
        "Who pays funding when the rate is positive?",
        "Is funding deducted from available balance or position margin?",
        "Explain the eight-hour funding interval for perpetual futures.",
        "Why did the predicted funding rate change before settlement?",
        "Do spot orders have funding fees like perpetual contracts?",
    ],
    "network_selection": [
        "Which network should I choose to deposit {asset}, ERC20 or TRC20?",
        "Can I send {asset} from {network} to an ERC20 address?",
        "I selected the wrong network for my transfer.",
        "Is {network} supported for {asset} deposits?",
        "What is the difference between BEP20 and ERC20 withdrawal networks?",
        "The wallet asks me to select a chain for {asset}.",
        "Can I use Arbitrum for this deposit address?",
        "Should I pick Optimism or Ethereum network for lower fees?",
        "Does a Solana address accept {asset} sent over ERC20?",
        "I need help matching the sending and receiving networks.",
        "Which blockchain is compatible with this {asset} address?",
        "Will funds be lost if the deposit network does not match?",
    ],
}

TEST_TEXTS = {
    "deposit_not_credited": [
        "My {asset} transfer has 30 confirmations but exchange balance is zero. TxID: {tx}",
        "Confirmed {network} deposit never landed; transaction hash {tx}.",
        "Could support trace an incoming {asset} payment? tx id={tx}",
        "Funds were sent to my deposit address, but no credit appeared. Transaction ID {tx}",
    ],
    "withdrawal_delay": [
        "My outgoing {asset} transfer has shown processing all morning.",
        "Withdrawal is pending and no blockchain transaction was created.",
        "Why has the recipient not received my approved payout?",
        "Please help with a cash-out stuck in review.",
    ],
    "api_key_permission": [
        "My trading bot reports that the key lacks trade permission.",
        "I only want read-only access on these API credentials.",
        "Where do I disable withdraw permission?",
        "API request failed due to an access scope error.",
    ],
    "order_not_filled": [
        "Price passed my limit, but order ID {order} remains open.",
        "My {asset} buy received zero fills.",
        "Why was conditional order #{order} triggered without execution?",
        "There was liquidity, yet my sell order stayed unfilled.",
    ],
    "kyc_verification": [
        "Verification level 2 review has not finished.",
        "The identity check refuses my driver's license.",
        "How can I retry a rejected KYC application?",
        "My face scan fails during advanced verification.",
    ],
    "account_security": [
        "I did not authorize a new device login; lock the account.",
        "Suspicious trades appeared after I clicked a phishing link.",
        "My credentials may be stolen and I need all sessions revoked.",
        "An unknown person reset my account password.",
    ],
    "funding_fee_question": [
        "Can you explain the funding debit on my {asset} perp?",
        "At what time is the next perpetual funding settlement?",
        "How does a positive funding rate affect a short position?",
        "I want a breakdown of yesterday's funding payment.",
    ],
    "network_selection": [
        "Should I use TRC20 or ERC20 to move my {asset}?",
        "Are Arbitrum deposits compatible with this address?",
        "I accidentally chose {network} instead of Ethereum.",
        "Which chain must the receiving wallet support?",
    ],
}

ASSETS = ["BTC", "ETH", "USDT", "USDC", "XRP", "SOL"]
NETWORKS = ["ERC20", "TRC20", "BEP20", "Arbitrum", "Optimism", "Solana"]


def make_records(groups: dict[str, list[str]], split: str) -> list[dict]:
    records = []
    for intent_index, (intent, templates) in enumerate(groups.items()):
        for example_index, template in enumerate(templates):
            index = intent_index * len(templates) + example_index
            asset = ASSETS[index % len(ASSETS)]
            network = NETWORKS[(index + 1) % len(NETWORKS)]
            tx = f"{split}tx{intent_index}{example_index:02d}a9f"
            order = f"{split.upper()}-ORD-{intent_index}{example_index:03d}"
            text = template.format(asset=asset, network=network, tx=tx, order=order)
            entities = {}
            if asset in text:
                entities["asset"] = asset
            mentioned_networks = [
                (text.index(candidate), candidate)
                for candidate in NETWORKS
                if candidate in text
            ]
            if mentioned_networks:
                entities["network"] = min(mentioned_networks)[1]
            if tx in text:
                entities["tx_id"] = tx
            if order in text:
                entities["order_id"] = order
            records.append({"text": text, "intent": intent, "entities": entities})
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    train = make_records(TRAIN_TEXTS, "train")
    test = make_records(TEST_TEXTS, "test")
    write_jsonl(ROOT / "data" / "train.jsonl", train)
    write_jsonl(ROOT / "data" / "test.jsonl", test)
    print(f"Wrote {len(train)} training and {len(test)} test examples")

"""Text normalization shared by training and inference."""

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize user text while preserving tokens useful to support triage."""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower().strip()
    text = re.sub(r"https?://\S+", " URL ", text)
    text = re.sub(r"\b(?:tx(?:id)?|transaction)[\s:#-]*[a-z0-9_-]+", " TX_REFERENCE ", text)
    text = re.sub(r"\b(?:order(?:\s*id)?)[\s:#-]*[a-z0-9_-]+", " ORDER_REFERENCE ", text)
    text = re.sub(r"[^a-z0-9_+.-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


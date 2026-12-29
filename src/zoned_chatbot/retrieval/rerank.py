from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..config import RERANK_MODEL

MAX_TOKENS = 1536  # question + context + an 800-token chunk, with room to spare
BATCH = 8


@lru_cache(maxsize=1)
def _model():
    """Loaded on first use. The first ever run downloads the weights."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
    return tokenizer, model.to(device).eval(), device


def score(question: str, passages: list[str]) -> list[float]:
    """Relevance of each passage to the question, from 0 to 1. Higher is better."""
    tokenizer, model, device = _model()
    out: list[float] = []

    with torch.inference_mode():
        for i in range(0, len(passages), BATCH):
            batch = passages[i : i + BATCH]
            inputs = tokenizer(
                [question] * len(batch),
                batch,
                padding=True,
                truncation="only_second",
                max_length=MAX_TOKENS,
                return_tensors="pt",
            ).to(device)
            logits = model(**inputs).logits.view(-1).float()
            out.extend(torch.sigmoid(logits).tolist())

    return out

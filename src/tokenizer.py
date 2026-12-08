"""Word-level tokenizer with the paper's 6000 + 2 vocabulary."""
from __future__ import annotations

import re
from collections import Counter

PAD, UNK, CLS, SEP = 0, 1, 6000, 6001
BASE_VOCAB = 6000
MAX_LEN = 64
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def build_vocab(texts: list[str], base: int = BASE_VOCAB) -> dict[str, int]:
    c = Counter()
    for t in texts:
        c.update(tokenize(t))
    words = [w for w, _ in c.most_common(base - 2)]
    vocab = {w: i + 2 for i, w in enumerate(words)}
    vocab["<cls>"] = CLS
    vocab["<sep>"] = SEP
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    ids = [CLS] + [vocab.get(w, UNK) for w in tokenize(text)][: max_len - 2] + [SEP]
    return ids + [PAD] * (max_len - len(ids))

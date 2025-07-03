"""Fast local n-gram vectorization for semantic cache similarity."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

_WORD_RE = re.compile(r"[a-z0-9]+")


def embed_prompt(text: str, dims: int = 128) -> list[float]:
    vec = [0.0] * dims
    words = _WORD_RE.findall(text.lower())
    feats = list(words) + [w[i : i + 3] for w in words if len(w) >= 3 for i in range(len(w) - 2)]
    for feat in feats:
        h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest(), "little")
        vec[h % dims] += 1.0 if ((h >> 8) & 1) == 0 else -1.0
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if na and nb else 0.0

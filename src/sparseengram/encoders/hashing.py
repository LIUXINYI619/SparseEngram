"""Deterministic offline encoder based on signed feature hashing.

It needs no network access or model weights, which makes it suitable for
tests, smoke runs and address diagnostics. Features are word unigrams, word
bigrams and character trigrams; CJK characters are treated as words.
"""

import math
from collections import Counter
from hashlib import blake2b
from typing import Any, Dict, List

import numpy as np

from ..utils.text import normalize_text, tokenize
from .base import BaseEncoder


def _features(text: str) -> Counter:
    tokens = tokenize(text)
    features = Counter(f"w:{token}" for token in tokens)
    features.update(f"b:{left} {right}" for left, right in zip(tokens, tokens[1:]))
    compact = f" {normalize_text(text)} "
    features.update(f"c:{compact[i:i + 3]}" for i in range(len(compact) - 2))
    return features


class HashingEncoder(BaseEncoder):
    def __init__(self, dim: int = 1024) -> None:
        if dim < 8:
            raise ValueError("HashingEncoder dimension must be at least 8.")
        self.dim = dim

    @staticmethod
    def identity_for(dim: int) -> Dict[str, Any]:
        return {"provider": "hashing", "dim": dim, "features": "w1+w2+c3/v1"}

    def identity(self) -> Dict[str, Any]:
        return self.identity_for(self.dim)

    def runtime_info(self) -> Dict[str, Any]:
        return {"device": "cpu", "dtype": "float32", "dim": self.dim}

    def _encode(self, texts: List[str], purpose: str) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, count in _features(text).items():
                digest = int.from_bytes(
                    blake2b(feature.encode("utf-8"), digest_size=8).digest(), "little"
                )
                index = digest % self.dim
                sign = 1.0 if (digest >> 63) & 1 else -1.0
                weight = 1.0 + math.log(count)
                if feature.startswith("c:"):
                    weight *= 0.5
                matrix[row, index] += sign * weight
        return matrix

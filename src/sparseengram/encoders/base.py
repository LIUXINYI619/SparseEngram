"""Semantic encoder Enc(.).

The encoder must remain unchanged while an address index is in use (Section
3.4); ``identity()`` is written into the memory manifest so that a change is
detected rather than silently mixing vector spaces.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Sequence

import numpy as np


class BaseEncoder(ABC):
    def encode(self, texts: Sequence[str], purpose: str = "document") -> np.ndarray:
        """Return L2-normalised float32 vectors, one row per text.

        ``purpose`` is ``"document"`` for stored engrams and passages and
        ``"query"`` for questions and clues; encoders with asymmetric
        instructions may treat them differently.
        """
        if isinstance(texts, str):
            texts = [texts]
        texts = [text if isinstance(text, str) else str(text) for text in texts]
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = np.asarray(self._encode(list(texts), purpose), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError(
                f"{type(self).__name__} returned shape {vectors.shape} for {len(texts)} texts."
            )
        if not np.isfinite(vectors).all():
            raise ValueError(f"{type(self).__name__} returned non-finite values.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)

    @abstractmethod
    def _encode(self, texts: List[str], purpose: str) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def identity(self) -> Dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        """Release client resources; a no-op by default."""

from typing import Any, Dict, List, Optional

import numpy as np

from ..config import EngramConfig
from ..llm.openai_llm import resolve_api_key
from .base import BaseEncoder


class OpenAIEncoder(BaseEncoder):
    """OpenAI-compatible embedding endpoint."""

    def __init__(self, config: EngramConfig, model_name: Optional[str] = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAIEncoder requires the 'openai' package: pip install openai"
            ) from exc
        self.model = model_name or config.encoder_name
        self.base_url = config.encoder_base_url
        self.batch_size = config.encoder_batch_size
        self.client = OpenAI(
            api_key=resolve_api_key(self.base_url, config.encoder_api_key_env),
            base_url=self.base_url,
            max_retries=config.max_retry_attempts,
            timeout=config.llm_request_timeout,
        )

    @staticmethod
    def identity_for(model: str, base_url: Optional[str]) -> Dict[str, Any]:
        return {"provider": "openai", "model": model, "base_url": base_url}

    def identity(self) -> Dict[str, Any]:
        return self.identity_for(self.model, self.base_url)

    def runtime_info(self) -> Dict[str, Any]:
        return {
            "device": "remote",
            "endpoint": self.base_url or "https://api.openai.com/v1",
            "batch_size": self.batch_size,
        }

    def _encode(self, texts: List[str], purpose: str) -> np.ndarray:
        rows = []
        for start in range(0, len(texts), self.batch_size):
            batch = [
                text.replace("\n", " ") or " "
                for text in texts[start : start + self.batch_size]
            ]
            response = self.client.embeddings.create(
                input=batch, model=self.model, encoding_format="float"
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in ordered] != list(range(len(batch))):
                raise ValueError("Embedding response indices do not match the request.")
            rows.extend(item.embedding for item in ordered)
        return np.asarray(rows, dtype=np.float32)

    def close(self) -> None:
        self.client.close()

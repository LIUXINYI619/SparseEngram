"""Local encoder loaded with sentence-transformers (``pip install sentence-transformers``).

Accepts a Hugging Face repository id or a local model directory, and exposes
device, precision, maximum input length, revision, cache folder,
local-files-only and trust-remote-code options.
"""

import time
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseEncoder
from .local_runtime import dtype_name, resolve_device, resolve_dtype, supported_kwargs


class SentenceTransformerEncoder(BaseEncoder):
    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        device: str = "auto",
        precision: str = "auto",
        max_length: Optional[int] = None,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        query_instruction: Optional[str] = None,
        model=None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.precision = precision
        self.max_length = max_length
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        self.query_instruction = query_instruction
        self.load_seconds = 0.0
        self.resolved_device = None
        self.resolved_dtype = None
        self.model = model if model is not None else self._load()

    @staticmethod
    def identity_for(
        model_name: str,
        revision: Optional[str],
        query_instruction: Optional[str],
        max_length: Optional[int],
    ) -> Dict[str, Any]:
        return {
            "provider": "sentence-transformers",
            "model": model_name,
            "revision": revision,
            "query_instruction": query_instruction,
            "max_length": max_length,
        }

    def identity(self) -> Dict[str, Any]:
        return self.identity_for(
            self.model_name, self.revision, self.query_instruction, self.max_length
        )

    def _load(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "The sentence-transformers encoder requires: pip install sentence-transformers"
            ) from exc
        started = time.perf_counter()
        self.resolved_device = resolve_device(self.device)
        dtype = (
            None
            if self.precision == "auto"
            else resolve_dtype(self.precision, self.resolved_device)
        )
        kwargs = supported_kwargs(
            SentenceTransformer.__init__,
            device=self.resolved_device,
            revision=self.revision,
            cache_folder=self.cache_dir,
            local_files_only=self.local_files_only or None,
            trust_remote_code=self.trust_remote_code or None,
            model_kwargs={"torch_dtype": dtype} if dtype is not None else None,
        )
        model = SentenceTransformer(self.model_name, **kwargs)
        if dtype is not None and "model_kwargs" not in kwargs:
            model = model.to(dtype)
        if self.max_length:
            model.max_seq_length = self.max_length
        self.resolved_dtype = dtype_name(dtype) or dtype_name(
            getattr(next(model.parameters(), None), "dtype", None)
        )
        self.load_seconds = time.perf_counter() - started
        return model

    def runtime_info(self) -> Dict[str, Any]:
        # sentence-transformers 5.x renamed the method; older versions only have the long name.
        getter = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension", lambda: None
        )
        dimension = getter()
        return {
            "device": self.resolved_device,
            "dtype": self.resolved_dtype,
            "dim": dimension,
            "max_length": getattr(self.model, "max_seq_length", self.max_length),
            "batch_size": self.batch_size,
            "load_seconds": round(self.load_seconds, 2),
        }

    def _encode(self, texts: List[str], purpose: str) -> np.ndarray:
        if purpose == "query" and self.query_instruction:
            texts = [f"{self.query_instruction} {text}" for text in texts]
        return np.asarray(
            self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

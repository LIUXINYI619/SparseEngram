"""NV-Embed-v2 adapter (``nvidia/NV-Embed-v2`` or a local copy of it).

The model ships custom code that is loaded through ``transformers.AutoModel``
with ``trust_remote_code=True``. Following the model card, questions are
encoded with an ``"Instruct: ...\\nQuery: "`` prefix and documents without one;
the base encoder L2-normalises the output.

Memory: the model has about 7.9B parameters, so float16 weights alone take
about 15.7 GB. On a 16 GB GPU, ``device='auto'`` places the layers with
``device_map='auto'`` (requires ``accelerate``) and lets the remainder spill to
CPU memory. Start with a small batch size and measure.

Tested model code expects ``transformers`` 4.42-4.45 (the version HippoRAG pins).
"""

import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseEncoder
from .local_runtime import (
    dtype_name,
    free_gpu_memory_gib,
    resolve_device,
    resolve_dtype,
    to_numpy,
)

DEFAULT_NV_QUERY_INSTRUCTION = (
    "Given a question, retrieve passages and facts that answer the question"
)
DEFAULT_NV_MAX_LENGTH = 1024
GPU_HEADROOM_GB = 2.0  # activations of one batch plus the CUDA context


def nv_query_prefix(instruction: str) -> str:
    return f"Instruct: {instruction}\nQuery: "


class NVEmbedEncoder(BaseEncoder):
    def __init__(
        self,
        model_name: str = "nvidia/NV-Embed-v2",
        batch_size: int = 4,
        device: str = "auto",
        precision: str = "auto",
        max_length: Optional[int] = None,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        query_instruction: Optional[str] = None,
        gpu_memory_gb: Optional[float] = None,
        model=None,
    ) -> None:
        """``gpu_memory_gb`` caps the weights placed on the GPU with ``device='auto'``;
        the rest stays in CPU memory and is streamed to the GPU per batch."""
        self.gpu_memory_gb = gpu_memory_gb
        self.gpu_budget_gb: Optional[float] = None
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.precision = precision
        self.max_length = max_length or DEFAULT_NV_MAX_LENGTH
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.query_instruction = query_instruction or DEFAULT_NV_QUERY_INSTRUCTION
        self.load_seconds = 0.0
        self.placement = None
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
            "provider": "nvembed",
            "model": model_name,
            "revision": revision,
            "query_instruction": query_instruction or DEFAULT_NV_QUERY_INSTRUCTION,
            "max_length": max_length or DEFAULT_NV_MAX_LENGTH,
        }

    def identity(self) -> Dict[str, Any]:
        return self.identity_for(
            self.model_name, self.revision, self.query_instruction, self.max_length
        )

    def _load(self):
        try:
            import torch
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "The NV-Embed-v2 encoder requires: pip install torch 'transformers>=4.42,<4.46' einops accelerate"
            ) from exc
        started = time.perf_counter()
        device = resolve_device(self.device)
        dtype = resolve_dtype(
            self.precision, device, default_gpu="float16", default_cpu="bfloat16"
        )
        kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": dtype,
            "local_files_only": self.local_files_only,
        }
        if self.revision:
            kwargs["revision"] = self.revision
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir
        use_device_map = (
            self.device == "auto" and device == "cuda" and self._accelerate_available()
        )
        if use_device_map:
            # Size the GPU share from memory that is free right now: other programs
            # (desktop, browser, overlays) also use the card, and on Windows an
            # oversubscribed card silently spills into shared system memory, which is
            # far slower than an explicit CPU placement.
            budget = free_gpu_memory_gib(0) - GPU_HEADROOM_GB
            if self.gpu_memory_gb is not None:
                budget = min(budget, float(self.gpu_memory_gb))
            self.gpu_budget_gb = round(max(1.0, budget), 1)
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {0: f"{self.gpu_budget_gb}GiB", "cpu": "48GiB"}
        model = AutoModel.from_pretrained(self.model_name, **kwargs)
        if not use_device_map:
            model = model.to(device)
        model.eval()
        if use_device_map:
            placement = Counter(
                str(value) for value in getattr(model, "hf_device_map", {}).values()
            )
            self.placement = f"GPU {placement.get('0', 0)} 块 / CPU {placement.get('cpu', 0)} 块（GPU 权重上限 {self.gpu_budget_gb} GiB）"
        else:
            self.placement = device
        self.resolved_dtype = dtype_name(dtype)
        self.load_seconds = time.perf_counter() - started
        return model

    @staticmethod
    def _accelerate_available() -> bool:
        try:
            import accelerate  # noqa: F401
        except ImportError:
            return False
        return True

    def runtime_info(self) -> Dict[str, Any]:
        config = getattr(self.model, "config", None)
        return {
            "device": self.placement,
            "dtype": self.resolved_dtype,
            "dim": getattr(config, "hidden_size", None),
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "load_seconds": round(self.load_seconds, 2),
        }

    def _encode(self, texts: List[str], purpose: str) -> np.ndarray:
        instruction = (
            nv_query_prefix(self.query_instruction) if purpose == "query" else ""
        )
        rows = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            rows.append(
                to_numpy(
                    self.model.encode(
                        batch, instruction=instruction, max_length=self.max_length
                    )
                )
            )
        return np.concatenate(rows, axis=0)

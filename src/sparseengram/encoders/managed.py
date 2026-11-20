"""An encoder whose identity is known before its model is loaded.

Local models can take minutes to load. ``ManagedEncoder`` reports the identity
of the configured encoder immediately, so stored memory can be opened and
inspected while the model is still loading; encoding waits for ``load()``.
Calls are serialised with a lock because one model instance is shared by the
reader and writer threads of the application.
"""

import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .base import BaseEncoder


class EncoderNotReady(RuntimeError):
    """The configured encoder has not been loaded (or failed to load)."""


class ManagedEncoder(BaseEncoder):
    def __init__(
        self, config, factory: Optional[Callable[[Any], BaseEncoder]] = None
    ) -> None:
        from . import build_encoder, encoder_identity, resolve_encoder_provider

        self.config = config
        self.provider = resolve_encoder_provider(config)
        self._identity = encoder_identity(config)
        self._factory = factory or build_encoder
        self._encoder: Optional[BaseEncoder] = None
        self._lock = threading.RLock()
        self.state = "not_loaded"
        self.error: Optional[str] = None
        self.info: Dict[str, Any] = {}

    def identity(self) -> Dict[str, Any]:
        return self._identity

    @property
    def loaded(self) -> bool:
        return self._encoder is not None

    def load(self) -> Dict[str, Any]:
        """Load the model and probe it once; returns runtime information."""
        with self._lock:
            if self._encoder is not None:
                return self.info
            self.state, self.error = "loading", None
            started = time.perf_counter()
            try:
                encoder = self._factory(self.config)
                probe = encoder.encode(
                    ["SparseEngram encoder probe"], purpose="document"
                )
            except Exception as exc:
                self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
                raise
            info = dict(getattr(encoder, "runtime_info", lambda: {})())
            info["dim"] = int(probe.shape[1])
            info["load_seconds"] = round(time.perf_counter() - started, 2)
            self._encoder, self.info, self.state = encoder, info, "ready"
            return info

    def status(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "error": self.error,
            "provider": self.provider,
            "identity": self._identity,
            "info": self.info,
        }

    def _encode(self, texts: List[str], purpose: str) -> np.ndarray:
        with self._lock:
            if self._encoder is None:
                detail = f": {self.error}" if self.error else ""
                raise EncoderNotReady(
                    f"The semantic encoder is not loaded ({self.state}){detail}"
                )
            return self._encoder._encode(texts, purpose)

    def close(self) -> None:
        with self._lock:
            if self._encoder is not None:
                self._encoder.close()
            self._encoder = None
            self.state = "not_loaded"

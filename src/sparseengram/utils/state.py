"""Memory manifest: binds persisted memory to the components that produced it.

The paper requires the semantic encoder and the sparsification mapping to stay
unchanged while an address index is in use (Section 3.4) and every staged
experiment to hold its address configuration fixed (Section 6.2). The manifest
records those choices; a mismatch is reported instead of silently mixing
incompatible records.
"""

from typing import Any, Dict, List

from .json_utils import atomic_write_json, read_json

MANIFEST_SCHEMA = "sparseengram-memory/1"


class MemoryConsistencyError(RuntimeError):
    """Persisted memory cannot be used with the active configuration."""


def manifest_differences(stored: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    keys = sorted(set(stored) | set(current))
    return [key for key in keys if stored.get(key) != current.get(key)]


def load_manifest(path: str) -> Dict[str, Any]:
    return read_json(path, default=None)


def save_manifest(path: str, manifest: Dict[str, Any]) -> None:
    atomic_write_json(path, manifest, indent=2)

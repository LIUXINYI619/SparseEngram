"""SparseEngram: continual learning for large language models through sparse
distributed memory and contextual cue priming."""

from .ablation import ALL_VARIANTS, PRIMARY_DESIGN, apply_variant
from .config import EngramConfig
from .data_types import (
    Chunk,
    ContextualCues,
    IngestionReport,
    RecallResult,
    RunOutput,
    SceneEngram,
    SceneItem,
)
from .SparseEngram import SparseEngram
from .utils.state import MemoryConsistencyError

__version__ = "0.1.0"

__all__ = [
    "ALL_VARIANTS",
    "Chunk",
    "ContextualCues",
    "EngramConfig",
    "IngestionReport",
    "MemoryConsistencyError",
    "PRIMARY_DESIGN",
    "RecallResult",
    "RunOutput",
    "SceneEngram",
    "SceneItem",
    "SparseEngram",
    "apply_variant",
]

"""Semantic encoders Enc(.) and their selection.

Provider resolution (when ``encoder_provider`` is not set):

* ``hashing...``                                  -> offline hashing encoder
* an endpoint in ``encoder_base_url``             -> OpenAI-compatible embeddings
* names containing ``NV-Embed``                   -> NV-Embed-v2 adapter
* a local directory                               -> NV-Embed-v2 if its config names NVEmbedModel,
                                                     otherwise sentence-transformers
* ``Transformers/``, ``st/`` prefixes or a Hugging Face id ``org/name`` -> sentence-transformers
* anything else (``text-embedding-3-small`` ...)  -> OpenAI-compatible embeddings
"""

import json
import os
from typing import Any, Dict

from ..config import EngramConfig
from .base import BaseEncoder
from .hashing import HashingEncoder
from .managed import EncoderNotReady, ManagedEncoder

_SENTENCE_TRANSFORMER_PREFIXES = ("Transformers/", "st/", "sentence-transformers:")


def strip_encoder_prefix(name: str) -> str:
    for prefix in _SENTENCE_TRANSFORMER_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _local_model_kind(path: str) -> str:
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
            architectures = json.load(handle).get("architectures") or []
    except (OSError, ValueError):
        architectures = []
    return (
        "nvembed"
        if any("NVEmbed" in str(name) for name in architectures)
        else "sentence-transformers"
    )


def resolve_encoder_provider(config: EngramConfig) -> str:
    if config.encoder_provider is not None:
        return config.encoder_provider
    name = config.encoder_name
    if name.lower().startswith("hashing"):
        return "hashing"
    if config.encoder_base_url:
        return "openai"
    if "nv-embed" in name.lower():
        return "nvembed"
    stripped = strip_encoder_prefix(name)
    if os.path.isdir(stripped):
        return _local_model_kind(stripped)
    if name.startswith(_SENTENCE_TRANSFORMER_PREFIXES):
        return "sentence-transformers"
    if "/" in name and not name.startswith("text-embedding"):
        return "sentence-transformers"
    return "openai"


def encoder_identity(config: EngramConfig) -> Dict[str, Any]:
    """The identity an encoder built from ``config`` reports, computed without loading it."""
    provider = resolve_encoder_provider(config)
    name = strip_encoder_prefix(config.encoder_name)
    if provider == "hashing":
        return HashingEncoder.identity_for(config.hashing_encoder_dim)
    if provider == "sentence-transformers":
        from .sentence_transformer import SentenceTransformerEncoder

        return SentenceTransformerEncoder.identity_for(
            name,
            config.encoder_revision,
            config.encoder_query_instruction,
            config.encoder_max_length,
        )
    if provider == "nvembed":
        from .nvembed import NVEmbedEncoder

        return NVEmbedEncoder.identity_for(
            name,
            config.encoder_revision,
            config.encoder_query_instruction,
            config.encoder_max_length,
        )
    from .openai_encoder import OpenAIEncoder

    return OpenAIEncoder.identity_for(config.encoder_name, config.encoder_base_url)


def build_encoder(config: EngramConfig) -> BaseEncoder:
    provider = resolve_encoder_provider(config)
    name = strip_encoder_prefix(config.encoder_name)
    if provider == "hashing":
        return HashingEncoder(dim=config.hashing_encoder_dim)
    if provider == "sentence-transformers":
        from .sentence_transformer import SentenceTransformerEncoder

        return SentenceTransformerEncoder(
            name,
            batch_size=config.encoder_batch_size,
            device=config.encoder_device,
            precision=config.encoder_precision,
            max_length=config.encoder_max_length,
            revision=config.encoder_revision,
            cache_dir=config.encoder_cache_dir,
            local_files_only=config.encoder_local_files_only,
            trust_remote_code=config.encoder_trust_remote_code,
            query_instruction=config.encoder_query_instruction,
        )
    if provider == "nvembed":
        from .nvembed import NVEmbedEncoder

        return NVEmbedEncoder(
            name,
            batch_size=config.encoder_batch_size,
            device=config.encoder_device,
            precision=config.encoder_precision,
            max_length=config.encoder_max_length,
            revision=config.encoder_revision,
            cache_dir=config.encoder_cache_dir,
            local_files_only=config.encoder_local_files_only,
            query_instruction=config.encoder_query_instruction,
            gpu_memory_gb=config.encoder_gpu_memory_gb,
        )
    from .openai_encoder import OpenAIEncoder

    return OpenAIEncoder(config)


__all__ = [
    "BaseEncoder",
    "EncoderNotReady",
    "HashingEncoder",
    "ManagedEncoder",
    "build_encoder",
    "encoder_identity",
    "resolve_encoder_provider",
    "strip_encoder_prefix",
]

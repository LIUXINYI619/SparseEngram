"""Studio settings: remote language model, local encoder, retrieval and memory layout.

Settings are stored in ``<data_dir>/settings.json``. An API key entered in the
browser is stored separately in ``<data_dir>/secrets.json`` on this machine and
is never sent back to the browser; an environment variable can be used instead.
"""

import os
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Dict, Optional

from ..config import ENCODER_DEVICES, ENCODER_PRECISIONS, EngramConfig
from ..utils.json_utils import atomic_write_json, read_json

ENCODER_PROVIDER_CHOICES = ("sentence-transformers", "nvembed", "hashing", "openai")

# Encoder settings that change the vector space; changing them requires re-encoding memory.
ENCODER_IDENTITY_FIELDS = (
    "provider",
    "name",
    "revision",
    "query_instruction",
    "max_length",
    "hashing_dim",
    "base_url",
)


@dataclass
class LLMSettings:
    name: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    json_mode: bool = False
    temperature: Optional[float] = 0.0
    token_param: Optional[str] = None
    timeout: float = 120.0
    max_retries: int = 3


@dataclass
class EncoderSettings:
    provider: str = "sentence-transformers"
    name: str = "BAAI/bge-m3"
    revision: Optional[str] = None
    device: str = "auto"
    precision: str = "auto"
    batch_size: int = 16
    max_length: Optional[int] = 512
    local_files_only: bool = False
    trust_remote_code: bool = False
    cache_dir: Optional[str] = None
    query_instruction: Optional[str] = None
    hashing_dim: int = 1024
    base_url: Optional[str] = None
    gpu_memory_gb: Optional[float] = None

    def identity_key(self) -> Dict[str, Any]:
        return {name: getattr(self, name) for name in ENCODER_IDENTITY_FIELDS}


@dataclass
class RetrievalSettings:
    max_recall_rounds: int = 2
    candidate_budget: int = 24
    priming_weight: float = 0.2
    cue_preparation: str = "llm"
    recognition_fallback_top_k: int = 5
    recall_top_engrams: int = 30
    evidence_token_budget: int = 2400
    max_evidence_passages: int = 8
    present_in_source_order: bool = False


@dataclass
class AddressSettings:
    address_dim: int = 1024
    address_sparsity: int = 32
    num_locations: int = 4096
    activation_radius: Optional[int] = None
    target_activations: int = 48
    address_seed: int = 7


@dataclass
class IngestionSettings:
    chunk_tokens: int = 360
    include_title: bool = True
    extraction_workers: int = 4


@dataclass
class StudioSettings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    encoder: EncoderSettings = field(default_factory=EncoderSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    address: AddressSettings = field(default_factory=AddressSettings)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)

    SECTIONS = ("llm", "encoder", "retrieval", "address", "ingestion")

    def to_dict(self) -> Dict[str, Any]:
        return {name: asdict(getattr(self, name)) for name in self.SECTIONS}

    @classmethod
    def from_dict(cls, payload: Optional[Dict[str, Any]]) -> "StudioSettings":
        settings = cls()
        for name in cls.SECTIONS:
            section = getattr(settings, name)
            values = (payload or {}).get(name) or {}
            known = {item.name for item in fields(section)}
            setattr(
                settings,
                name,
                replace(
                    section,
                    **{key: value for key, value in values.items() if key in known},
                ),
            )
        return settings

    def with_section(self, name: str, values: Dict[str, Any]) -> "StudioSettings":
        if name not in self.SECTIONS:
            raise ValueError(f"不明な設定項目です：{name!r}")
        section = getattr(self, name)
        known = {item.name for item in fields(section)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"{name} に不明な設定があります：{', '.join(sorted(unknown))}")
        return replace(self, **{name: replace(section, **values)})

    def to_engram_config(self, data_dir: str) -> EngramConfig:
        """Build the core configuration; raises ValueError for invalid values."""
        encoder = self.encoder
        if encoder.provider not in ENCODER_PROVIDER_CHOICES:
            raise ValueError(f"エンコーダーの種類は {ENCODER_PROVIDER_CHOICES} のいずれかを指定してください。")
        if (
            encoder.device not in ENCODER_DEVICES
            or encoder.precision not in ENCODER_PRECISIONS
        ):
            raise ValueError("エンコーダーのデバイスまたは計算精度が無効です。")
        return EngramConfig(
            llm_name=self.llm.name,
            llm_base_url=self.llm.base_url or None,
            llm_api_key_env=self.llm.api_key_env or None,
            llm_json_mode=self.llm.json_mode,
            llm_token_param=self.llm.token_param or None,
            temperature=self.llm.temperature,
            llm_request_timeout=self.llm.timeout,
            max_retry_attempts=self.llm.max_retries,
            encoder_provider=encoder.provider,
            encoder_name=(
                encoder.name
                if encoder.provider != "hashing"
                else f"hashing-{encoder.hashing_dim}"
            ),
            encoder_base_url=encoder.base_url or None,
            encoder_batch_size=encoder.batch_size,
            hashing_encoder_dim=encoder.hashing_dim,
            encoder_device=encoder.device,
            encoder_precision=encoder.precision,
            encoder_max_length=encoder.max_length,
            encoder_revision=encoder.revision or None,
            encoder_cache_dir=encoder.cache_dir or None,
            encoder_local_files_only=encoder.local_files_only,
            encoder_trust_remote_code=encoder.trust_remote_code,
            encoder_query_instruction=encoder.query_instruction or None,
            encoder_gpu_memory_gb=encoder.gpu_memory_gb,
            save_dir=data_dir,
            extraction_max_workers=self.ingestion.extraction_workers,
            strict_extraction_identity=False,
            **asdict(self.address),
            **asdict(self.retrieval),
        )


def load_settings(path: str) -> StudioSettings:
    return StudioSettings.from_dict(read_json(path, default=None))


def save_settings(path: str, settings: StudioSettings) -> None:
    atomic_write_json(path, settings.to_dict(), indent=2)


class SecretStore:
    """API keys entered in the browser, kept in a local file and never returned to it."""

    def __init__(self, path: str) -> None:
        self.path = path

    def get(self, name: str) -> Optional[str]:
        return (read_json(self.path, default={}) or {}).get(name)

    def set(self, name: str, value: Optional[str]) -> None:
        secrets = read_json(self.path, default={}) or {}
        if value:
            secrets[name] = value
        else:
            secrets.pop(name, None)
        atomic_write_json(self.path, secrets)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

"""Local encoder adapters and provider resolution (no torch or model weights needed)."""

import json

import numpy as np
import pytest

from sparseengram import EngramConfig
from sparseengram.encoders import (
    ManagedEncoder,
    build_encoder,
    encoder_identity,
    resolve_encoder_provider,
)
from sparseengram.encoders.local_runtime import supported_kwargs
from sparseengram.encoders.managed import EncoderNotReady
from sparseengram.encoders.nvembed import (
    DEFAULT_NV_QUERY_INSTRUCTION,
    NVEmbedEncoder,
    nv_query_prefix,
)
from sparseengram.encoders.sentence_transformer import SentenceTransformerEncoder


def config(**overrides):
    return EngramConfig(**{"save_dir": "unused", **overrides})


def test_provider_resolution(tmp_path):
    assert (
        resolve_encoder_provider(config(encoder_name="nvidia/NV-Embed-v2")) == "nvembed"
    )
    assert (
        resolve_encoder_provider(config(encoder_name="BAAI/bge-m3"))
        == "sentence-transformers"
    )
    assert (
        resolve_encoder_provider(config(encoder_name="Transformers/BAAI/bge-m3"))
        == "sentence-transformers"
    )
    assert (
        resolve_encoder_provider(config(encoder_name="text-embedding-3-small"))
        == "openai"
    )
    assert (
        resolve_encoder_provider(
            config(
                encoder_name="BAAI/bge-m3", encoder_base_url="http://localhost:8080/v1"
            )
        )
        == "openai"
    )
    assert resolve_encoder_provider(config(encoder_name="hashing")) == "hashing"
    nv_dir = tmp_path / "nv"
    nv_dir.mkdir()
    (nv_dir / "config.json").write_text(json.dumps({"architectures": ["NVEmbedModel"]}))
    st_dir = tmp_path / "bge"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(
        json.dumps({"architectures": ["XLMRobertaModel"]})
    )
    assert resolve_encoder_provider(config(encoder_name=str(nv_dir))) == "nvembed"
    assert (
        resolve_encoder_provider(config(encoder_name=str(st_dir)))
        == "sentence-transformers"
    )


class FakeNVModel:
    def __init__(self):
        self.calls = []

    def encode(self, prompts, instruction="", max_length=4096):
        self.calls.append((list(prompts), instruction, max_length))
        return np.ones((len(prompts), 8), dtype=np.float16) * (
            2.0 if instruction else 1.0
        )


def test_nvembed_uses_query_instruction_and_batches():
    model = FakeNVModel()
    encoder = NVEmbedEncoder(
        "nvidia/NV-Embed-v2", batch_size=2, max_length=512, model=model
    )
    documents = encoder.encode(["a", "b", "c"], purpose="document")
    query = encoder.encode(["who?"], purpose="query")
    assert documents.shape == (3, 8) and documents.dtype == np.float32
    assert np.allclose(np.linalg.norm(documents, axis=1), 1.0) and np.allclose(
        np.linalg.norm(query, axis=1), 1.0
    )
    assert [len(call[0]) for call in model.calls] == [2, 1, 1]
    assert model.calls[0][1] == "" and model.calls[-1][1] == nv_query_prefix(
        DEFAULT_NV_QUERY_INSTRUCTION
    )
    assert all(call[2] == 512 for call in model.calls)


def test_identity_is_known_before_loading():
    for kwargs in (
        {"encoder_name": "nvidia/NV-Embed-v2", "encoder_max_length": 512},
        {
            "encoder_name": "BAAI/bge-m3",
            "encoder_revision": "main",
            "encoder_query_instruction": "Represent: ",
        },
        {"encoder_name": "hashing", "hashing_encoder_dim": 64},
    ):
        cfg = config(**kwargs)
        managed = ManagedEncoder(
            cfg, factory=lambda c: (_ for _ in ()).throw(RuntimeError("must not load"))
        )
        assert managed.identity() == encoder_identity(cfg)
    assert (
        encoder_identity(config(encoder_name="hashing", hashing_encoder_dim=64))
        == build_encoder(
            config(encoder_name="hashing", hashing_encoder_dim=64)
        ).identity()
    )
    nv = encoder_identity(config(encoder_name="nvidia/NV-Embed-v2"))
    assert nv == NVEmbedEncoder("nvidia/NV-Embed-v2", model=FakeNVModel()).identity()
    st = encoder_identity(config(encoder_name="BAAI/bge-m3", encoder_max_length=256))
    assert (
        st
        == SentenceTransformerEncoder(
            "BAAI/bge-m3", max_length=256, model=object()
        ).identity()
    )


def test_managed_encoder_states():
    failing = ManagedEncoder(
        config(encoder_name="hashing"),
        factory=lambda c: (_ for _ in ()).throw(OSError("weights missing")),
    )
    with pytest.raises(EncoderNotReady):
        failing.encode(["x"])
    with pytest.raises(OSError):
        failing.load()
    assert (
        failing.status()["state"] == "error"
        and "weights missing" in failing.status()["error"]
    )

    managed = ManagedEncoder(config(encoder_name="hashing", hashing_encoder_dim=32))
    info = managed.load()
    assert info["dim"] == 32 and managed.status()["state"] == "ready"
    assert managed.encode(["hello"]).shape == (1, 32)
    managed.close()
    assert managed.status()["state"] == "not_loaded"


def test_supported_kwargs_filters_unknown_and_none():
    def target(name, device=None, revision=None):
        return None

    assert supported_kwargs(
        target, device="cuda", revision=None, local_files_only=True
    ) == {"device": "cuda"}

    def open_target(name, **kwargs):
        return None

    assert supported_kwargs(open_target, device="cpu", local_files_only=True) == {
        "device": "cpu",
        "local_files_only": True,
    }

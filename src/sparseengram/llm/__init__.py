from typing import Optional

from ..config import EngramConfig
from .base import BaseLLM, ChatMessages, LLMResponse
from .cache import ResponseCache


def build_llm(
    config: EngramConfig, api_key: Optional[str] = None, cache_dir: Optional[str] = None
) -> BaseLLM:
    """Create the chat model named by the configuration (OpenAI-compatible endpoints)."""
    from .openai_llm import OpenAICompatibleLLM

    return OpenAICompatibleLLM(config, cache_dir=cache_dir, api_key=api_key)


__all__ = ["BaseLLM", "ChatMessages", "LLMResponse", "ResponseCache", "build_llm"]

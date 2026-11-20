"""OpenAI-compatible chat model (OpenAI, Azure-compatible gateways, vLLM, SGLang, Ollama, ...)."""

import os
from typing import Any, Dict, Optional

from ..config import EngramConfig
from ..utils.logging_utils import get_logger
from .base import BaseLLM, ChatMessages, LLMResponse
from .cache import ResponseCache

logger = get_logger(__name__)

OFFICIAL_OPENAI_HOST = "api.openai.com"


def _is_official_openai(base_url: Optional[str]) -> bool:
    return base_url is None or OFFICIAL_OPENAI_HOST in base_url


def resolve_api_key(base_url: Optional[str], env_name: Optional[str]) -> str:
    """Read the key from ``env_name`` (default OPENAI_API_KEY); local endpoints may run keyless."""
    variable = env_name or "OPENAI_API_KEY"
    key = os.getenv(variable)
    if key:
        return key
    if not _is_official_openai(base_url):
        return "EMPTY"
    raise EnvironmentError(
        f"Set {variable} to call the OpenAI API, or pass an OpenAI-compatible base URL."
    )


class OpenAICompatibleLLM(BaseLLM):
    def __init__(
        self,
        config: EngramConfig,
        cache_dir: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        """``api_key`` overrides the environment variable; it is never stored in the config."""
        super().__init__()
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAICompatibleLLM requires the 'openai' package: pip install openai"
            ) from exc
        self.model = config.llm_name
        self.base_url = config.llm_base_url
        self.temperature = config.temperature
        self.seed = config.seed
        self.token_param = config.llm_token_param or (
            "max_completion_tokens"
            if _is_official_openai(self.base_url)
            else "max_tokens"
        )
        self.client = OpenAI(
            api_key=api_key or resolve_api_key(self.base_url, config.llm_api_key_env),
            base_url=self.base_url,
            max_retries=config.max_retry_attempts,
            timeout=config.llm_request_timeout,
        )
        cache_dir = cache_dir or os.path.join(config.save_dir, "llm_cache")
        self.cache = ResponseCache(
            os.path.join(cache_dir, f"{self.model.replace('/', '_')}.sqlite")
        )

    def identity(self) -> Dict[str, Any]:
        return {
            **super().identity(),
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "seed": self.seed,
        }

    def _generate(
        self, messages: ChatMessages, *, purpose: str, max_tokens: int, json_mode: bool
    ) -> LLMResponse:
        params: Dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.seed is not None:
            params["seed"] = self.seed
        if max_tokens is not None:
            params[self.token_param] = max_tokens
        if json_mode:
            params["response_format"] = {"type": "json_object"}

        key = ResponseCache.key_for({"endpoint": self.base_url, "params": params})
        cached = self.cache.get(key)
        if cached is not None:
            text, metadata = cached
            return LLMResponse(text=text, metadata=metadata, cache_hit=True)

        logger.debug("Calling %s for %s", self.model, purpose)
        completion = self.client.chat.completions.create(**params)
        if not completion.choices:
            raise ValueError("The chat endpoint returned no choices.")
        choice = completion.choices[0]
        text = choice.message.content
        if not isinstance(text, str) or not text.strip():
            refusal = getattr(choice.message, "refusal", None)
            raise ValueError(
                f"The chat endpoint returned no text.{' Refusal: ' + refusal if refusal else ''}"
            )
        usage = getattr(completion, "usage", None)
        metadata = {
            "finish_reason": choice.finish_reason,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
            "model": getattr(completion, "model", self.model),
        }
        self.cache.put(key, text, metadata)
        return LLMResponse(text=text, metadata=metadata, cache_hit=False)

    def close(self) -> None:
        self.client.close()

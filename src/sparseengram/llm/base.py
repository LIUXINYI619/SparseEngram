"""Language-model interface.

Every call names its ``purpose`` (extraction, cue preparation, recognition,
clue extraction, answering). Calls and tokens are accounted per purpose so that
the additional model calls of each mechanism can be reported as costs
(Section 4.2) instead of being hidden inside an equal-token comparison.
"""

import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List

ChatMessages = List[Dict[str, str]]


@dataclass
class LLMResponse:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    cache_hit: bool = False


def _empty_usage() -> Dict[str, int]:
    return {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}


class BaseLLM(ABC):
    """Abstract chat model. Subclasses implement ``_generate``."""

    def __init__(self) -> None:
        self._usage_lock = threading.Lock()
        self._usage: Dict[str, Dict[str, int]] = defaultdict(_empty_usage)

    def generate(
        self,
        messages: ChatMessages,
        *,
        purpose: str = "general",
        max_tokens: int = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        response = self._generate(
            messages, purpose=purpose, max_tokens=max_tokens, json_mode=json_mode
        )
        if not isinstance(response, LLMResponse):
            raise TypeError(
                f"{type(self).__name__}._generate must return an LLMResponse."
            )
        self._record_usage(purpose, response)
        return response

    @abstractmethod
    def _generate(
        self, messages: ChatMessages, *, purpose: str, max_tokens: int, json_mode: bool
    ) -> LLMResponse:
        raise NotImplementedError

    def identity(self) -> Dict[str, Any]:
        """Stable description of the producer, recorded in the memory manifest."""
        return {"class": f"{type(self).__module__}.{type(self).__qualname__}"}

    def _record_usage(self, purpose: str, response: LLMResponse) -> None:
        with self._usage_lock:
            usage = self._usage[purpose]
            usage["calls"] += 1
            if response.cache_hit:
                usage["cache_hits"] += 1
            usage["prompt_tokens"] += int(
                response.metadata.get("prompt_tokens", 0) or 0
            )
            usage["completion_tokens"] += int(
                response.metadata.get("completion_tokens", 0) or 0
            )

    def usage_summary(self) -> Dict[str, Dict[str, int]]:
        with self._usage_lock:
            summary = {purpose: dict(values) for purpose, values in self._usage.items()}
        total = _empty_usage()
        for values in summary.values():
            for key in total:
                total[key] += values[key]
        summary["total"] = total
        return summary

    def reset_usage(self) -> None:
        with self._usage_lock:
            self._usage.clear()

    def close(self) -> None:
        """Release client resources; a no-op by default."""

"""Recognition over candidate engrams (Section 3.6, Appendix A.2).

The language model sees short labels (C1, C2, ...) instead of hashed
identifiers; labels are mapped back to existing identifiers and anything else
is discarded, so recognition can never introduce a new fact.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from ..data_types import ContextualCues, SceneEngram
from ..llm.base import BaseLLM
from ..prompts.library import PromptLibrary
from ..utils.json_utils import extract_json_object
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

_LABEL_PATTERN = re.compile(r"^\s*[cC]?\s*(\d+)\s*$")


@dataclass
class RecognitionOutput:
    selected: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    raw_response: str = ""
    error: Optional[str] = None


def _labels_to_ids(values, label_to_id) -> List[str]:
    if not isinstance(values, list):
        return []
    resolved = []
    for value in values:
        match = _LABEL_PATTERN.match(str(value))
        if not match:
            continue
        engram_id = label_to_id.get(f"C{int(match.group(1))}")
        if engram_id and engram_id not in resolved:
            resolved.append(engram_id)
    return resolved


class EngramRecognizer:
    def __init__(
        self,
        llm: BaseLLM,
        prompts: PromptLibrary,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.max_tokens = max_tokens
        self.json_mode = json_mode

    def recognize(
        self,
        question: str,
        cues: ContextualCues,
        clues: Sequence[str],
        candidates: Sequence[Tuple[str, SceneEngram]],
    ) -> RecognitionOutput:
        if not candidates:
            return RecognitionOutput()
        label_to_id = {
            f"C{position + 1}": engram_id
            for position, (engram_id, _) in enumerate(candidates)
        }
        listing = "\n".join(
            f"C{position + 1}: {engram.display()}"
            for position, (_, engram) in enumerate(candidates)
        )
        messages = self.prompts.render(
            "engram_recognition",
            question=question,
            scene_conditions=cues.describe(),
            clues="; ".join(clues) if clues else "none",
            candidates=listing,
        )
        raw = ""
        try:
            response = self.llm.generate(
                messages,
                purpose="recognition",
                max_tokens=self.max_tokens,
                json_mode=self.json_mode,
            )
            raw = response.text
            payload = extract_json_object(raw, required_key="selected")
        except Exception as exc:
            logger.warning("Recognition failed: %s", exc)
            return RecognitionOutput(raw_response=raw, error=str(exc))
        conflicts = _labels_to_ids(payload.get("conflicts"), label_to_id)
        selected = [
            engram_id
            for engram_id in _labels_to_ids(payload.get("selected"), label_to_id)
            if engram_id not in conflicts
        ]
        return RecognitionOutput(
            selected=selected, conflicts=conflicts, raw_response=raw
        )


class PassThroughRecognizer:
    """Recognition-removal ablation: the leading candidates become clues unchanged."""

    def __init__(self, top_k: int) -> None:
        self.top_k = top_k

    def recognize(
        self,
        question: str,
        cues: ContextualCues,
        clues: Sequence[str],
        candidates: Sequence[Tuple[str, SceneEngram]],
    ) -> RecognitionOutput:
        return RecognitionOutput(
            selected=[engram_id for engram_id, _ in candidates[: self.top_k]]
        )

"""Evidence-grounded clues for further recall rounds (Section 3.7, Appendix A.3)."""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from ..data_types import ContextualCues
from ..llm.base import BaseLLM
from ..prompts.library import PromptLibrary
from ..utils.json_utils import extract_json_object
from ..utils.logging_utils import get_logger
from ..utils.text import is_grounded, normalize_text

logger = get_logger(__name__)

_MATERIAL_LABEL = re.compile(r"^\s*\[?\s*[pP]\s*(\d+)\s*\]?\s*$")


@dataclass
class Clue:
    text: str
    source_passage_id: str
    round_index: int


@dataclass
class ClueOutput:
    clues: List[Clue] = field(default_factory=list)
    sufficient: bool = False
    rejected: List[str] = field(default_factory=list)
    raw_response: str = ""
    error: Optional[str] = None


def render_materials(materials: Sequence[Tuple[str, str]]) -> str:
    return "\n".join(
        f"[P{position + 1}] {content}"
        for position, (_, content) in enumerate(materials)
    )


class ClueExtractor:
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

    def extract(
        self,
        question: str,
        cues: ContextualCues,
        materials: Sequence[Tuple[str, str]],
        previous: Sequence[Clue],
        round_index: int,
    ) -> ClueOutput:
        if not materials:
            return ClueOutput(sufficient=False)
        label_to_material = {
            f"P{position + 1}": material for position, material in enumerate(materials)
        }
        messages = self.prompts.render(
            "clue_extraction",
            question=question,
            scene_conditions=cues.describe(),
            clues="; ".join(clue.text for clue in previous) if previous else "none",
            materials=render_materials(materials),
        )
        raw = ""
        try:
            response = self.llm.generate(
                messages,
                purpose="clue_extraction",
                max_tokens=self.max_tokens,
                json_mode=self.json_mode,
            )
            raw = response.text
            payload = extract_json_object(raw, required_key="clues")
        except Exception as exc:
            logger.warning("Clue extraction failed: %s", exc)
            return ClueOutput(raw_response=raw, error=str(exc))

        known = {normalize_text(clue.text) for clue in previous}
        output = ClueOutput(
            sufficient=bool(payload.get("sufficient", False)), raw_response=raw
        )
        for item in payload.get("clues") or []:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text", "")).split())
            match = _MATERIAL_LABEL.match(str(item.get("source", "")))
            material = (
                label_to_material.get(f"P{int(match.group(1))}") if match else None
            )
            # A clue must cite a retrieved material and be grounded in it.
            if (
                not text
                or material is None
                or not is_grounded(text, material[1], min_coverage=0.5)
            ):
                output.rejected.append(text)
                continue
            if normalize_text(text) in known:
                continue
            known.add(normalize_text(text))
            output.clues.append(
                Clue(text=text, source_passage_id=material[0], round_index=round_index)
            )
        return output

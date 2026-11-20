"""Answer generation from ranked supporting materials (Section 3.7, Appendix A.3).

Generated answers are never written back to memory as evidence.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..data_types import ContextualCues
from ..llm.base import BaseLLM
from ..prompts.library import PromptLibrary


@dataclass
class Material:
    passage_id: str
    content: str
    source_id: Optional[str] = None
    scenes: List[str] = field(default_factory=list)


def parse_answer(response: str) -> str:
    """Text after the last ``Answer:`` marker, or the last non-empty line."""
    if not response:
        return ""
    marker = response.rfind("Answer:")
    if marker != -1:
        tail = response[marker + len("Answer:") :].strip()
        return tail.splitlines()[0].strip() if tail else ""
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def render_answer_materials(materials: Sequence[Material]) -> str:
    if not materials:
        return "(no materials were retrieved)"
    blocks = []
    for position, material in enumerate(materials):
        details = []
        if material.source_id:
            details.append(f"source: {material.source_id}")
        details.append(
            "recorded scenes: "
            + ("; ".join(material.scenes) if material.scenes else "unspecified")
        )
        blocks.append(f"[P{position + 1}] ({', '.join(details)})\n{material.content}")
    return "\n".join(blocks)


class EvidenceAnswerer:
    def __init__(
        self, llm: BaseLLM, prompts: PromptLibrary, max_tokens: int = 1024
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.max_tokens = max_tokens

    def answer(
        self, question: str, cues: ContextualCues, materials: Sequence[Material]
    ) -> Tuple[str, str, Dict[str, Any]]:
        messages = self.prompts.render(
            "evidence_qa",
            materials=render_answer_materials(materials),
            question=question,
            scene_conditions=cues.describe(),
        )
        response = self.llm.generate(
            messages, purpose="answer_generation", max_tokens=self.max_tokens
        )
        return parse_answer(response.text), response.text, dict(response.metadata)

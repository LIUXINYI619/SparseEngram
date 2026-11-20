"""A scripted language model that lets the full pipeline run offline and deterministically."""

import json
import re
from typing import Dict, List, Optional

from sparseengram.llm.base import BaseLLM, LLMResponse

YEAR = re.compile(r"(?:19|20)\d{2}")


class ScriptedLLM(BaseLLM):
    """Dispatches on the ``purpose`` of each call.

    * extraction: returns the engrams registered for a passage substring;
    * cue preparation: reports the years stated in the question (plus optional extra cues);
    * recognition: selects candidates whose subject or target is named in the question
      or clues, and flags candidates whose recorded year contradicts the question;
    * clue extraction: emits registered clues for materials containing a trigger;
    * answering: returns the registered answer for the question.
    """

    def __init__(
        self,
        extraction: Dict[str, List[dict]],
        answers: Optional[Dict[str, str]] = None,
        clue_rules: Optional[Dict[str, str]] = None,
        extra_cues: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.extraction = extraction
        self.answers = answers or {}
        self.clue_rules = clue_rules or {}
        self.extra_cues = extra_cues or {}
        self.calls: List[str] = []

    def identity(self) -> dict:
        return {"class": "tests.ScriptedLLM", "version": 1}

    def _generate(self, messages, *, purpose, max_tokens, json_mode) -> LLMResponse:
        self.calls.append(purpose)
        handler = getattr(self, f"_{purpose}")
        return LLMResponse(
            text=handler(messages[-1]["content"]),
            metadata={"prompt_tokens": 10, "completion_tokens": 5},
        )

    def count(self, purpose: str) -> int:
        return self.calls.count(purpose)

    # ------------------------------------------------------------------ handlers
    def _scene_engram_extraction(self, user: str) -> str:
        passage = user.split("```\n", 1)[1].rsplit("\n```", 1)[0]
        for key, engrams in self.extraction.items():
            if key in passage:
                return json.dumps({"engrams": engrams})
        return json.dumps({"engrams": []})

    def _cue_preparation(self, user: str) -> str:
        question = user.split("Question: ", 1)[1]
        years = YEAR.findall(question)
        payload = {
            "time": years[0] if years else None,
            "location": None,
            "event_stage": None,
            "condition": None,
            "objects": [],
            "relation": None,
            "unreliable": [],
        }
        payload.update(self.extra_cues)
        return json.dumps(payload)

    def _recognition(self, user: str) -> str:
        question = re.search(r"^Question: (.*)$", user, re.M).group(1)
        clues = re.search(r"^Clues from earlier rounds: (.*)$", user, re.M).group(1)
        context = f"{question} {clues}".lower()
        question_years = set(YEAR.findall(question))
        selected, conflicts = [], []
        for label, subject, _relation, target, scene in re.findall(
            r"^(C\d+): \((.*?) \| (.*?) \| (.*?)\) scene: (.*)$", user, re.M
        ):
            if subject.lower() not in context and target.lower() not in context:
                continue
            scene_years = set(YEAR.findall(scene))
            if question_years and scene_years and not question_years & scene_years:
                conflicts.append(label)
            else:
                selected.append(label)
        return json.dumps({"selected": selected, "conflicts": conflicts})

    def _clue_extraction(self, user: str) -> str:
        used = re.search(r"^Clues already used: (.*)$", user, re.M).group(1)
        clues = []
        for label, content in re.findall(r"^\[(P\d+)\] (.*)$", user, re.M):
            for trigger, clue in self.clue_rules.items():
                if (
                    trigger in content
                    and clue not in used
                    and all(item["text"] != clue for item in clues)
                ):
                    clues.append({"text": clue, "source": label})
        return json.dumps({"clues": clues, "sufficient": not clues})

    def _answer_generation(self, user: str) -> str:
        question = re.search(r"^Question: (.*)$", user, re.M).group(1)
        return f"Thought: scripted reasoning.\nAnswer: {self.answers.get(question, 'unknown')}"

    def _connection_test(self, user: str) -> str:
        return json.dumps({"ok": True})

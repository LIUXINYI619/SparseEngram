"""Contextual cue priming (Section 3.5).

gamma(q) holds the explicit, reliable background conditions of a question. The
compatibility value b(gamma(q), c_i) averages one value per reliable query
condition: +1 for an explicit match, -1 for an explicit conflict and 0 when the
recorded scene leaves that condition unspecified. With cue confidence g(q) the
candidate score is

    prime_i(q) = sim(Enc(q), z_i) + lambda * g(q) * b(gamma(q), c_i)      (Equation 5)

Priming only changes priority. The candidate pool combines the first
ceil(K/2) primed candidates with the first floor(K/2) ordinary semantic
candidates and refills from the primed ranking, so a record with an incomplete
scene always keeps a direct route into the pool.
"""

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..data_types import SCENE_FIELDS, ContextualCues, SceneItem, clean_scene_value
from ..llm.base import BaseLLM
from ..prompts.library import PromptLibrary
from ..utils.json_utils import extract_json_object
from ..utils.logging_utils import get_logger
from ..utils.text import extract_years, is_grounded, normalize_text

logger = get_logger(__name__)

MATCH, UNSPECIFIED, CONFLICT = 1, 0, -1


# ====================================================================== cue preparation
class RuleCuePreparer:
    """Deterministic cues: years stated in the question are reliable time conditions."""

    method = "rule"

    def prepare(self, question: str) -> ContextualCues:
        years = sorted(extract_years(question))
        conditions = {"time": ", ".join(years)} if years else {}
        return ContextualCues(conditions=conditions, method=self.method)


class LLMCuePreparer:
    """Cues listed by the language model and accepted only when the question states them.

    A proposed value is reliable when it is grounded in the question text (or
    follows from an unambiguous normalisation such as a year) and the model did
    not mark it as ambiguous. Everything else is kept in ``rejected`` for the
    evaluation record and never influences scores.
    """

    method = "llm"

    def __init__(
        self,
        llm: BaseLLM,
        prompts: PromptLibrary,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.rule = RuleCuePreparer()

    def prepare(self, question: str) -> ContextualCues:
        cues = self.rule.prepare(question)
        cues.method = self.method
        try:
            response = self.llm.generate(
                self.prompts.render("cue_preparation", question=question),
                purpose="cue_preparation",
                max_tokens=self.max_tokens,
                json_mode=self.json_mode,
            )
            payload = extract_json_object(response.text)
        except Exception as exc:
            logger.warning("Cue preparation fell back to rules: %s", exc)
            cues.rejected["_error"] = str(exc)
            cues.method = "rule-fallback"
            return cues
        unreliable = {
            str(name).strip().lower()
            for name in (payload.get("unreliable") or [])
            if isinstance(name, str)
        }
        for name in SCENE_FIELDS:
            value = clean_scene_value(payload.get(name))
            if not value:
                continue
            if name == "time" and "time" in cues.conditions:
                continue  # years read directly from the question take precedence
            if name in unreliable or not is_grounded(value, question, min_coverage=0.8):
                cues.rejected[name] = value
                continue
            cues.conditions[name] = value
        objects = payload.get("objects") or []
        if isinstance(objects, list):
            cues.objects = [
                value
                for value in (clean_scene_value(item) for item in objects)
                if value and is_grounded(value, question)
            ]
        relation = clean_scene_value(payload.get("relation"))
        cues.relation = relation if relation else None
        return cues


# ====================================================================== compatibility rule
class SceneCompatibility:
    """Reproducible compatibility rule, fixed before test questions are scored."""

    def compare(self, field: str, query_value: str, record_value: Optional[str]) -> int:
        if not record_value:
            return UNSPECIFIED
        if field == "time":
            query_years, record_years = extract_years(query_value), extract_years(
                record_value
            )
            if query_years and record_years:
                return MATCH if query_years & record_years else CONFLICT
        query_norm, record_norm = normalize_text(query_value), normalize_text(
            record_value
        )
        if not query_norm or not record_norm:
            return UNSPECIFIED
        if (
            query_norm == record_norm
            or query_norm in record_norm
            or record_norm in query_norm
        ):
            return MATCH
        if field == "time":
            return (
                UNSPECIFIED  # differently expressed times are not an explicit conflict
            )
        return CONFLICT

    def per_condition(self, cues: ContextualCues, scene: SceneItem) -> Dict[str, int]:
        return {
            name: self.compare(name, value, getattr(scene, name, None))
            for name, value in cues.conditions.items()
            if name in SCENE_FIELDS
        }

    def score(self, cues: ContextualCues, scene: SceneItem) -> float:
        """b(gamma(q), c_i) in [-1, 1]; unspecified conditions contribute zero to the average."""
        values = list(self.per_condition(cues, scene).values())
        return float(sum(values) / len(values)) if values else 0.0

    def classify(self, cues: ContextualCues, scene: SceneItem) -> str:
        """Scene-discrimination label: compatible, incompatible or unspecified."""
        values = self.per_condition(cues, scene).values()
        if CONFLICT in values:
            return "incompatible"
        if MATCH in values:
            return "compatible"
        return "unspecified"


# ====================================================================== priming and candidate pool
def rank_indices(scores: np.ndarray, tie_rank: np.ndarray) -> np.ndarray:
    """Indices by descending score; ties follow the deterministic identifier order."""
    return np.lexsort((tie_rank, -np.asarray(scores, dtype=np.float64)))


class ContextualCuePriming:
    def __init__(
        self, weight: float, compatibility: Optional[SceneCompatibility] = None
    ) -> None:
        self.weight = weight
        self.compatibility = compatibility or SceneCompatibility()

    def compatibility_vector(
        self, cues: ContextualCues, scenes: Sequence[SceneItem]
    ) -> np.ndarray:
        values = np.zeros(len(scenes), dtype=np.float64)
        if not cues.conditions:
            return values
        for position, scene in enumerate(scenes):
            if not scene.is_empty():
                values[position] = self.compatibility.score(cues, scene)
        return values

    def prime(
        self, semantic: np.ndarray, scenes: Sequence[SceneItem], cues: ContextualCues
    ) -> np.ndarray:
        """Equation 5. With no reliable cue, g(q) = 0 and the scores are unchanged."""
        semantic = np.asarray(semantic, dtype=np.float64)
        if cues.confidence == 0.0 or self.weight == 0.0:
            return semantic.copy()
        return semantic + self.weight * cues.confidence * self.compatibility_vector(
            cues, scenes
        )

    @staticmethod
    def candidate_pool(
        semantic: np.ndarray, primed: np.ndarray, tie_rank: np.ndarray, budget: int
    ) -> List[int]:
        """First ceil(K/2) primed + first floor(K/2) ordinary candidates, merged, refilled from the primed ranking."""
        total = len(semantic)
        budget = min(budget, total)
        if budget <= 0:
            return []
        primed_order = rank_indices(primed, tie_rank).tolist()
        semantic_order = rank_indices(semantic, tie_rank).tolist()
        pool: List[int] = []
        seen = set()

        def take(index: int) -> None:
            if index not in seen:
                seen.add(index)
                pool.append(index)

        for index in primed_order[: math.ceil(budget / 2)]:
            take(index)
        for index in semantic_order[: budget // 2]:
            take(index)
        for index in primed_order:
            if len(pool) >= budget:
                break
            take(index)
        return pool

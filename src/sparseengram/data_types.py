"""Records exchanged between the writing and retrieval processes."""

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from .utils.hashing import ENGRAM_PREFIX, SCENE_PREFIX, stable_hash
from .utils.text import normalize_text, split_negation

# Conditions a scene item can record (Section 3.2): time, location, event stage
# and applicability conditions.
SCENE_FIELDS = ("time", "location", "event_stage", "condition")

_SCENE_ALIASES = {
    "date": "time",
    "year": "time",
    "period": "time",
    "place": "location",
    "stage": "event_stage",
    "phase": "event_stage",
    "event stage": "event_stage",
    "applicability": "condition",
    "conditions": "condition",
    "applicability_condition": "condition",
}

_EMPTY_VALUES = {
    "",
    "none",
    "null",
    "unknown",
    "unspecified",
    "n/a",
    "na",
    "not specified",
    "无",
    "未知",
    "未说明",
}


def clean_scene_value(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = [clean_scene_value(item) for item in value]
        parts = [part for part in parts if part]
        return "; ".join(parts) if parts else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(int(value)) if float(value).is_integer() else str(value)
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    return None if value.casefold() in _EMPTY_VALUES else value


@dataclass(frozen=True)
class SceneItem:
    """The fourth engram field: the background under which a relation applies."""

    time: Optional[str] = None
    location: Optional[str] = None
    event_stage: Optional[str] = None
    condition: Optional[str] = None

    @classmethod
    def from_mapping(cls, mapping) -> "SceneItem":
        if mapping is None:
            return cls()
        if isinstance(mapping, SceneItem):
            return mapping
        if isinstance(mapping, str):
            return cls(condition=clean_scene_value(mapping))
        if not isinstance(mapping, dict):
            raise TypeError(
                f"A scene item must be a mapping, got {type(mapping).__name__}."
            )
        values = {}
        for key, value in mapping.items():
            name = str(key).strip().lower()
            name = _SCENE_ALIASES.get(name, name)
            if name in SCENE_FIELDS:
                cleaned = clean_scene_value(value)
                if cleaned and not values.get(name):
                    values[name] = cleaned
        return cls(**values)

    def as_dict(self) -> Dict[str, Optional[str]]:
        return {name: getattr(self, name) for name in SCENE_FIELDS}

    def specified(self) -> Dict[str, str]:
        return {name: value for name, value in self.as_dict().items() if value}

    def is_empty(self) -> bool:
        return not self.specified()

    def canonical(self) -> str:
        return json.dumps(
            {name: normalize_text(value) for name, value in self.specified().items()},
            sort_keys=True,
            ensure_ascii=False,
        )

    def describe(self) -> str:
        specified = self.specified()
        if not specified:
            return "unspecified"
        return "; ".join(f"{name}={value}" for name, value in specified.items())


@dataclass(frozen=True)
class SceneEngram:
    """A four-field scene engram e = (u, r, v, c) (Equation 1)."""

    subject: str
    relation: str
    target: str
    scene: SceneItem = field(default_factory=SceneItem)

    @property
    def engram_id(self) -> str:
        """Immutable identifier: identical four fields share one identifier."""
        key = json.dumps(
            [
                normalize_text(self.subject),
                normalize_text(self.relation),
                normalize_text(self.target),
                self.scene.canonical(),
            ],
            ensure_ascii=False,
        )
        return stable_hash(key, ENGRAM_PREFIX)

    def without_scene(self) -> "SceneEngram":
        return SceneEngram(self.subject, self.relation, self.target, SceneItem())

    def text(self, include_scene: bool = True) -> str:
        """text(e_i): the string encoded by the semantic encoder."""
        base = f"{self.subject} {self.relation} {self.target}"
        if include_scene and not self.scene.is_empty():
            return f"{base} ({self.scene.describe()})"
        return base

    def display(self) -> str:
        return f"({self.subject} | {self.relation} | {self.target}) scene: {self.scene.describe()}"

    def conflict_key(self):
        """Key shared by statements that differ only in polarity (negation)."""
        base_relation, negated = split_negation(self.relation)
        return (
            normalize_text(self.subject),
            base_relation,
            normalize_text(self.target),
            self.scene.canonical(),
        ), negated

    def scene_id_for(self, passage_id: str) -> str:
        """Scene identifier linking this engram's background to its expression in one source."""
        return stable_hash(f"{passage_id}|{self.scene.canonical()}", SCENE_PREFIX)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "target": self.target,
            "scene": self.scene.as_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SceneEngram":
        return cls(
            subject=payload["subject"],
            relation=payload["relation"],
            target=payload["target"],
            scene=SceneItem.from_mapping(payload.get("scene")),
        )


@dataclass(frozen=True)
class Chunk:
    """One passage before ingestion, with its source identifier and annotations."""

    content: str
    source_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    stage: Optional[int] = None


@dataclass(frozen=True)
class EvidenceLink:
    """One element of P_i: an engram supported by one passage under one scene identifier."""

    passage_id: str
    scene_id: str
    stage: int


@dataclass
class ContextualCues:
    """gamma(q): explicit background conditions prepared before candidate retrieval."""

    conditions: Dict[str, str] = field(default_factory=dict)
    objects: List[str] = field(default_factory=list)
    relation: Optional[str] = None
    rejected: Dict[str, str] = field(default_factory=dict)
    method: str = "rule"

    @property
    def confidence(self) -> float:
        """g(q): one when at least one reliable scene condition exists, otherwise zero."""
        return 1.0 if self.conditions else 0.0

    def describe(self) -> str:
        if not self.conditions:
            return "none"
        return "; ".join(f"{name}={value}" for name, value in self.conditions.items())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self) | {"confidence": self.confidence}

    @classmethod
    def from_dict(cls, payload: Optional[Dict[str, Any]]) -> "ContextualCues":
        payload = payload or {}
        return cls(
            conditions=dict(payload.get("conditions") or {}),
            objects=list(payload.get("objects") or []),
            relation=payload.get("relation"),
            rejected=dict(payload.get("rejected") or {}),
            method=payload.get("method", "rule"),
        )


@dataclass
class IngestionReport:
    stage: int
    passages_received: int = 0
    new_passages: int = 0
    passages_extracted: int = 0
    extraction_failures: List[str] = field(default_factory=list)
    new_engrams: int = 0
    new_evidence_links: int = 0
    repeated_associations: int = 0
    coverage_failures: List[str] = field(default_factory=list)
    dropped_scene_conditions: int = 0
    seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoundTrace:
    """Evaluation record of one recall round (Appendix B)."""

    index: int
    query_text: str
    clues: List[str] = field(default_factory=list)
    semantic_rank: List[str] = field(default_factory=list)
    primed_rank: List[str] = field(default_factory=list)
    candidate_pool: List[str] = field(default_factory=list)
    recognized: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    recognition_error: Optional[str] = None
    activated_locations: List[int] = field(default_factory=list)
    support_scores: Dict[str, float] = field(default_factory=dict)
    sparse_recall_available: bool = True
    used_fallback: bool = False
    new_passages: List[str] = field(default_factory=list)


@dataclass
class RecallTrace:
    """Per-question evaluation record (Appendix B)."""

    question: str
    memory_stage: int = 0
    cues: Dict[str, Any] = field(default_factory=dict)
    rounds: List[RoundTrace] = field(default_factory=list)
    pooled_passages: List[str] = field(default_factory=list)
    selected_passage_ids: List[str] = field(default_factory=list)
    selected_scene_labels: Dict[str, str] = field(default_factory=dict)
    stop_reason: str = ""
    latency_seconds: float = 0.0
    failure_stage: Optional[str] = None

    @property
    def round_count(self) -> int:
        return len(self.rounds)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self) | {"round_count": self.round_count}


@dataclass
class RecallResult:
    """Ranked supporting materials for one question, plus the answer once generated."""

    question: str
    passage_ids: List[str]
    passages: List[str]
    scores: List[float]
    origins: List[str]
    trace: RecallTrace
    answer: Optional[str] = None
    response: Optional[str] = None
    gold_answers: Optional[List[str]] = None
    gold_docs: Optional[List[str]] = None
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self, include_passages: bool = True) -> Dict[str, Any]:
        payload = {
            "question": self.question,
            "answer": self.answer,
            "gold_answers": self.gold_answers,
            "passage_ids": self.passage_ids,
            "scores": [round(float(score), 6) for score in self.scores],
            "origins": self.origins,
            "metrics": self.metrics,
            "trace": self.trace.to_dict(),
        }
        if include_passages:
            payload["passages"] = self.passages
            payload["gold_docs"] = self.gold_docs
            payload["response"] = self.response
        return payload


@dataclass
class RunOutput:
    """Results of one recall or answering run; iterates over its results."""

    results: List[RecallResult]
    variant: str = "full"
    retrieval_metrics: Optional[Dict[str, float]] = None
    qa_metrics: Optional[Dict[str, float]] = None
    summary: Dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[RecallResult]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index):
        return self.results[index]

    def to_dict(self, include_passages: bool = True) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "retrieval_metrics": self.retrieval_metrics,
            "qa_metrics": self.qa_metrics,
            "summary": self.summary,
            "results": [result.to_dict(include_passages) for result in self.results],
        }


def as_float_list(values) -> List[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float64).tolist()]

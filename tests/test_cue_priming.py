import json

import numpy as np
import pytest

from sparseengram.data_types import ContextualCues, SceneItem
from sparseengram.llm.base import BaseLLM, LLMResponse
from sparseengram.prompts import PromptLibrary
from sparseengram.retrieval import (
    ContextualCuePriming,
    LLMCuePreparer,
    RuleCuePreparer,
    SceneCompatibility,
)

CUES_2024 = ContextualCues(conditions={"time": "2024"})


def test_illustrative_priming_scores():
    """Section 3.5: 0.60 / 0.65 become 0.80 / 0.45; an unspecified scene keeps 0.60."""
    priming = ContextualCuePriming(weight=0.2)
    scenes = [SceneItem(time="2024"), SceneItem(time="2025"), SceneItem()]
    primed = priming.prime(np.array([0.60, 0.65, 0.60]), scenes, CUES_2024)
    assert primed == pytest.approx([0.80, 0.45, 0.60])


def test_no_reliable_cue_reduces_to_semantic_scoring():
    priming = ContextualCuePriming(weight=0.2)
    semantic = np.array([0.3, 0.9])
    primed = priming.prime(
        semantic, [SceneItem(time="2024"), SceneItem()], ContextualCues()
    )
    assert primed.tolist() == semantic.tolist()


def test_compatibility_averages_unspecified_as_zero():
    rule = SceneCompatibility()
    cues = ContextualCues(conditions={"time": "2024", "location": "Hangzhou"})
    assert rule.score(cues, SceneItem(time="2024")) == pytest.approx(0.5)
    assert rule.score(
        cues, SceneItem(time="2024", location="Hangzhou, Zhejiang")
    ) == pytest.approx(1.0)
    assert rule.score(
        cues, SceneItem(time="2023", location="Beijing")
    ) == pytest.approx(-1.0)
    assert rule.classify(cues, SceneItem()) == "unspecified"
    assert rule.classify(cues, SceneItem(time="March 2024")) == "compatible"
    assert (
        rule.classify(cues, SceneItem(time="2024", location="Beijing"))
        == "incompatible"
    )


def test_candidate_pool_mixes_primed_and_ordinary_rankings():
    semantic = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    primed = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    tie_rank = np.arange(5)
    # ceil(3/2) = 2 primed candidates (4, 3) and floor(3/2) = 1 ordinary candidate (0).
    assert ContextualCuePriming.candidate_pool(semantic, primed, tie_rank, 3) == [
        4,
        3,
        0,
    ]


def test_candidate_pool_refills_from_primed_ranking_after_duplicates():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert ContextualCuePriming.candidate_pool(scores, scores, np.arange(4), 3) == [
        0,
        1,
        2,
    ]
    assert ContextualCuePriming.candidate_pool(scores, scores, np.arange(4), 10) == [
        0,
        1,
        2,
        3,
    ]


def test_ties_follow_identifier_order():
    scores = np.array([0.5, 0.5, 0.5])
    assert ContextualCuePriming.candidate_pool(
        scores, scores, np.array([2, 0, 1]), 3
    ) == [1, 2, 0]


def test_rule_cues_read_years_only():
    cues = RuleCuePreparer().prepare("Who led the project in 2024年 in Hangzhou?")
    assert cues.conditions == {"time": "2024"}
    assert cues.confidence == 1.0
    assert RuleCuePreparer().prepare("Who leads the project?").confidence == 0.0


class _CueLLM(BaseLLM):
    def __init__(self, payload):
        super().__init__()
        self.payload = payload

    def _generate(self, messages, *, purpose, max_tokens, json_mode):
        return LLMResponse(text=json.dumps(self.payload))


def test_llm_cues_must_be_grounded_in_the_question():
    llm = _CueLLM(
        {
            "time": "2023",
            "location": "Beijing",
            "event_stage": "deployment phase",
            "objects": ["Project Atlas", "Mars"],
            "unreliable": [],
        }
    )
    cues = LLMCuePreparer(llm, PromptLibrary()).prepare(
        "Who ran Project Atlas during the deployment phase in 2024?"
    )
    assert cues.conditions == {"time": "2024", "event_stage": "deployment phase"}
    assert cues.rejected == {"location": "Beijing"}
    assert cues.objects == ["Project Atlas"]


def test_llm_cues_marked_unreliable_are_rejected():
    llm = _CueLLM({"location": "Hangzhou", "unreliable": ["location"]})
    cues = LLMCuePreparer(llm, PromptLibrary()).prepare("Who works in Hangzhou?")
    assert cues.conditions == {}
    assert cues.rejected == {"location": "Hangzhou"}

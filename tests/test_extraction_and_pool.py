import json

from sparseengram.data_types import SceneEngram, SceneItem
from sparseengram.extraction import build_engram, parse_engram_records
from sparseengram.retrieval import EvidencePool, parse_answer
from sparseengram.utils.json_utils import close_truncated_json, extract_json_object
from sparseengram.utils.text import is_grounded, split_negation


def test_json_parsing_handles_fences_prose_and_truncation():
    fenced = '```json\n{"engrams": [["A", "is", "B"]]}\n```'
    assert parse_engram_records(fenced) == [["A", "is", "B"]]
    prose = 'Here you go: {"selected": ["C1"], "conflicts": []} hope it helps'
    assert extract_json_object(prose, "selected")["selected"] == ["C1"]
    truncated = '{"engrams": [{"subject": "A", "relation": "r", "target": "B"}, {"subject": "C", "rel'
    assert json.loads(close_truncated_json(truncated)) == {
        "engrams": [{"subject": "A", "relation": "r", "target": "B"}]
    }


def test_build_engram_drops_ungrounded_scene_conditions():
    passage = "In 2024, Zhang San led Project Atlas in Hangzhou."
    record = {
        "subject": "Zhang San",
        "relation": "led",
        "target": "Project Atlas",
        "scene": {"time": "2024", "location": "Beijing", "stage": "pilot"},
    }
    engram, dropped = build_engram(record, passage, drop_ungrounded=True)
    assert engram.scene == SceneItem(time="2024")
    assert {item["field"] for item in dropped} == {"location", "event_stage"}


def test_build_engram_accepts_list_records_and_rejects_incomplete_ones():
    engram, _ = build_engram(
        ["A", "is part of", "B"], "A is part of B", drop_ungrounded=True
    )
    assert engram == SceneEngram("A", "is part of", "B")
    assert (
        build_engram({"subject": "A", "relation": "", "target": "B"}, "A B", True)[0]
        is None
    )


def test_engram_identity_depends_on_all_four_fields():
    base = SceneEngram(
        "Zhang San", "was responsible for", "Project A", SceneItem(time="2024")
    )
    same = SceneEngram(
        "zhang  san", "Was responsible for", "project a", SceneItem(time="2024")
    )
    other_scene = SceneEngram(
        "Zhang San", "was responsible for", "Project A", SceneItem(time="2025")
    )
    assert base.engram_id == same.engram_id
    assert base.engram_id != other_scene.engram_id
    assert base.scene_id_for("passage-1") != base.scene_id_for("passage-2")


def test_grounding_and_negation_helpers():
    assert is_grounded("2024", "It happened in 2024年.")
    assert not is_grounded("2023", "It happened in 2024.")
    assert is_grounded("deployment phase", "during the Deployment Phase of the project")
    assert split_negation("was not responsible for") == ("was responsible for", True)
    assert split_negation("没有负责")[1] is True


def test_evidence_pool_tiers_ties_and_budget():
    pool = EvidencePool()
    pool.merge(
        {"p1": (0.4, "e1"), "p2": (0.4, "e2")}, {"p1": 0.1, "p2": 0.9}, "distributed", 1
    )
    pool.merge({"p3": (0.99, None)}, {"p3": 0.99}, "fallback", 1)
    assert [entry.passage_id for entry in pool.ranked()] == ["p2", "p1", "p3"]
    # A later round raises p1's support; the passage keeps its largest score.
    new = pool.merge({"p1": (0.8, "e9")}, {}, "distributed", 2)
    assert new == []
    assert [entry.passage_id for entry in pool.ranked()] == ["p1", "p2", "p3"]
    texts = {"p1": "word " * 50, "p2": "word " * 50, "p3": "word"}
    selected = pool.select(texts.get, token_budget=70, max_passages=5)
    assert [entry.passage_id for entry in selected] == ["p1", "p3"]


def test_parse_answer():
    assert parse_answer("Thought: x\nAnswer: Hangzhou\n") == "Hangzhou"
    assert parse_answer("no marker here\nLi Si") == "Li Si"

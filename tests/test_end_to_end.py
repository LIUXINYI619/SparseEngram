import pytest
from conftest import (
    ANSWERS,
    CLUE_RULES,
    EXTRACTION,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    P8,
    Q_2024,
    Q_2025,
    Q_CHAIN,
    make_config,
)
from fakes import ScriptedLLM

from sparseengram import MemoryConsistencyError, SceneEngram, SceneItem, SparseEngram
from sparseengram.evaluation import assign_evidence_stages, run_staged_evaluation
from sparseengram.utils.hashing import passage_id_for

E_ZS_2024 = SceneEngram(
    "Zhang San", "was responsible for", "Project Atlas", SceneItem(time="2024")
).engram_id
E_ZS_2025 = SceneEngram(
    "Zhang San", "was not responsible for", "Project Atlas", SceneItem(time="2025")
).engram_id
E_LS_2025 = SceneEngram(
    "Li Si", "was responsible for", "Project Atlas", SceneItem(time="2025")
).engram_id
E_HQ = SceneEngram("Orion Logistics", "is headquartered in", "Hangzhou").engram_id


def build(tmp_path, llm, encoder, **overrides):
    return SparseEngram(make_config(tmp_path, **overrides), llm=llm, encoder=encoder)


@pytest.fixture
def memory(tmp_path, scripted_llm, encoder):
    engram = build(tmp_path, scripted_llm, encoder)
    engram.ingest([P1, P3, P4, P5, P6], stage=1)
    engram.ingest([P2], stage=2)
    return engram


def test_ingestion_report_and_memory_report(tmp_path, scripted_llm, encoder):
    engram = build(tmp_path, scripted_llm, encoder)
    report = engram.ingest([P1, P3, P4, P5, P6], stage=1)
    assert report.new_passages == 5
    assert report.new_engrams == 5
    assert report.new_evidence_links == 5
    assert report.dropped_scene_conditions == 1  # the invented year of P6
    assert engram.fabric.engram(
        SceneEngram("Project Boreal", "received", "a safety award").engram_id
    ).scene.is_empty()
    memory = engram.memory_report()
    assert (
        memory["engrams"] == 5
        and memory["passages"] == 5
        and memory["latest_stage"] == 1
    )
    assert memory["stored_associations"] == int(engram.sdm.loads.sum()) > 0
    assert memory["uncovered_engrams"] == len(report.coverage_failures)


def test_scene_cue_priming_and_recognition_for_2024(memory):
    run = memory.answer([Q_2024], gold_docs=[[P1]], gold_answers=[["Zhang San"]])
    result = run[0]
    first_round = result.trace.rounds[0]
    assert result.trace.cues["conditions"] == {"time": "2024"}
    assert first_round.primed_rank[0] == E_ZS_2024
    assert E_ZS_2024 in first_round.recognized
    assert {E_ZS_2025, E_LS_2025} <= set(first_round.conflicts)
    assert passage_id_for(P1) in result.passage_ids
    assert result.trace.selected_scene_labels[passage_id_for(P1)] == "compatible"
    assert result.answer == "Zhang San"
    assert run.qa_metrics["ExactMatch"] == 1.0
    assert run.retrieval_metrics["BudgetRecall"] == 1.0
    assert result.trace.failure_stage is None


def test_later_stage_record_does_not_overwrite_earlier_scene(memory):
    result = memory.answer([Q_2025])[0]
    assert passage_id_for(P2) in result.passage_ids
    assert result.answer == "Li Si"
    assert memory.fabric.has_engram(E_ZS_2024) and memory.fabric.has_engram(E_ZS_2025)


def test_second_round_recovers_the_relation_chain(memory, scripted_llm):
    result = memory.recall([Q_CHAIN], gold_docs=[[P3, P4]])[0]
    assert result.trace.round_count == 2
    assert result.trace.rounds[1].clues == ["Orion Logistics"]
    assert E_HQ in result.trace.rounds[1].recognized
    assert {passage_id_for(P3), passage_id_for(P4)} <= set(result.passage_ids)
    assert result.metrics["CompleteChain"] == 1.0
    assert scripted_llm.count("clue_extraction") == 1


def test_single_round_variant_never_extracts_clues(memory, scripted_llm):
    result = memory.recall([Q_CHAIN], variant="single_round")[0]
    assert result.trace.round_count == 1
    assert scripted_llm.count("clue_extraction") == 0


def test_primary_two_by_two_design_runs_on_shared_memory(memory):
    for variant in ("full", "no_priming", "no_sdm", "neither"):
        result = memory.recall([Q_2024], gold_docs=[[P1]], variant=variant)[0]
        assert passage_id_for(P1) in result.passage_ids
        expected_origin = (
            "distributed" if variant in ("full", "no_priming") else "direct"
        )
        assert (
            result.origins[result.passage_ids.index(passage_id_for(P1))]
            == expected_origin
        )
    unprimed = memory.recall([Q_2024], variant="no_priming")[0].trace.rounds[0]
    assert unprimed.primed_rank == unprimed.semantic_rank


def test_recognition_removal_uses_no_recognition_calls(memory, scripted_llm):
    before = scripted_llm.count("recognition")
    result = memory.recall([Q_2024], variant="no_recognition")[0]
    assert scripted_llm.count("recognition") == before
    assert (
        len(result.trace.rounds[0].recognized)
        == memory.config.recognition_fallback_top_k
    )


def test_memory_variant_requires_separate_memory(memory):
    with pytest.raises(ValueError, match="separate SparseEngram"):
        memory.recall([Q_2024], variant="no_scene")


def test_scene_removal_merges_scene_variants(tmp_path, encoder):
    llm = ScriptedLLM(EXTRACTION, answers=ANSWERS, clue_rules=CLUE_RULES)
    engram = build(tmp_path, llm, encoder, use_scene_item=False)
    engram.ingest([P1, P8])
    assert engram.working_dir.endswith("__noscene")
    assert all(
        engram.fabric.engram(engram_id).scene.is_empty()
        for engram_id in engram.fabric.engram_ids()
    )


def test_repeated_ingestion_adds_no_weight(memory, scripted_llm):
    associations = memory.sdm.stored_associations()
    extraction_calls = scripted_llm.count("scene_engram_extraction")
    report = memory.ingest([P1, P3], stage=3)
    assert (
        report.new_passages == 0
        and report.new_engrams == 0
        and report.new_evidence_links == 0
    )
    assert report.repeated_associations == 2
    assert memory.sdm.stored_associations() == associations
    assert scripted_llm.count("scene_engram_extraction") == extraction_calls


def test_independent_source_extends_evidence_without_changing_counts(memory):
    associations = memory.sdm.stored_associations()
    report = memory.ingest([P7], stage=3)
    assert report.new_engrams == 0 and report.new_evidence_links == 1
    assert set(memory.fabric.passages_of(E_HQ)) == {
        passage_id_for(P4),
        passage_id_for(P7),
    }
    assert memory.sdm.stored_associations() == associations


def test_withdrawal_keeps_engrams_with_remaining_sources(memory):
    memory.ingest([P7], stage=3)
    first = memory.withdraw([P4])
    assert first == {
        "withdrawn_passages": 1,
        "removed_engrams": 0,
        "retained_engrams": 1,
    }
    assert memory.fabric.has_engram(E_HQ) and E_HQ in memory.sdm
    second = memory.withdraw([P7])
    assert second["removed_engrams"] == 1
    assert not memory.fabric.has_engram(E_HQ) and E_HQ not in memory.sdm


def test_conflicting_statements_for_the_same_scene_are_retained(memory):
    assert (
        memory.find_conflicts() == []
    )  # 2024 and 2025 are different scenes, not a conflict
    memory.ingest([P8], stage=3)
    conflicts = memory.find_conflicts()
    assert len(conflicts) == 1
    assert conflicts[0]["affirmed"] == [E_ZS_2024]


def test_memory_persists_across_instances(tmp_path, scripted_llm, encoder, memory):
    selected = memory.recall([Q_2024])[0].passage_ids
    report = memory.memory_report()
    reopened = build(tmp_path, scripted_llm, encoder)
    assert reopened.memory_report() == report
    assert reopened.recall([Q_2024])[0].passage_ids == selected


def test_changed_address_configuration_is_detected_and_rebuildable(
    tmp_path, scripted_llm, encoder, memory
):
    with pytest.raises(MemoryConsistencyError, match="address"):
        build(tmp_path, scripted_llm, encoder, address_seed=99)
    rebuilt = build(
        tmp_path,
        scripted_llm,
        encoder,
        address_seed=99,
        rebuild_addresses_if_changed=True,
    )
    assert rebuilt.memory_report()["engrams"] == memory.memory_report()["engrams"]
    assert rebuilt.sdm.stored_associations() > 0
    assert passage_id_for(P1) in rebuilt.recall([Q_2024])[0].passage_ids


def test_rebuild_address_index_rewrites_all_engrams(memory):
    outcome = memory.rebuild_address_index(num_locations=256, activation_radius=12)
    assert outcome["engrams_rewritten"] == len(memory.fabric.context)
    assert memory.sdm.num_locations == 256 and memory.radius == 12


def test_empty_memory_returns_no_material(tmp_path, scripted_llm, encoder):
    engram = build(tmp_path, scripted_llm, encoder)
    result = engram.recall([Q_2024])[0]
    assert result.passage_ids == [] and result.trace.stop_reason == "empty_memory"


def test_staged_evaluation_separates_retention_and_uptake(
    tmp_path, scripted_llm, encoder
):
    engram = build(tmp_path, scripted_llm, encoder)
    stage_docs = {1: [P1, P3, P4], 2: [P2]}
    doc_stage = {doc: stage for stage, docs in stage_docs.items() for doc in docs}
    questions = assign_evidence_stages(
        [
            {"question": Q_2024, "answers": ["Zhang San"], "gold_docs": [P1]},
            {"question": Q_2025, "answers": ["Li Si"], "gold_docs": [P2]},
        ],
        doc_stage,
    )
    report = run_staged_evaluation(
        engram, stage_docs, questions, variants=[None, "no_sdm"]
    )
    first, second = report["stages"]
    assert first["eligible_questions"] == 1 and second["eligible_questions"] == 2
    full = second["variants"]["full"]["summary"]
    assert full["earlier_fact_retention"]["questions"] == 1
    assert full["new_fact_uptake"]["questions"] == 1
    assert full["earlier_fact_retention"]["ExactMatch"] == 1.0
    assert full["new_fact_uptake"]["ExactMatch"] == 1.0
    assert "no_sdm" in second["variants"]


def test_address_diagnostic_and_usage(memory):
    diagnostic = memory.address_diagnostic(max_pairs=50)
    assert diagnostic["engrams"] == len(memory.fabric.context)
    assert set(diagnostic["groups"]) == {"scene_variant", "related", "unrelated"}
    usage = memory.usage_summary()
    assert usage["scene_engram_extraction"]["calls"] == 6
    assert usage["total"]["calls"] >= 6


def test_describe_engram(memory):
    described = memory.describe_engram(E_ZS_2024)
    assert described["scene"]["time"] == "2024"
    assert described["evidence"][0]["passage_id"] == passage_id_for(P1)
    assert (
        described["activated_locations"] == memory.sdm.locations_of(E_ZS_2024).tolist()
    )

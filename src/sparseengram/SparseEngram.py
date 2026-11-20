"""SparseEngram: continual learning for LLMs through sparse distributed memory
and contextual cue priming.

Information writing (Figure 1, upper row)
    input materials -> four-field scene engrams -> dual-layer memory fabric
    -> sparse distributed memory writing

Question-dependent retrieval (Figure 1, lower row)
    question -> contextual cue priming -> semantic selection and recognition
    -> sparse associative recall -> ranked supporting materials -> answer
    (optional further rounds with new evidence-grounded clues)

The language model and the semantic encoder stay fixed across stages;
knowledge accumulation changes only the external memory.
"""

import os
import shutil
import time
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from tqdm import tqdm

from .ablation import apply_variant, is_memory_variant
from .config import EngramConfig
from .data_types import (
    Chunk,
    ContextualCues,
    IngestionReport,
    RecallResult,
    RecallTrace,
    RunOutput,
    SceneEngram,
)
from .encoders import BaseEncoder, build_encoder
from .evaluation.address_diagnostic import address_overlap_diagnostic
from .evaluation.metrics import (
    budget_recall,
    complete_chain,
    is_source_supported,
    qa_scores,
    recall_at_k,
    scene_discrimination,
    summarize_results,
)
from .evaluation.records import diagnose_failure
from .extraction import EXTRACTION_SCHEMA, SceneEngramExtractor
from .llm import BaseLLM, build_llm
from .memory import (
    DualLayerMemoryFabric,
    SparseAddressMapper,
    SparseDistributedMemory,
    calibrate_radius,
    expected_activations,
)
from .preprocessing import BaseTextPreprocessor, TextPreprocessor
from .prompts import PromptLibrary
from .retrieval import (
    ClueExtractor,
    ContextualCuePriming,
    EngramRecognizer,
    EvidenceAnswerer,
    LLMCuePreparer,
    Material,
    MemorySnapshot,
    PassThroughRecognizer,
    RecallPipeline,
    RuleCuePreparer,
    SparseAssociativeRecall,
)
from .utils.hashing import passage_id_for
from .utils.logging_utils import get_logger
from .utils.state import (
    MANIFEST_SCHEMA,
    MemoryConsistencyError,
    load_manifest,
    manifest_differences,
    save_manifest,
)

logger = get_logger(__name__)

ADDRESS_FIELDS = (
    "address_dim",
    "address_sparsity",
    "num_locations",
    "activation_radius",
    "target_activations",
    "address_seed",
)
SDM_FILES = (
    SparseDistributedMemory.STATE_FILE,
    SparseDistributedMemory.ARRAYS_FILE,
    SparseDistributedMemory.LOCATIONS_FILE,
    "address_projection.npy",
)


def _label(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


class SparseEngram:
    """External continual memory for a frozen language model."""

    # ================================================================== lifecycle
    def __init__(
        self,
        config: Optional[EngramConfig] = None,
        *,
        save_dir: Optional[str] = None,
        llm_name: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        encoder_name: Optional[str] = None,
        encoder_base_url: Optional[str] = None,
        llm: Optional[BaseLLM] = None,
        qa_llm: Optional[BaseLLM] = None,
        encoder: Optional[BaseEncoder] = None,
        text_preprocessor: Optional[BaseTextPreprocessor] = None,
        component_identity: Optional[str] = None,
        memory_dir: Optional[str] = None,
        read_only: bool = False,
    ) -> None:
        """
        ``memory_dir`` places the memory in an explicit directory instead of
        ``save_dir/<llm>__<encoder>``. ``read_only`` opens existing memory for
        recall and inspection only: nothing is written, and an incompatible or
        missing manifest raises instead of being rewritten.
        """
        overrides = {
            "save_dir": save_dir,
            "llm_name": llm_name,
            "llm_base_url": llm_base_url,
            "encoder_name": encoder_name,
            "encoder_base_url": encoder_base_url,
        }
        config = replace(
            config or EngramConfig(),
            **{key: value for key, value in overrides.items() if value is not None},
        )
        config.validate()
        self.config = config
        self.component_identity = component_identity
        self.read_only = read_only
        self._owned: List[Any] = []
        self._closed = False
        try:
            self.llm = llm if llm is not None else self._own(build_llm(config))
            self.qa_llm = qa_llm if qa_llm is not None else self.llm
            self.encoder = (
                encoder if encoder is not None else self._own(build_encoder(config))
            )
        except Exception:
            self.close()
            raise
        self.preprocessor = text_preprocessor or TextPreprocessor(
            config.chunk_token_size
        )
        self.prompts = PromptLibrary()

        self.working_dir = memory_dir or os.path.join(
            config.save_dir, self._working_dir_name()
        )
        if read_only and not os.path.isdir(self.working_dir):
            raise MemoryConsistencyError(f"No memory to open at {self.working_dir}.")
        os.makedirs(self.working_dir, exist_ok=True)
        self.manifest_path = os.path.join(self.working_dir, "manifest.json")
        self._sdm_dir = os.path.join(self.working_dir, "sdm")
        self.fabric = DualLayerMemoryFabric(os.path.join(self.working_dir, "fabric"))
        self.extractor = SceneEngramExtractor(
            self.llm,
            self.prompts,
            max_workers=config.extraction_max_workers,
            max_tokens=config.extraction_max_tokens,
            json_mode=config.llm_json_mode,
            drop_ungrounded=config.drop_ungrounded_scene_conditions,
        )
        self._snapshot: Optional[MemorySnapshot] = None
        self._open_address_index()

    def _own(self, component):
        self._owned.append(component)
        return component

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for component in getattr(self, "_owned", []):
            try:
                component.close()
            except Exception as exc:  # closing must not mask the original error
                logger.debug("Ignoring close error: %s", exc)

    def __enter__(self) -> "SparseEngram":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _working_dir_name(self) -> str:
        name = f"{_label(self.config.llm_name)}__{_label(self.config.encoder_name)}"
        return name if self.config.use_scene_item else f"{name}__noscene"

    # ================================================================== address index and manifest
    def _resolved_radius(self, config: EngramConfig) -> int:
        if config.activation_radius is not None:
            return config.activation_radius
        return calibrate_radius(
            config.address_dim,
            config.address_sparsity,
            config.num_locations,
            config.target_activations,
        )

    def _manifest(self) -> Dict[str, Any]:
        extraction = {
            "schema": EXTRACTION_SCHEMA,
            "drop_ungrounded_scene_conditions": self.config.drop_ungrounded_scene_conditions,
        }
        if self.config.strict_extraction_identity:
            extraction["producer"] = self.llm.identity()
        else:
            extraction["producer"] = "recorded-per-passage"
        return {
            "schema": MANIFEST_SCHEMA,
            "encoder": self.encoder.identity(),
            "extraction": extraction,
            "scene_item": self.config.use_scene_item,
            "address": {
                "dim": self.config.address_dim,
                "sparsity": self.config.address_sparsity,
                "num_locations": self.config.num_locations,
                "radius": self.radius,
                "seed": self.config.address_seed,
            },
            "component_identity": self.component_identity,
        }

    def _create_address_index(self, fresh: bool) -> None:
        if fresh:
            for filename in SDM_FILES:
                path = os.path.join(self._sdm_dir, filename)
                if os.path.exists(path):
                    os.unlink(path)
        os.makedirs(self._sdm_dir, exist_ok=True)
        self.mapper = SparseAddressMapper(
            self.config.address_dim,
            self.config.address_sparsity,
            self.config.address_seed,
            path=os.path.join(self._sdm_dir, "address_projection.npy"),
        )
        self.sdm = SparseDistributedMemory(
            dim=self.config.address_dim,
            sparsity=self.config.address_sparsity,
            num_locations=self.config.num_locations,
            radius=self.radius,
            seed=self.config.address_seed,
            directory=self._sdm_dir,
        )

    def _open_address_index(self) -> None:
        self.radius = self._resolved_radius(self.config)
        stored = load_manifest(self.manifest_path)
        current = self._manifest()
        memory_empty = len(self.fabric.context) == 0 and len(self.fabric.evidence) == 0
        if self.read_only:
            if stored != current:
                differences = (
                    ["manifest"]
                    if stored is None
                    else manifest_differences(stored, current)
                )
                raise MemoryConsistencyError(
                    f"Memory in {self.working_dir} differs in {', '.join(differences)} and cannot be opened read-only."
                )
            self._create_address_index(fresh=False)
            return
        if stored is None and not memory_empty:
            raise MemoryConsistencyError(
                f"{self.working_dir} holds memory without a manifest; use a fresh save_dir."
            )
        if stored is None or stored == current:
            self._create_address_index(fresh=stored is None)
            if stored is None:
                save_manifest(self.manifest_path, current)
            return
        differences = manifest_differences(stored, current)
        if memory_empty:
            self._create_address_index(fresh=True)
            save_manifest(self.manifest_path, current)
            return
        if differences == ["address"] and self.config.rebuild_addresses_if_changed:
            logger.info("Address configuration changed; rewriting every stored engram.")
            self._create_address_index(fresh=True)
            self._rewrite_addresses()
            save_manifest(self.manifest_path, current)
            return
        hint = (
            " Set rebuild_addresses_if_changed=True to rewrite the address index."
            if differences == ["address"]
            else " Use a fresh save_dir."
        )
        raise MemoryConsistencyError(
            f"Stored memory in {self.working_dir} was built with a different {', '.join(differences)}.{hint}"
        )

    def _rewrite_addresses(self) -> None:
        engram_ids = self.fabric.engram_ids()
        if engram_ids:
            for engram_id, support in zip(
                engram_ids, self.mapper.map(self.fabric.context.matrix())
            ):
                self.sdm.write(engram_id, support)
        self.sdm.save()

    def rebuild_address_index(self, **address_settings) -> Dict[str, Any]:
        """Rebuild the complete index and rewrite all engrams under a new address configuration.

        Accepts any of ``address_dim``, ``address_sparsity``, ``num_locations``,
        ``activation_radius``, ``target_activations`` and ``address_seed``. The
        cost is reported separately from ordinary incremental ingestion.
        """
        self._require_writable()
        unknown = set(address_settings) - set(ADDRESS_FIELDS)
        if unknown:
            raise ValueError(f"Not address settings: {sorted(unknown)}")
        started = time.perf_counter()
        self.config = replace(self.config, **address_settings)
        self.config.validate()
        self.radius = self._resolved_radius(self.config)
        self._create_address_index(fresh=True)
        self._rewrite_addresses()
        save_manifest(self.manifest_path, self._manifest())
        self._snapshot = None
        return {
            "seconds": time.perf_counter() - started,
            "engrams_rewritten": len(self.fabric.context),
            "memory": self.memory_report(),
        }

    # ================================================================== information writing
    def _require_writable(self) -> None:
        if self.read_only:
            raise MemoryConsistencyError(
                "This SparseEngram instance was opened read-only."
            )

    def ingest(
        self,
        docs: Sequence[Union[str, Chunk, dict]],
        stage: Optional[int] = None,
        progress: Optional[Callable[[str, int, int], None]] = None,
    ) -> IngestionReport:
        """Write a stage of materials into memory.

        ``stage`` defaults to one after the latest stored stage. A passage that is
        already stored is not re-extracted, and its engram-source associations
        count as repeated ingestion events rather than new evidence.

        ``progress(phase, done, total)`` reports the phases ``passages``,
        ``extraction``, ``engrams``, ``addresses`` and ``saving``. An exception
        raised by the callback aborts ingestion before anything is saved.
        """
        self._require_writable()
        if not isinstance(docs, (list, tuple)):
            raise TypeError("docs must be a list of documents.")
        notify = progress or (lambda phase, done, total: None)
        started = time.perf_counter()
        stage = int(stage) if stage is not None else self.fabric.latest_stage + 1
        chunks = self.preprocessor.preprocess(list(docs))
        report = IngestionReport(stage=stage, passages_received=len(chunks))

        items = []
        seen = set()
        for chunk in chunks:
            passage_id = passage_id_for(chunk.content)
            if passage_id in seen:
                continue
            seen.add(passage_id)
            items.append(
                (passage_id, chunk, chunk.stage if chunk.stage is not None else stage)
            )

        # Experiential evidence layer.
        new_items = [item for item in items if not self.fabric.has_passage(item[0])]
        notify("passages", 0, len(new_items))
        if new_items:
            vectors = self.encoder.encode(
                [chunk.content for _, chunk, _ in new_items], purpose="document"
            )
            for (passage_id, chunk, item_stage), vector in zip(new_items, vectors):
                self.fabric.add_passage(
                    passage_id,
                    chunk.content,
                    chunk.source_id,
                    chunk.metadata,
                    item_stage,
                    vector,
                )
        report.new_passages = len(new_items)
        notify("passages", len(new_items), len(new_items))

        # Four-field scene engram extraction for passages without stored extraction.
        pending = {
            passage_id: (chunk.content, chunk.source_id)
            for passage_id, chunk, _ in items
            if self.fabric.extraction(passage_id) is None
        }
        notify("extraction", 0, len(pending))
        outputs = self.extractor.batch_extract(
            pending,
            progress=lambda done, total: notify("extraction", done, total),
        )
        producer = self.llm.identity()
        for passage_id, output in outputs.items():
            if output.error:
                report.extraction_failures.append(passage_id)
                continue
            self.fabric.record_extraction(
                passage_id,
                [engram.to_dict() for engram in output.engrams],
                EXTRACTION_SCHEMA,
                output.dropped_conditions,
                producer=producer,
            )
            report.dropped_scene_conditions += len(output.dropped_conditions)
            report.passages_extracted += 1

        # Conceptual context layer and the P_i mapping: save the authoritative record first.
        new_engrams: Dict[str, tuple] = {}
        links = []
        linked_pairs = set()
        for passage_id, _, item_stage in items:
            extraction = self.fabric.extraction(passage_id)
            if extraction is None:
                continue
            for record in extraction["engrams"]:
                engram = SceneEngram.from_dict(record)
                if not self.config.use_scene_item:
                    engram = engram.without_scene()
                engram_id = engram.engram_id
                if (
                    not self.fabric.has_engram(engram_id)
                    and engram_id not in new_engrams
                ):
                    new_engrams[engram_id] = (engram, item_stage)
                if (engram_id, passage_id) not in linked_pairs:
                    linked_pairs.add((engram_id, passage_id))
                    links.append(
                        (
                            engram_id,
                            passage_id,
                            engram.scene_id_for(passage_id),
                            item_stage,
                        )
                    )

        engram_vectors = None
        notify("engrams", 0, len(new_engrams))
        if new_engrams:
            texts = [
                engram.text(include_scene=self.config.use_scene_item)
                for engram, _ in new_engrams.values()
            ]
            engram_vectors = self.encoder.encode(texts, purpose="document")
            for (engram, item_stage), text, vector in zip(
                new_engrams.values(), texts, engram_vectors
            ):
                self.fabric.add_engram(engram, text, item_stage, vector)
        report.new_engrams = len(new_engrams)
        for engram_id, passage_id, scene_id, item_stage in links:
            if self.fabric.link(engram_id, passage_id, scene_id, item_stage):
                report.new_evidence_links += 1
            else:
                report.repeated_associations += 1

        # Distributed writing: compute each new address and update every activated location.
        notify("addresses", 0, len(new_engrams))
        if new_engrams:
            for engram_id, support in zip(new_engrams, self.mapper.map(engram_vectors)):
                if self.sdm.write(engram_id, support).size == 0:
                    report.coverage_failures.append(engram_id)
        notify("addresses", len(new_engrams), len(new_engrams))

        self.fabric.advance_stage(
            max([stage] + [item_stage for _, _, item_stage in items])
        )
        notify("saving", 0, 1)
        self.fabric.save()
        self.sdm.save()
        self._snapshot = None
        report.seconds = time.perf_counter() - started
        logger.info("Ingested stage %s: %s", stage, report.to_dict())
        return report

    def withdraw(self, docs: Sequence[Union[str, Chunk, dict]]) -> Dict[str, int]:
        """Withdraw sources. An engram is removed only when no supporting source remains."""
        self._require_writable()
        passage_ids = []
        for doc in docs:
            if (
                isinstance(doc, str)
                and doc.startswith("passage-")
                and self.fabric.has_passage(doc)
            ):
                passage_ids.append(doc)
            else:
                passage_ids.extend(
                    passage_id_for(chunk.content)
                    for chunk in self.preprocessor.preprocess([doc])
                )
        withdrawn, removed = 0, []
        affected = set()
        for passage_id in dict.fromkeys(passage_ids):
            if not self.fabric.has_passage(passage_id):
                continue
            affected.update(self.fabric.engrams_of(passage_id))
            orphaned = self.fabric.withdraw_passage(passage_id)
            for engram_id in orphaned:
                self.sdm.erase(engram_id)
            self.fabric.remove_engrams(orphaned)
            removed.extend(orphaned)
            withdrawn += 1
        self.fabric.save()
        self.sdm.save()
        self._snapshot = None
        return {
            "withdrawn_passages": withdrawn,
            "removed_engrams": len(removed),
            "retained_engrams": len(affected - set(removed)),
        }

    # ================================================================== question-dependent retrieval
    def _variant_config(self, variant: Optional[str]) -> EngramConfig:
        if variant in (None, "full"):
            return self.config
        if is_memory_variant(variant):
            raise ValueError(
                f"Variant {variant!r} changes stored memory; create a separate SparseEngram with apply_variant(config, {variant!r})."
            )
        return apply_variant(self.config, variant)

    def _pipeline(self, config: EngramConfig) -> RecallPipeline:
        if self._snapshot is None:
            self._snapshot = MemorySnapshot.build(self.fabric)
        if config.cue_preparation == "llm":
            cue_preparer = LLMCuePreparer(
                self.llm, self.prompts, json_mode=config.llm_json_mode
            )
        else:
            cue_preparer = RuleCuePreparer()
        if config.enable_recognition:
            recognizer = EngramRecognizer(
                self.llm,
                self.prompts,
                max_tokens=config.recognition_max_tokens,
                json_mode=config.llm_json_mode,
            )
        else:
            recognizer = PassThroughRecognizer(config.recognition_fallback_top_k)
        return RecallPipeline(
            config=config,
            encoder=self.encoder,
            fabric=self.fabric,
            snapshot=self._snapshot,
            cue_preparer=cue_preparer,
            priming=ContextualCuePriming(config.priming_weight),
            recognizer=recognizer,
            clue_extractor=ClueExtractor(
                self.llm,
                self.prompts,
                max_tokens=config.clue_max_tokens,
                json_mode=config.llm_json_mode,
            ),
            associative_recall=SparseAssociativeRecall(
                self.sdm, self.fabric, config.recall_top_engrams
            ),
        )

    def recall(
        self,
        questions: Sequence[str],
        gold_docs: Optional[Sequence[Sequence[str]]] = None,
        variant: Optional[str] = None,
    ) -> RunOutput:
        """Retrieve ranked supporting materials for every question."""
        if isinstance(questions, str) or not isinstance(questions, (list, tuple)):
            raise TypeError("questions must be a list of strings.")
        if gold_docs is not None and len(gold_docs) != len(questions):
            raise ValueError("gold_docs must have one entry per question.")
        config = self._variant_config(variant)
        run = RunOutput(results=[], variant=variant or "full")
        if not questions:
            return run
        pipeline = self._pipeline(config)
        memory_empty = len(self.fabric.evidence) == 0
        vectors = (
            None
            if memory_empty
            else self.encoder.encode(list(questions), purpose="query")
        )
        for position, question in enumerate(
            tqdm(questions, desc=f"Recall ({run.variant})", disable=len(questions) < 2)
        ):
            started = time.perf_counter()
            if memory_empty:
                selected, trace = [], RecallTrace(
                    question=question, stop_reason="empty_memory"
                )
            else:
                selected, trace, _ = pipeline.run(question, vectors[position])
            trace.latency_seconds = time.perf_counter() - started
            run.results.append(
                RecallResult(
                    question=question,
                    passage_ids=[entry.passage_id for entry in selected],
                    passages=[
                        self.fabric.passage_text(entry.passage_id) for entry in selected
                    ],
                    scores=[entry.score for entry in selected],
                    origins=[entry.origin for entry in selected],
                    trace=trace,
                )
            )
        if gold_docs is not None:
            self._score_retrieval(run, gold_docs, config)
        run.summary = summarize_results(run.results)
        return run

    def _score_retrieval(
        self, run: RunOutput, gold_docs: Sequence[Sequence[str]], config: EngramConfig
    ) -> None:
        gold_ids = [[passage_id_for(doc) for doc in docs] for docs in gold_docs]
        pooled, per_example = recall_at_k(
            gold_ids,
            [result.trace.pooled_passages for result in run.results],
            config.retrieval_k_list,
        )
        budget, chains = [], []
        for result, docs, ids, metrics in zip(
            run.results, gold_docs, gold_ids, per_example
        ):
            result.gold_docs = list(docs)
            result.metrics.update(metrics)
            result.metrics["BudgetRecall"] = budget_recall(ids, result.passage_ids)
            result.metrics["CompleteChain"] = complete_chain(ids, result.passage_ids)
            budget.append(result.metrics["BudgetRecall"])
            chains.append(result.metrics["CompleteChain"])
        pooled["BudgetRecall"] = round(sum(budget) / len(budget), 4)
        pooled["CompleteChain"] = round(sum(chains) / len(chains), 4)
        pooled["scene_discrimination"] = scene_discrimination(run.results)
        run.retrieval_metrics = pooled

    # ================================================================== answer generation
    def answer(
        self,
        questions: Union[Sequence[str], RunOutput, Sequence[RecallResult]],
        gold_docs: Optional[Sequence[Sequence[str]]] = None,
        gold_answers: Optional[Sequence[Sequence[str]]] = None,
        variant: Optional[str] = None,
    ) -> RunOutput:
        """Retrieve (unless results are given) and answer from the selected materials."""
        if isinstance(questions, RunOutput):
            run = questions
        elif questions and isinstance(questions[0], RecallResult):
            run = RunOutput(results=list(questions), variant=variant or "full")
        else:
            run = self.recall(list(questions), gold_docs=gold_docs, variant=variant)
        if gold_answers is not None and len(gold_answers) != len(run.results):
            raise ValueError("gold_answers must have one entry per question.")
        config = self._variant_config(
            variant if variant else (run.variant if run.variant != "full" else None)
        )

        answerer = EvidenceAnswerer(
            self.qa_llm, self.prompts, max_tokens=config.qa_max_tokens
        )
        for result in tqdm(run.results, desc="Answering", disable=len(run.results) < 2):
            materials = [
                Material(
                    passage_id=passage_id,
                    content=content,
                    source_id=self.fabric.passage(passage_id).get("source_id"),
                    scenes=self._scene_descriptions(passage_id),
                )
                for passage_id, content in zip(result.passage_ids, result.passages)
            ]
            result.answer, result.response, _ = answerer.answer(
                result.question, ContextualCues.from_dict(result.trace.cues), materials
            )
            result.metrics["SourceSupported"] = float(
                is_source_supported(result.answer, result.passages)
            )

        if gold_answers is not None:
            pooled, per_example = qa_scores(
                gold_answers, [result.answer for result in run.results]
            )
            for result, answers, metrics in zip(run.results, gold_answers, per_example):
                result.gold_answers = list(answers)
                result.metrics.update(metrics)
            pooled["SourceSupported"] = round(
                sum(result.metrics["SourceSupported"] for result in run.results)
                / len(run.results),
                4,
            )
            run.qa_metrics = pooled

        for position, result in enumerate(run.results):
            docs = gold_docs[position] if gold_docs is not None else result.gold_docs
            if docs is None:
                continue
            correct = (
                None
                if result.gold_answers is None
                else result.metrics.get("ExactMatch", 0.0) == 1.0
            )
            result.trace.failure_stage = diagnose_failure(
                result.trace,
                [passage_id_for(doc) for doc in docs],
                correct,
                self.fabric,
                self.sdm if config.enable_sparse_memory else None,
            )
        run.summary = summarize_results(run.results)
        return run

    def _scene_descriptions(self, passage_id: str, limit: int = 4) -> List[str]:
        descriptions = []
        for engram_id in self.fabric.engrams_of(passage_id):
            if not self.fabric.has_engram(engram_id):
                continue
            scene = self.fabric.engram(engram_id).scene
            if not scene.is_empty() and scene.describe() not in descriptions:
                descriptions.append(scene.describe())
            if len(descriptions) >= limit:
                break
        return descriptions

    # ================================================================== inspection and reports
    def memory_report(self) -> Dict[str, Any]:
        """Per-expansion report (Appendix B): engrams, passages, associations, coverage, location load."""
        activations = self.sdm.activation_counts()
        return self.fabric.stats() | {
            "stored_associations": self.sdm.stored_associations(),
            "uncovered_engrams": len(self.sdm.coverage_failures),
            "mean_activation": float(activations.mean()) if activations.size else 0.0,
            "expected_random_activation": expected_activations(
                self.config.address_dim,
                self.config.address_sparsity,
                self.sdm.num_locations,
                self.radius,
            ),
            "location_load": self.sdm.load_distribution(),
            "conflict_groups": len(self.fabric.conflict_groups()),
            "address_settings": self.sdm.identity(),
        }

    def find_conflicts(self) -> List[Dict[str, Any]]:
        """Contradictory statements describing the same scene, retained with their evidence."""
        return self.fabric.conflict_groups()

    def describe_engram(self, engram_id: str) -> Dict[str, Any]:
        payload = dict(self.fabric.engram_payload(engram_id))
        payload["engram_id"] = engram_id
        payload["evidence"] = [
            link.__dict__ for link in self.fabric.evidence_links(engram_id)
        ]
        payload["activated_locations"] = self.sdm.locations_of(engram_id).tolist()
        payload["coverage_failure"] = engram_id in self.sdm.coverage_failures
        return payload

    def address_diagnostic(
        self, max_pairs: int = 2000, seed: int = 0
    ) -> Dict[str, Any]:
        """Semantic similarity versus address overlap on stored engram pairs (Section 4.3)."""
        return address_overlap_diagnostic(
            self.fabric, self.sdm, max_pairs=max_pairs, seed=seed
        )

    def usage_summary(self) -> Dict[str, Dict[str, int]]:
        """Model calls and tokens per purpose, including answer generation."""
        summary = self.llm.usage_summary()
        if self.qa_llm is not self.llm:
            for purpose, values in self.qa_llm.usage_summary().items():
                target = summary.setdefault(purpose, {key: 0 for key in values})
                for key, value in values.items():
                    target[key] = target.get(key, 0) + value
        return summary

    def settings(self) -> Dict[str, Any]:
        """Settings to publish with every run (Appendix B)."""
        return self.config.to_dict() | {
            "resolved_activation_radius": self.radius,
            "working_dir": self.working_dir,
        }

    def reset_memory(self) -> None:
        """Delete the stored memory of this working directory (irreversible)."""
        self.close()
        shutil.rmtree(self.working_dir, ignore_errors=True)

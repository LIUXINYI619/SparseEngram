<h1 align="center">SparseEngram</h1>
<p align="center"><b>Continual Learning for Large Language Models through Sparse Distributed Memory and Contextual Cue Priming</b></p>

SparseEngram is an **external** continual-learning framework: the language model and semantic encoder remain frozen across all stages, while knowledge accumulates in external memory.

- **Ingestion**: source materials → four-field scene engrams → dual-layer memory fabric → sparse distributed memory.
- **Question-driven retrieval**: question → contextual cue priming → semantic selection and recognition → sparse associative recall → ranked supporting passages → answer generation. Optionally, evidence-grounded clues drive another retrieval round.

The project follows HippoRAG's engineering structure, including configuration objects, persistent storage, OpenAI-compatible clients, evaluation workflows, and experiment scripts. Its modules are redesigned and implemented around the paper's mechanisms and terminology rather than copied directly from HippoRAG.

---

## 1. Mapping from HippoRAG

| HippoRAG | SparseEngram | Changes |
|---|---|---|
| `HippoRAG` class (`HippoRAG.py`) | `SparseEngram` class (`SparseEngram.py`) | `index` → `ingest(docs, stage)`, `delete` → `withdraw`, `retrieve` → `recall`, `rag_qa` → `answer`, `get_graph_info` → `memory_report` |
| OpenIE (NER + triples) | `extraction/scene_engram_extractor.py` | Four-field scene engrams: subject, relation, target, and scene. Scene conditions must be grounded in the source passage. |
| Three EmbeddingStores for chunks, entities, and facts | Dual-layer fabric in `memory/memory_fabric.py` | Conceptual context layer + experiential evidence layer + explicit mapping P_i with scene identifiers |
| igraph knowledge graph + synonym edges | `memory/sparse_distributed_memory.py` | Fixed storage locations, Hamming-radius activation A(x), counts C_ji, and loads L_j |
| — | `memory/sparse_address.py` | Sparse address mapping φ: fixed random projection followed by selection of the top s coordinates |
| Fact retrieval + DSPy reranking (recognition memory) | `retrieval/cue_priming.py` + `retrieval/recognition.py` | Contextual cue priming (Equation 5) + language-model recognition restricted to existing identifiers |
| Personalized PageRank | `retrieval/associative_recall.py` | Sparse associative recall with load-normalized support (Equation 7) |
| IRCoT multi-step retrieval | `retrieval/pipeline.py` + `retrieval/clue_extraction.py` | Evidence-grounded clues, an evidence pool deduplicated across rounds, and a shared token budget |
| RAG QA prompts | `retrieval/answer_generation.py` | Respect the question's scene conditions, cite supporting materials, and identify unresolved gaps |
| EM / F1 / Recall@k | `evaluation/` | Additional metrics for budgeted recall, complete-chain recall, scene discrimination, source support, failure attribution, staged retention/acquisition, and address overlap |
| `index_manifest.json` | Memory manifest in `utils/state.py` | Reject incompatible encoder, extractor, or address settings; support explicit address-index rebuilding |
| `StandardRAG` | Ablation variant `neither` | Neither contextual cue priming nor sparse distributed memory |

## 2. Paper Terminology and Code

| Paper | Code |
|---|---|
| Four-field scene engram e_i=(u_i, r_i, v_i, c_i) (Equation 1) | `SceneEngram(subject, relation, target, scene)` |
| Scene item c_i: time, location, event stage, and applicability condition | `SceneItem(time, location, event_stage, condition)` |
| Dual-layer memory fabric | `DualLayerMemoryFabric`: `context` for the conceptual context layer and `evidence` for the experiential evidence layer |
| Mapping P_i and scene identifiers | `fabric.passages_of(engram_id)`, `EvidenceLink(passage_id, scene_id, stage)` |
| z_i = Enc(text(e_i)), x_i = φ(z_i) (Equation 2) | `encoder.encode`, `SparseAddressMapper.map` |
| A(x) = {j : d_H(x, a_j) ≤ ρ} (Equation 3) | `SparseDistributedMemory.activate`, `activation_radius` |
| C_ji ← C_ji + 1 (Equation 4), L_j | `sdm.write`, `sdm.count(j, i)`, `sdm.loads[j]` |
| γ(q), g(q) | `ContextualCues.conditions`, `ContextualCues.confidence` |
| b(γ(q), c_i), λ, prime_i(q) (Equation 5) | `SceneCompatibility.score`, `priming_weight`, `ContextualCuePriming.prime` |
| Candidate budget K, ⌈K/2⌉ + ⌊K/2⌋ with backfilling | `candidate_budget`, `ContextualCuePriming.candidate_pool` |
| R(q), U(q) (Equation 6) | `RoundTrace.recognized`, `sdm.union_activation` |
| support_i(q) (Equation 7) | `sdm.support_scores` |
| d_H = 2(s − \|supp(x) ∩ supp(a)\|) (Equation 8), M·p_ρ | `hamming_distance`, `expected_activations`, `calibrate_radius` |
| Evaluation records (Appendix B) | `RecallTrace` / `RoundTrace` / `memory_report()` |

## 3. Implementation Decisions

The paper specifies the mechanisms and constraints. The implementation makes the following concrete choices:

1. **Ground scene conditions in the source.** Extracted scene conditions must be supported by the passage; years must appear explicitly. Unsupported conditions are dropped and recorded in `IngestionReport.dropped_scene_conditions` rather than inferred from general knowledge.
2. **Validate cue reliability.** Language-model-prepared cues are considered reliable only when grounded in the question and not marked ambiguous. Rule-extracted years take precedence. Unreliable cues are recorded for evaluation but do not affect scores.
3. **Prevent recognition from introducing new facts.** Candidates are presented with short labels `C1..Cn`. Returned labels are mapped to existing identifiers; all other outputs are discarded. Candidates marked as scene conflicts cannot become clues.
4. **Separate repeated ingestion from independent sources.** Reingesting the same engram–source association records a repeat event. An independent source extends P_i without changing C_ji.
5. **Preserve conflicts.** Opposite-polarity statements about the same scene coexist and are reported by `find_conflicts()` rather than silently overwritten.
6. **Withdraw sources explicitly.** Withdrawing a source removes its links from P_i. An engram and its distributed entries are removed only when no supporting source remains.
7. **Calibrate the activation radius automatically.** With `activation_radius=None`, the analytical expression M·p_ρ selects the smallest even radius whose expected activation count reaches `target_activations`.
8. **Attribute failures to the first failing stage.** The categories are `extraction / missing_candidate / recognition / empty_activation / distributed_recall / interference / answer_generation`.
9. **Account for model usage by purpose.** Each call identifies its purpose: extraction, cue preparation, recognition, clue extraction, or answer generation. `usage_summary()` aggregates calls and tokens by purpose.
10. **Provide an offline encoder.** `HashingEncoder` requires neither network access nor model weights and supports tests, smoke runs, and address diagnostics.

## 4. Installation

Use a dedicated Python environment. This project requires `openai>=1.40,<3`, which differs from HippoRAG's dependency range and pinned model stack. Model-weight directories can be shared, while Python environments should be managed separately.

The recorded GPU setup uses Windows and an RTX 4080 SUPER:

```powershell
cd SparseEngram
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -e ".[web,local,nvembed,dev]" -c constraints/gpu-cu124.txt
```

`constraints/gpu-cu124.txt` pins `torch==2.5.1+cu124` and `transformers==4.45.2`, matching the stack used to validate NV-Embed-v2's custom model code. Apply these constraints to keep dependency upgrades from changing the tested CUDA stack.

Optional dependency groups:

| Extra | Purpose |
|---|---|
| `web` | Studio web workbench: OpenAI-compatible API access, FastAPI, and PDF/DOCX parsing |
| `local` | Local encoders through sentence-transformers |
| `nvembed` | NV-Embed-v2 adapter dependencies: PyTorch, Transformers 4.42–4.45, Accelerate, einops, and sentencepiece |
| `dev` | Tests and their dependencies |

NV-Embed-v2's custom model code also requires `datasets`; it is not included in the `nvembed` extra. Use a version compatible with the pinned Hugging Face stack.

Python 3.10 or later is required. Set `OPENAI_API_KEY` when using OpenAI, or enter the key in Studio's settings.

## 5. Quick Start

```python
from sparseengram import SparseEngram

with SparseEngram(save_dir="outputs/demo", llm_name="gpt-4o-mini",
                  encoder_name="text-embedding-3-small") as engram:
    engram.ingest(["Project Atlas\nZhang San was responsible for Project Atlas in 2024."], stage=1)
    engram.ingest(["Project Atlas handover\nIn 2025, Zhang San was no longer responsible "
                   "for Project Atlas. Li Si took over the project."], stage=2)

    run = engram.answer(["Who was responsible for Project Atlas in 2024?"])
    result = run[0]
    print(result.answer)                       # Expected: Zhang San
    print(result.trace.cues["conditions"])     # {'time': '2024'}
    print(result.trace.rounds[0].conflicts)    # Engrams from 2025 are marked as scene conflicts.
    print(engram.memory_report())              # Engrams, passages, associations, coverage, and location loads.
```

Local deployment with an OpenAI-compatible service such as vLLM, SGLang, or Ollama and a sentence-transformers encoder:

```python
from sparseengram import EngramConfig, SparseEngram

config = EngramConfig(save_dir="outputs/local", llm_name="Qwen/Qwen2.5-7B-Instruct",
                      llm_base_url="http://localhost:8000/v1",
                      encoder_name="Transformers/BAAI/bge-m3", llm_json_mode=True)
engram = SparseEngram(config)
```

`encoder_name="hashing"` selects the offline hashing encoder. This removes the encoder's network dependency; language-model operations still use the configured LLM.

## 6. Staged Ingestion, Withdrawal, Conflicts, and Address Rebuilding

```python
report = engram.ingest(docs, stage=3)        # Defaults to the latest stage + 1 when omitted.
report.new_engrams, report.repeated_associations, report.coverage_failures

engram.withdraw([doc_text])                  # Engrams with other supporting sources are retained.
engram.find_conflicts()                      # Contradictory statements about the same scene.
engram.describe_engram(engram_id)            # Four fields, evidence links, activated locations, and coverage status.
engram.address_diagnostic()                  # Semantic similarity versus address overlap (Section 4.3).
engram.rebuild_address_index(num_locations=8192)   # Rewrite all engrams under new address settings.
```

If the address configuration (D, s, M, ρ, or seed), encoder, or extractor differs from the persisted memory, the constructor raises `MemoryConsistencyError`. When only the address configuration changes, set `rebuild_addresses_if_changed=True` to rebuild automatically.

## 7. Running Experiments

```sh
# Built-in sample: the paper's Zhang San / Project example, with 4 ingestion stages and 10 questions.
python main.py --dataset sample

# Main 2x2 comparison and additional ablations.
python main.py --dataset sample --variants full,no_priming,no_sdm,neither,no_recognition,single_round

# Scene-removal ablation: changes stored content and uses a separate memory directory.
python main.py --dataset sample --memory_variant no_scene

# HippoRAG datasets can be used directly.
cp ../hipporag/reproduce/dataset/musique* reproduce/dataset/
python main.py --dataset musique --num_stages 4 --max_questions 200
```

The dataset format matches HippoRAG:

- `reproduce/dataset/<name>_corpus.json`: `title`, `text`, and an optional `stage`.
- `reproduce/dataset/<name>.json`: `question`, `answer`, and `paragraphs` / `supporting_facts` / `contexts`, with optional `task_family` and `cue_group`.

After each ingestion stage, questions whose supporting evidence has arrived are evaluated again. Reports include:

- Overall results, **retention of earlier facts** supported by earlier stages, and **acquisition of new facts** supported by the current stage.
- Results grouped by `task_family` and `cue_group`.
- Per-question traces: cues, semantic and primed rankings, recognition decisions, activated locations, support scores, selected passages, round counts, answers, and failure stages.
- Memory reports after each expansion, model call counts and latency, and address-overlap diagnostics.

Reports are written to `outputs/<dataset>/report_*.json`.

### Ablation Variants (Section 4.2)

| Variant | Setting | Description |
|---|---|---|
| `full` | — | Complete SparseEngram pipeline |
| `no_priming` | `enable_cue_priming=False` | Set the priming adjustment to zero without changing candidate-pool rules. |
| `no_sdm` | `enable_sparse_memory=False` | Access the evidence layer directly from recognized engrams. |
| `neither` | Both disabled | Baseline for the 2×2 design |
| `no_recognition` | `enable_recognition=False` | Use the leading `recognition_fallback_top_k` candidates directly as clues. |
| `single_round` | `max_recall_rounds=1` | Run a single retrieval round. |
| `no_scene` | `use_scene_item=False` | Remove scene items. Requires separate memory; create the configuration with `apply_variant`. |

Retrieval-only variants share the same memory. All variants use the same language model, encoder, source materials, and final evidence-token budget.

## 8. Main Configuration (`EngramConfig`)

| Parameter | Default | Paper notation / meaning |
|---|---|---|
| `address_dim` / `address_sparsity` | 1024 / 32 | D / s |
| `num_locations` | 4096 | M |
| `activation_radius` | `None` (automatic calibration) | ρ |
| `target_activations` | 48 | Expected activation count M·p_ρ for automatic calibration |
| `address_seed` | 7 | Initialization of the projection and storage-location addresses |
| `priming_weight` | 0.2 | λ |
| `cue_preparation` | `"llm"` | Grounding-validated `"llm"` or `"rule"` |
| `candidate_budget` | 24 | K |
| `recall_top_engrams` | 30 | Highest-support engrams supplying passages |
| `max_recall_rounds` | 2 | Maximum number of rounds |
| `evidence_token_budget` | 2400 | Shared token budget for final evidence |
| `max_evidence_passages` | 8 | Maximum number of final evidence passages |
| `use_scene_item` | `True` | Keep scene items; disabling them runs the scene-removal ablation. |
| `drop_ungrounded_scene_conditions` | `True` | Drop scene conditions unsupported by the source passage. |

## 9. Repository Structure

```text
SparseEngram/
├── main.py                         # Staged experiment runner and ablation evaluation.
├── examples/                       # OpenAI, local deployment, staged updates, and paper calculations.
├── reproduce/dataset/              # Sample dataset; also accepts HippoRAG datasets.
├── src/sparseengram/
│   ├── SparseEngram.py             # Ingest, withdraw, recall, answer, and report; supports memory_dir and read-only access.
│   ├── config.py                   # EngramConfig.
│   ├── data_types.py               # SceneEngram, SceneItem, ContextualCues, and evaluation records.
│   ├── ablation.py                 # Main 2x2 comparison and additional ablations.
│   ├── preprocessing.py            # Paragraph/sentence splitting, oversized-sentence fallback, and character offsets.
│   ├── extraction/                 # Four-field scene engram extraction (Appendix A.1).
│   ├── memory/                     # Vectors, dual-layer fabric, sparse addresses, distributed memory, and snapshots.
│   ├── retrieval/                  # Cue priming, recognition, associative recall, clues, evidence, and answers.
│   ├── prompts/                    # Prompt library and five templates (Appendix A).
│   ├── llm/                        # Usage accounting, OpenAI-compatible client, and SQLite cache.
│   ├── encoders/                   # Sentence Transformers, NV-Embed-v2, OpenAI, hashing, and ManagedEncoder.
│   ├── evaluation/                 # Metrics, failure attribution, staged evaluation, and address diagnostics.
│   ├── utils/                      # Text, JSON, hashing, and manifests.
│   └── web/                        # SparseEngram Studio.
│       ├── app.py                  # HTTP API and sparseengram-studio entry point.
│       ├── service.py              # Memory versions, remote LLMs, local encoders, and application operations.
│       ├── jobs.py                 # Serial task queue, progress, cancellation, and restart recovery.
│       ├── documents.py            # TXT/MD/PDF/DOCX parsing and chunking.
│       ├── repository.py           # Documents, passage-source mappings, tasks, and chat history in SQLite.
│       ├── settings.py             # Editable settings and locally stored credentials.
│       └── static/                 # Web interface using native ES modules; no build step required.
└── tests/                          # 71 offline tests using scripted LLMs and a hashing encoder.
```

## 10. Tests

```sh
python -m pytest tests -q
python examples/illustrative_calculation.py   # Reproduce Table 2 and support scores 0.75 / 0.25 from Section 5.2 offline.
```

Core tests cover the Section 5.2 example (Table 2, support scores 0.75/0.25, and Equation 8 distances), the Section 3.5 priming example (0.80/0.45), candidate-pool backfilling, address properties and analytical relationships, empirical activation counts versus M·p_ρ, extraction grounding, JSON repair, repeated ingestion without extra weighting, independent sources extending P_i, withdrawal, conflict preservation, persistence, manifest mismatches and rebuilding, two-round chained recall, all ablation variants, and staged retention/acquisition reports.

Studio tests additionally cover TXT (including GB18030), PDF, and DOCX parsing with chunk offsets; shared stages for batch uploads and automatic stage increments; shared passages surviving document deletion; extracting only changed passages on replacement; partial failures and retries; cancellation preserving the previous memory version; restart recovery of unfinished versions and document states; fallback after current-version corruption; re-encoding without repeated extraction when switching encoders; runtime encoder and retrieval settings; address-index rebuilding; connection tests; memory-exploration endpoints; HTTP security checks and credentials excluded from responses; NV-Embed-v2 instructions and batching; and encoder identity resolution before model loading.

## 11. SparseEngram Studio: Local Web Workbench

The web interface, semantic encoder, and memory storage run locally. The language model is accessed through a remote API.

```mermaid
flowchart TD
    A["Browser: SparseEngram Studio"] --> B["Local FastAPI backend: 127.0.0.1:8765"]
    B --> C["SparseEngram core"]
    C --> D["Local encoder: Sentence Transformers / NV-Embed-v2"]
    C --> E["Local dual-layer memory and sparse address index: version directories"]
    C --> F["Remote LLM API: OpenAI-compatible"]
    B --> G["Local documents, chat history, and tasks: SQLite"]
```

### Start Studio

Double-click `start_studio.bat` in the repository root. Data is stored in `studio_data\`; set `SPARSEENGRAM_HOME` to use another location. Alternatively, run:

```powershell
.venv\Scripts\sparseengram-studio --data-dir D:\SparseEngramData --open      # Or python -m sparseengram.web.
```

Open http://127.0.0.1:8765 and go to the model settings page:

1. **Remote LLM:** Enter the API base URL, model name, and key, or the name of an environment variable containing the key. Run the connection and structured-extraction test. It makes a real model call and checks four-field scene engram output using a built-in example.
2. **Local semantic encoder:** Choose the provider, Hugging Face model name or local directory, device, precision, batch size, maximum length, and whether to load only local files. After saving, the encoder loads as a background task. Status and errors appear in the sidebar and settings page.
3. **Documents and questions:** Upload source files on the document-management page. Once ingestion completes, ask questions on the knowledge-QA page.

The data directory contains:

| Path | Contents |
|---|---|
| `settings.json` | Application settings |
| `secrets.json` | Keys entered in the web interface, stored locally and never returned to the browser |
| `studio.db` | Documents, passage-source mappings, tasks, and chat history |
| `files/` | Original uploaded files |
| `memory/versions/` | Memory versions |
| `llm_cache/` | Model-response cache |

### Main Views

| View | Features |
|---|---|
| Knowledge QA | Questions, answers, chat history, and supporting passages with source documents, page numbers, ingestion stages, document-time notes, scene compatibility, and retrieval origin. Each answer shows remote model calls by purpose and latency. Retrieval-only mode also uses the LLM for cue preparation and candidate recognition; the interface makes this explicit. |
| Document Management | Upload TXT, Markdown, text-based PDF, or DOCX → extract → preview → chunk → ingest → review the report. Includes ingestion stages, document-time notes, retries for failed passages, version replacement, withdrawal, and version history. |
| Memory Explorer | Engram subjects, relations, targets, scene conditions, and supporting passages; activated storage locations and neighboring engrams with the most shared locations; contextual conflicts; memory versions; and semantic-similarity versus address-overlap diagnostics. |
| Runtime Diagnostics | Full per-question traces: accepted/rejected contextual cues, semantic versus primed rankings per round, candidate pools, recognition and conflicts, activated locations, support scores, newly retrieved passages, stopping reasons, model usage by purpose, and side-by-side retrieval-variant comparisons. |

### Reliability

- **Serial tasks:** Ingestion, withdrawal, replacement, index rebuilding, re-encoding, and model loading run through a background queue. Memory mutations do not overlap. The interface supports progress, cancellation, and retries.
- **Version directories and commit markers:** Each write starts from a hard-linked copy of the current version. Core persistence writes temporary files and replaces them, preserving old versions. After the operation, the new version is reopened and validated, `COMMIT.json` is written, and `CURRENT` is switched. Failed, canceled, or interrupted tasks leave the previous complete version active. Startup discards uncommitted directories and falls back to a previous complete version if current-version validation fails. The latest three versions are retained by default.
- **Separate reads and writes:** Questions use a read-only instance of the committed version via `SparseEngram(..., read_only=True)`. Questions remain available during ingestion, and readers switch only after a new version is committed.
- **Source mappings:** A passage can belong to multiple documents. Withdrawing a document removes only passages without other document references. Engrams are removed only when no source remains. Replacement reuses unchanged passages without repeated extraction calls.
- **Explicit failure states:** Documents distinguish ready, partially failed, and failed states. Only failed passages need to be retried.
- **Separate ingestion stages from factual time:** A stage represents arrival order. Document-time notes are metadata; upload timestamps are not treated as event times. Factual time conditions must be extracted from and grounded in the source.
- **Model changes:** Remote LLM changes take effect immediately, with extraction provenance recorded per passage. Switching encoder models changes the vector space and requires re-encoding memory: load the new model, reuse extracted engrams, re-encode all materials, validate, and switch versions. Device, precision, or batch-size changes only require reloading.
- **Local access:** The service binds to loopback addresses, rejects non-local Host headers to prevent DNS rebinding, and requires a custom header on mutating requests to reject cross-site form submissions.

### Local Encoders and NV-Embed-v2

| Provider | Purpose |
|---|---|
| `sentence-transformers` | Default: `BAAI/bge-m3`, supporting Chinese and English, with about 2.3 GB of GPU memory use in the recorded setup. Supports local directories, revisions, devices, precision, maximum length, cache directories, local-only loading, and query instructions. |
| `nvembed` | Dedicated NV-Embed-v2 adapter: custom-code loading, `Instruct: …\nQuery: ` prefixes for questions, no prefix for documents, batched encoding, and L2 normalization. |
| `hashing` | Offline tests and debugging |
| `openai` | OpenAI-compatible remote embedding API |

The model name `nvidia/NV-Embed-v2` automatically selects the NV adapter. Local directories are detected from the architecture in `config.json`.

NV-Embed-v2 has approximately 7.9 billion parameters, requiring about 15.7 GB for float16 weights alone and leaving insufficient headroom on a 16 GB GPU. In automatic mode, the adapter budgets GPU weights from the **currently available GPU memory minus 2 GiB**. It consults `nvidia-smi` alongside CUDA-reported availability on Windows to account for other applications. Remaining layers stay in system memory and are transferred for execution. Exceeding physical GPU capacity can trigger Windows shared-memory paging and severely reduce throughput. The GPU-weight memory limit can also be set manually. The custom model code requires Transformers 4.42–4.45 and `datasets`.

Recorded results on an RTX 4080 SUPER, with other applications using approximately 3.9 GB of GPU memory:

- NV-Embed-v2 loaded in 10–14 seconds, with 20 layers on the GPU and 15 in system memory.
- At maximum length 512 and batch size 4, throughput was approximately 4.8 passages/second, peak GPU memory was 10.3 GiB, and encoding one question took approximately 0.65 seconds.
- Batch size 16 did not improve throughput and increased peak GPU memory to 14.4 GiB; batch size 4 was preferable on this machine.
- For comparison, `BAAI/bge-m3` reached approximately 280 passages/second with around 2.3 GB of GPU memory use in the recorded benchmark.

These measurements depend on hardware, text length, settings, and other running applications.

The recorded machine uses `HF_HOME=D:\hf_cache` for model caching. On Windows without Developer Mode, symbolic-link creation may be unavailable; Hugging Face caching can fall back to storing files directly.

### Recorded Validation

- All 71 offline tests passed using a scripted LLM and hashing encoder.
- Five application views were checked in a headless browser with real data.
- The recorded environment used PyTorch 2.5.1+cu124, Transformers 4.45.2, and sentence-transformers 5.7.0. `BAAI/bge-m3` loaded in float32 on an RTX 4080 SUPER in approximately 5 seconds, used approximately 2.3 GB of GPU memory, and reached approximately 280 passages/second. Remote `gpt-4o-mini` passed connection and structured-extraction tests. Sample documents were ingested across three stages without failures; year-specific questions (2024 / 2025) and a two-step relation-chain question were answered correctly. Memory reloaded successfully after a restart.
- NV-Embed-v2 weights were downloaded to `D:\hf_cache` and checked against their published SHA-256 hashes. The project's adapter loaded and encoded on the GPU, and retrieval rankings were checked. Throughput and GPU memory measurements are listed above.

## 12. Notes

- The paper presents a methodological framework; empirical effectiveness still requires validation. This implementation provides the pipeline and evaluation protocol without assuming experimental conclusions.
- `SourceSupported` is a lexical proxy checking whether the answer occurs in selected materials. Complex answers still require the blind evaluation described in the paper.
- When `chunk_token_size` is enabled, gold documents must match the resulting passages for retrieval metrics to be meaningful.
- HippoRAG's dedicated Bedrock/Azure clients, Qdrant/Chroma/Milvus backends, and MCP server are not included. Other model services can be accessed through OpenAI-compatible gateways.

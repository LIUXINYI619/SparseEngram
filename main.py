"""Experiment runner for SparseEngram (Section 4).

Datasets live in ``reproduce/dataset/<name>_corpus.json`` and
``reproduce/dataset/<name>.json`` and use the same formats as HippoRAG's
reproduce folder, so MuSiQue / 2Wiki / HotpotQA files can be copied over.
Corpus entries may carry a ``stage``; questions may carry ``task_family`` and
``cue_group`` for per-group reporting.

Examples
    python main.py --dataset sample
    python main.py --dataset musique --num_stages 4 --variants full,no_priming,no_sdm,neither
    python main.py --dataset sample --memory_variant no_scene
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sparseengram import (
    ALL_VARIANTS,
    EngramConfig,
    SparseEngram,
    apply_variant,
)  # noqa: E402
from sparseengram.ablation import is_memory_variant  # noqa: E402
from sparseengram.evaluation import (
    assign_evidence_stages,
    run_staged_evaluation,
)  # noqa: E402
from sparseengram.utils.json_utils import atomic_write_json  # noqa: E402


# ---------------------------------------------------------------------- dataset loading
def document_text(entry: dict) -> str:
    return f"{entry['title']}\n{entry['text']}" if entry.get("title") else entry["text"]


def gold_documents(sample: dict, dataset: str) -> List[str]:
    if "supporting_facts" in sample:
        titles = {fact[0] for fact in sample["supporting_facts"]}
        separator = "" if dataset.startswith("hotpotqa") else " "
        docs = [
            f"{title}\n{separator.join(sentences)}"
            for title, sentences in sample["context"]
            if title in titles
        ]
    elif "contexts" in sample:
        docs = [
            f"{item['title']}\n{item['text']}"
            for item in sample["contexts"]
            if item.get("is_supporting")
        ]
    elif "paragraphs" in sample:
        docs = [
            f"{item['title']}\n{item.get('text', item.get('paragraph_text', ''))}"
            for item in sample["paragraphs"]
            if item.get("is_supporting", True)
        ]
    else:
        raise KeyError("supporting documents")
    return list(dict.fromkeys(docs))


def gold_answers(sample: dict) -> List[str]:
    answer = sample.get("answer", sample.get("gold_ans", sample.get("reference")))
    if answer is None:
        raise ValueError(f"Sample {sample.get('id')} has no answer field.")
    answers = [answer] if isinstance(answer, str) else list(answer)
    answers.extend(sample.get("answer_aliases", []))
    return list(dict.fromkeys(str(item) for item in answers))


def assign_stages(
    corpus: List[dict], num_stages: Optional[int]
) -> Dict[int, List[str]]:
    """Use annotated stages when present; otherwise split the corpus into contiguous partitions."""
    if num_stages is None and all("stage" in entry for entry in corpus):
        stages: Dict[int, List[str]] = {}
        for entry in corpus:
            stages.setdefault(int(entry["stage"]), []).append(document_text(entry))
        return dict(sorted(stages.items()))
    num_stages = max(1, num_stages or 1)
    size = -(-len(corpus) // num_stages)
    return {
        index
        + 1: [
            document_text(entry) for entry in corpus[index * size : (index + 1) * size]
        ]
        for index in range(num_stages)
        if corpus[index * size : (index + 1) * size]
    }


# ---------------------------------------------------------------------- arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SparseEngram staged continual-learning experiments"
    )
    parser.add_argument(
        "--dataset", default="sample", help="Dataset name under reproduce/dataset"
    )
    parser.add_argument("--llm_name", default="gpt-4o-mini")
    parser.add_argument(
        "--llm_base_url",
        default=None,
        help="OpenAI-compatible endpoint (vLLM, SGLang, Ollama, gateways)",
    )
    parser.add_argument(
        "--encoder_name",
        default="text-embedding-3-small",
        help="Embedding model; 'hashing' runs offline; 'Transformers/<model>' uses sentence-transformers",
    )
    parser.add_argument("--encoder_base_url", default=None)
    parser.add_argument(
        "--save_dir", default=None, help="Defaults to outputs/<dataset>"
    )
    parser.add_argument(
        "--num_stages",
        type=int,
        default=None,
        help="Split the corpus into this many ingestion stages (default: annotated stages or 1)",
    )
    parser.add_argument(
        "--variants",
        default="full,no_priming,no_sdm,neither",
        help=f"Comma-separated retrieval variants from {', '.join(ALL_VARIANTS)}",
    )
    parser.add_argument(
        "--memory_variant",
        default=None,
        choices=["no_scene"],
        help="Build a separate memory for a memory-changing ablation",
    )
    parser.add_argument(
        "--retrieval_only", action="store_true", help="Skip answer generation"
    )
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument("--max_recall_rounds", type=int, default=None)
    parser.add_argument("--candidate_budget", type=int, default=None)
    parser.add_argument("--priming_weight", type=float, default=None)
    parser.add_argument("--evidence_token_budget", type=int, default=None)
    parser.add_argument("--num_locations", type=int, default=None)
    parser.add_argument("--address_dim", type=int, default=None)
    parser.add_argument("--address_sparsity", type=int, default=None)
    parser.add_argument("--activation_radius", type=int, default=None)
    parser.add_argument("--address_seed", type=int, default=None)
    parser.add_argument("--cue_preparation", choices=["llm", "rule"], default=None)
    parser.add_argument(
        "--diagnostic_pairs",
        type=int,
        default=2000,
        help="Engram pairs for the address-overlap diagnostic (0 disables it)",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace, save_dir: str) -> EngramConfig:
    settings = dict(
        save_dir=save_dir,
        dataset=args.dataset,
        llm_name=args.llm_name,
        llm_base_url=args.llm_base_url,
        encoder_name=args.encoder_name,
        encoder_base_url=args.encoder_base_url,
    )
    for name in (
        "max_recall_rounds",
        "candidate_budget",
        "priming_weight",
        "evidence_token_budget",
        "num_locations",
        "address_dim",
        "address_sparsity",
        "activation_radius",
        "address_seed",
        "cue_preparation",
    ):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    config = EngramConfig(**settings)
    return apply_variant(config, args.memory_variant) if args.memory_variant else config


# ---------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if Path(args.dataset).name != args.dataset:
        raise ValueError("--dataset must be a name, not a path.")
    variants = [name.strip() for name in args.variants.split(",") if name.strip()]
    for name in variants:
        if name not in ALL_VARIANTS or is_memory_variant(name):
            raise ValueError(
                f"{name!r} is not a retrieval variant; use --memory_variant for memory-changing ablations."
            )

    dataset_dir = PROJECT_ROOT / "reproduce" / "dataset"
    with open(dataset_dir / f"{args.dataset}_corpus.json", encoding="utf-8") as handle:
        corpus = json.load(handle)
    with open(dataset_dir / f"{args.dataset}.json", encoding="utf-8") as handle:
        samples = json.load(handle)
    if args.max_questions:
        samples = samples[: args.max_questions]

    stage_docs = assign_stages(corpus, args.num_stages)
    doc_stage = {doc: stage for stage, docs in stage_docs.items() for doc in docs}
    question_items = []
    for sample in samples:
        item = {
            "question": sample["question"],
            "answers": gold_answers(sample),
            "gold_docs": gold_documents(sample, args.dataset),
        }
        for key in ("task_family", "cue_group", "id"):
            if key in sample:
                item[key] = sample[key]
        question_items.append(item)
    staged_questions = assign_evidence_stages(question_items, doc_stage)
    skipped = len(question_items) - len(staged_questions)
    if skipped:
        logging.warning(
            "%d questions have no supporting document in the corpus and are skipped.",
            skipped,
        )

    save_dir = args.save_dir or str(PROJECT_ROOT / "outputs" / args.dataset)
    config = build_config(args, save_dir)
    started = time.perf_counter()
    with SparseEngram(config) as engram:
        report = run_staged_evaluation(
            engram,
            stage_docs,
            staged_questions,
            variants=[None if name == "full" else name for name in variants],
            generate_answers=not args.retrieval_only,
        )
        report["settings"] = engram.settings()
        report["memory_variant"] = args.memory_variant
        report["final_memory"] = engram.memory_report()
        report["model_usage"] = engram.usage_summary()
        if args.diagnostic_pairs > 0:
            report["address_diagnostic"] = engram.address_diagnostic(
                max_pairs=args.diagnostic_pairs
            )
        report["seconds"] = time.perf_counter() - started

    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(
        save_dir,
        f"report_{args.memory_variant or 'memory-full'}_{time.strftime('%Y%m%d-%H%M%S')}.json",
    )
    atomic_write_json(output_path, report, indent=2)
    final_stage = report["stages"][-1] if report["stages"] else {}
    for variant, payload in final_stage.get("variants", {}).items():
        summary = payload["summary"]["all"]
        print(
            f"[stage {final_stage['stage']}] {variant:>14}: "
            + ", ".join(
                f"{key}={value}"
                for key, value in summary.items()
                if isinstance(value, float)
            )
        )
    print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()

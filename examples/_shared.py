"""Materials and questions shared by the demos (the paper's running example)."""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

# Materials arrive in stages D1, D2, D3.
STAGES = {
    1: [
        "Project Atlas\nProject Atlas is a logistics platform commissioned by Orion Logistics. Zhang San was responsible for Project Atlas in 2024.",
        "Orion Logistics\nOrion Logistics is a freight company headquartered in Hangzhou. It was founded in 2009 by Chen Yu.",
    ],
    2: [
        "Project Atlas handover\nIn 2025, Zhang San was no longer responsible for Project Atlas. Li Si took over the project during the deployment phase.",
    ],
    3: [
        "Li Si\nBefore joining Project Atlas, Li Si worked at Nimbus Labs, a research institute in Nanjing.",
    ],
}

QUESTIONS = [
    "Who was responsible for Project Atlas in 2024?",
    "Who was responsible for Project Atlas in 2025?",
    "Who is responsible for Project Atlas?",
    "In which city is the company that commissioned Project Atlas headquartered?",
    "Where did the person who took over Project Atlas in 2025 work before joining it?",
]

ANSWERS = [
    ["Zhang San"],
    ["Li Si"],
    ["Zhang San in 2024 and Li Si in 2025", "Li Si"],
    ["Hangzhou"],
    ["Nimbus Labs"],
]


def print_run(run) -> None:
    for result in run:
        print(f"\nQ: {result.question}")
        print(
            f"   cues: {result.trace.cues.get('conditions')}  rounds: {result.trace.round_count}  stop: {result.trace.stop_reason}"
        )
        for passage, score, origin in zip(
            result.passages, result.scores, result.origins
        ):
            print(f"   [{origin:>11} {score:.4f}] {passage.splitlines()[0]}")
        if result.answer is not None:
            print(f"   A: {result.answer}")
    if run.qa_metrics:
        print("\nQA metrics:", run.qa_metrics)
    if run.retrieval_metrics:
        print(
            "Retrieval metrics:",
            {
                key: value
                for key, value in run.retrieval_metrics.items()
                if key != "scene_discrimination"
            },
        )

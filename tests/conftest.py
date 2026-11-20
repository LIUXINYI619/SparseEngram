import os
import sys

import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fakes import ScriptedLLM  # noqa: E402
from sparseengram import EngramConfig  # noqa: E402
from sparseengram.encoders import HashingEncoder  # noqa: E402


def scene(time=None, location=None, event_stage=None, condition=None):
    return {
        "time": time,
        "location": location,
        "event_stage": event_stage,
        "condition": condition,
    }


P1 = "In 2024, Zhang San was responsible for Project Atlas."
P2 = "In 2025, Zhang San was no longer responsible for Project Atlas, and Li Si took over the project."
P3 = "Project Atlas was commissioned by Orion Logistics."
P4 = "Orion Logistics is headquartered in Hangzhou."
P5 = "In 2024, Wang Wu led Project Boreal in Shenzhen."
P6 = "Project Boreal received a safety award."
P7 = "According to its annual report, Orion Logistics is headquartered in Hangzhou."
P8 = "Some reports claim that Zhang San was not responsible for Project Atlas in 2024."

EXTRACTION = {
    P1: [
        {
            "subject": "Zhang San",
            "relation": "was responsible for",
            "target": "Project Atlas",
            "scene": scene(time="2024"),
        }
    ],
    P2: [
        {
            "subject": "Zhang San",
            "relation": "was not responsible for",
            "target": "Project Atlas",
            "scene": scene(time="2025"),
        },
        {
            "subject": "Li Si",
            "relation": "was responsible for",
            "target": "Project Atlas",
            "scene": scene(time="2025"),
        },
    ],
    P3: [
        {
            "subject": "Project Atlas",
            "relation": "was commissioned by",
            "target": "Orion Logistics",
            "scene": scene(),
        }
    ],
    P7: [
        {
            "subject": "Orion Logistics",
            "relation": "is headquartered in",
            "target": "Hangzhou",
            "scene": scene(),
        }
    ],
    P4: [
        {
            "subject": "Orion Logistics",
            "relation": "is headquartered in",
            "target": "Hangzhou",
            "scene": scene(),
        }
    ],
    P5: [
        {
            "subject": "Wang Wu",
            "relation": "led",
            "target": "Project Boreal",
            "scene": scene(time="2024", location="Shenzhen"),
        }
    ],
    # The year 2019 is not stated in P6, so it must be dropped as ungrounded.
    P6: [
        {
            "subject": "Project Boreal",
            "relation": "received",
            "target": "a safety award",
            "scene": scene(time="2019"),
        }
    ],
    P8: [
        {
            "subject": "Zhang San",
            "relation": "was not responsible for",
            "target": "Project Atlas",
            "scene": scene(time="2024"),
        }
    ],
}

Q_2024 = "Who was responsible for Project Atlas in 2024?"
Q_2025 = "Who was responsible for Project Atlas in 2025?"
Q_CHAIN = "In which city is the company that commissioned Project Atlas headquartered?"

ANSWERS = {Q_2024: "Zhang San", Q_2025: "Li Si", Q_CHAIN: "Hangzhou"}
CLUE_RULES = {"commissioned by Orion Logistics": "Orion Logistics"}


def make_config(save_dir, **overrides) -> EngramConfig:
    settings = dict(
        save_dir=str(save_dir),
        llm_name="scripted",
        encoder_name="hashing",
        hashing_encoder_dim=512,
        address_dim=256,
        address_sparsity=16,
        num_locations=512,
        target_activations=16,
        extraction_max_workers=2,
    )
    settings.update(overrides)
    return EngramConfig(**settings)


@pytest.fixture
def scripted_llm():
    return ScriptedLLM(EXTRACTION, answers=ANSWERS, clue_rules=CLUE_RULES)


@pytest.fixture
def encoder():
    return HashingEncoder(dim=512)

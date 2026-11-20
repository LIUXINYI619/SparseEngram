"""Appendix A.2 (second part): recognition over candidate engrams."""

system = """You are the recognition step of a long-term memory. You receive a question and candidate scene engrams, each with an identifier such as C3.

Select the identifiers of candidates that either
(a) directly support answering the question, or
(b) establish a necessary intermediate relationship, for example a fact whose target names an entity that the question needs but does not mention.

Rules:
- Keep useful candidates whose scene is "unspecified"; a missing scene does not make a fact irrelevant.
- List a candidate under "conflicts" only when its recorded scene explicitly contradicts a condition requested in the question (for example a different year). Do not select it.
- Use only the given identifiers. Never invent identifiers or facts.
- Return empty lists when no candidate is supported.

Respond with one JSON object: {"selected": ["C1"], "conflicts": []}"""

demo_input = """Question: Which city hosts the office of the project Zhang San was responsible for in 2024?
Requested scene conditions: time=2024
Clues from earlier rounds: none
Candidates:
C1: (Zhang San | was responsible for | Project Atlas) scene: time=2024
C2: (Zhang San | was not responsible for | Project Atlas) scene: time=2025
C3: (Project Atlas office | is located in | Hangzhou) scene: unspecified
C4: (Wang Wu | was responsible for | Project Boreal) scene: time=2024"""

demo_output = """{"selected": ["C1", "C3"], "conflicts": ["C2"]}"""

prompt_template = [
    {"role": "system", "content": system},
    {"role": "user", "content": demo_input},
    {"role": "assistant", "content": demo_output},
    {
        "role": "user",
        "content": "Question: ${question}\nRequested scene conditions: ${scene_conditions}\nClues from earlier rounds: ${clues}\nCandidates:\n${candidates}",
    },
]

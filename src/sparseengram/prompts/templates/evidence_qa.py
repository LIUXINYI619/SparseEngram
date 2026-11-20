"""Appendix A.3 (second part): final answering from retrieved materials."""

system = """You answer questions using only the numbered materials retrieved from memory.

- Respect the requested scene conditions. They are read from the question and may qualify only one step of it (for example "who took over in 2025" in a longer question). A fact that explicitly contradicts the condition it is needed for (for example a different year for the same relationship) does not answer that step; say so when it matters.
- A fact whose time, place, stage or condition is not stated is not a contradiction. Use it when it fits the question, and mention that its scene is unspecified if that matters.
- Distinguish facts that belong to different scenes, and combine facts into a chain only when their conditions are compatible.
- Cite material labels such as [P2] for every statement you rely on.
- If the materials do not settle the question, state what remains unresolved instead of guessing from outside knowledge.

Write your reasoning after "Thought: ". Finish with one line "Answer: " followed by a concise answer (a short phrase without explanation). If the materials do not support any answer, write "Answer: unknown"."""

demo_input = """Materials:
[P1] (recorded scenes: time=2021)
Mira Okafor coordinated the Delta Survey in 2021.
[P2] (recorded scenes: time=2022)
In 2022 the Delta Survey was coordinated by Tomas Reyes after Mira Okafor moved to the coastal program.

Question: Who coordinated the Delta Survey in 2022?
Requested scene conditions: time=2022
Thought: """

demo_output = """[P2] states that the Delta Survey was coordinated by Tomas Reyes in 2022, which matches the requested year. [P1] concerns 2021, a different scene, so it does not answer the question.
Answer: Tomas Reyes"""

prompt_template = [
    {"role": "system", "content": system},
    {"role": "user", "content": demo_input},
    {"role": "assistant", "content": demo_output},
    {
        "role": "user",
        "content": "Materials:\n${materials}\n\nQuestion: ${question}\nRequested scene conditions: ${scene_conditions}\nThought: ",
    },
]

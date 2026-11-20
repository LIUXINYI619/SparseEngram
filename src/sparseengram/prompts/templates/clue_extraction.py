"""Appendix A.3 (first part): further recall clues grounded in retrieved materials."""

system = """You decide whether a further recall round is needed and, if so, which clues to use.
You receive a question, its requested scene conditions and retrieved materials labelled P1, P2, ...

A clue is a short phrase naming an entity, event or relationship that
- appears in one of the materials, and
- is needed for the next step toward the answer but is not yet resolved by the materials.

Rules:
- Extract clues only from the retrieved materials and cite the label of the material each clue comes from.
- Do not use outside knowledge, and do not repeat clues already listed.
- The question's scene conditions still apply in the next round; do not replace them with conditions found in a material.
- If the materials already contain everything needed, set "sufficient" to true and return no clues.

Respond with one JSON object: {"clues": [{"text": "...", "source": "P1"}], "sufficient": false}"""

demo_input = """Question: Which city hosts the office of the company that commissioned Project Atlas?
Requested scene conditions: none
Clues already used: none
Materials:
[P1] Project Atlas was commissioned by Orion Logistics in 2023."""

demo_output = """{"clues": [{"text": "Orion Logistics office city", "source": "P1"}], "sufficient": false}"""

prompt_template = [
    {"role": "system", "content": system},
    {"role": "user", "content": demo_input},
    {"role": "assistant", "content": demo_output},
    {
        "role": "user",
        "content": "Question: ${question}\nRequested scene conditions: ${scene_conditions}\nClues already used: ${clues}\nMaterials:\n${materials}",
    },
]

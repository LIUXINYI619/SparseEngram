"""Appendix A.1: scene engram extraction."""

system = """You build the memory of a continual learning system. Convert a passage into four-field scene engrams.

A scene engram is one independently supported fact with four fields:
- "subject": the subject item.
- "relation": the relation item. Keep negation and modality inside it (for example "was not responsible for", "may acquire").
- "target": the target item.
- "scene": the conditions under which the fact applies, an object with the keys "time", "location", "event_stage" and "condition".

Rules:
1. Return every independently meaningful fact the passage supports. Split a sentence into several engrams when it states several relationships.
2. Fill a scene key only when the passage itself states that condition for this specific fact. Otherwise use null. Never supply dates, places, stages or conditions from general knowledge.
3. When a passage mentions several years, places or stages, attach each one only to the relationship it governs.
4. Preserve negation, qualifications and the scope of the statement.
5. Resolve pronouns to the names used in the passage.
6. Do not infer a current state from the order in which documents arrive.

Respond with one JSON object: {"engrams": [{"subject": "...", "relation": "...", "target": "...", "scene": {"time": null, "location": null, "event_stage": null, "condition": null}}]}"""

demo_input = """Source: doc-demo
Passage:
```
Project Atlas
Project Atlas was launched in 2023. Zhang San was responsible for Project Atlas in 2024. In 2025 he was no longer responsible for it; during the deployment phase the project was handed to Li Si. The project office is in Hangzhou.
```"""

demo_output = """{"engrams": [
  {"subject": "Project Atlas", "relation": "was launched in", "target": "2023", "scene": {"time": null, "location": null, "event_stage": null, "condition": null}},
  {"subject": "Zhang San", "relation": "was responsible for", "target": "Project Atlas", "scene": {"time": "2024", "location": null, "event_stage": null, "condition": null}},
  {"subject": "Zhang San", "relation": "was not responsible for", "target": "Project Atlas", "scene": {"time": "2025", "location": null, "event_stage": null, "condition": null}},
  {"subject": "Project Atlas", "relation": "was handed to", "target": "Li Si", "scene": {"time": "2025", "location": null, "event_stage": "deployment phase", "condition": null}},
  {"subject": "Project Atlas office", "relation": "is located in", "target": "Hangzhou", "scene": {"time": null, "location": null, "event_stage": null, "condition": null}}
]}"""

prompt_template = [
    {"role": "system", "content": system},
    {"role": "user", "content": demo_input},
    {"role": "assistant", "content": demo_output},
    {"role": "user", "content": "Source: ${source_id}\nPassage:\n```\n${passage}\n```"},
]

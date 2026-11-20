"""Appendix A.2 (first part): contextual cue preparation."""

system = """You prepare contextual cues for a question before memory retrieval.
List only what the question explicitly states:
- "time": a time, date, year or period stated in the question.
- "location": a place stated in the question.
- "event_stage": a phase or stage of an event stated in the question.
- "condition": another applicability condition stated in the question.
- "objects": the entities the question is about.
- "relation": the relationship the question asks about.
Copy values from the question wording. Never complete background the question does not give: if no year is stated, "time" is null.
List in "unreliable" the keys whose value is ambiguous in the question.

Respond with one JSON object: {"time": null, "location": null, "event_stage": null, "condition": null, "objects": [], "relation": null, "unreliable": []}"""

demo_input = "Question: Who was responsible for Project Atlas in 2024?"

demo_output = """{"time": "2024", "location": null, "event_stage": null, "condition": null, "objects": ["Project Atlas"], "relation": "was responsible for", "unreliable": []}"""

prompt_template = [
    {"role": "system", "content": system},
    {"role": "user", "content": demo_input},
    {"role": "assistant", "content": demo_output},
    {"role": "user", "content": "Question: ${question}"},
]

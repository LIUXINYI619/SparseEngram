"""Registry of chat prompt templates.

Each module listed in ``TEMPLATE_MODULES`` defines ``prompt_template``: a list
of ``{"role": ..., "content": ...}`` messages whose contents use ``${name}``
placeholders (``string.Template`` syntax). Custom templates can be registered
at runtime with :meth:`PromptLibrary.register`.
"""

import importlib
from copy import deepcopy
from string import Template
from typing import Dict, List

TEMPLATE_MODULES = (
    "scene_engram_extraction",
    "cue_preparation",
    "engram_recognition",
    "clue_extraction",
    "evidence_qa",
)


class PromptLibrary:
    def __init__(self) -> None:
        self._templates: Dict[str, List[Dict[str, Template]]] = {}
        for name in TEMPLATE_MODULES:
            module = importlib.import_module(f".templates.{name}", package=__package__)
            self.register(name, module.prompt_template)

    def register(self, name: str, messages: List[Dict[str, str]]) -> None:
        if not isinstance(messages, list) or not all(
            isinstance(m, dict) and {"role", "content"} <= set(m) for m in messages
        ):
            raise TypeError(
                f"Prompt template {name!r} must be a list of role/content messages."
            )
        self._templates[name] = [
            {
                "role": message["role"],
                "content": (
                    message["content"]
                    if isinstance(message["content"], Template)
                    else Template(message["content"])
                ),
            }
            for message in deepcopy(messages)
        ]

    def names(self) -> List[str]:
        return sorted(self._templates)

    def has(self, name: str) -> bool:
        return name in self._templates

    def render(self, name: str, **values) -> List[Dict[str, str]]:
        if name not in self._templates:
            raise KeyError(f"Unknown prompt template {name!r}.")
        try:
            return [
                {
                    "role": message["role"],
                    "content": message["content"].substitute(**values),
                }
                for message in self._templates[name]
            ]
        except KeyError as exc:
            raise ValueError(
                f"Prompt template {name!r} is missing a value for {exc}."
            ) from exc

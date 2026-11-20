import logging
from collections.abc import Mapping
from typing import Any, Dict

_SECRET_KEYS = {"api_key", "token", "password", "secret", "authorization"}


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def redact_mapping(mapping: Mapping) -> Dict[str, Any]:
    """Return a copy of ``mapping`` that is safe to log."""
    redacted = {}
    for key, value in mapping.items():
        lowered = str(key).lower()
        if value and (
            lowered in _SECRET_KEYS
            or lowered.endswith(("_api_key", "_token", "_secret", "_password"))
        ):
            redacted[key] = "***"
        elif isinstance(value, Mapping):
            redacted[key] = redact_mapping(value)
        else:
            redacted[key] = value
    return redacted

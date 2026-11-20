"""Robust JSON parsing for model output and atomic persistence helpers."""

import io
import json
import os
from typing import Any, Optional

import numpy as np


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        stripped = (
            stripped[first_newline + 1 :] if first_newline != -1 else stripped[3:]
        )
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()


def _scan_structure(text: str):
    """Return the open-bracket stack at the end of ``text``, whether a string is open,
    and the (position, stack) of every comma outside strings."""
    stack = []
    commas = []
    in_string = False
    escaped = False
    for position, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            stack.append(ch)
        elif (
            ch in "]}"
            and stack
            and ((ch == "]" and stack[-1] == "[") or (ch == "}" and stack[-1] == "{"))
        ):
            stack.pop()
        elif ch == ",":
            commas.append((position, tuple(stack)))
    return stack, in_string, commas


def close_truncated_json(text: str) -> str:
    """Close a JSON document cut off at the model's token limit.

    The document is cut at the last comma that separates items of a list, so
    a half-generated record is discarded instead of being kept with missing
    fields; the remaining brackets are then closed.
    """
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    _, _, commas = _scan_structure(text)
    list_commas = [position for position, stack in commas if stack and stack[-1] == "["]
    if list_commas:
        text = text[: list_commas[-1]]
    elif commas:
        text = text[: commas[-1][0]]
    stack, in_string, _ = _scan_structure(text)
    if in_string:
        text += '"'
    closing = {"[": "]", "{": "}"}
    return text + "".join(closing[opener] for opener in reversed(stack))


def extract_json_object(text: str, required_key: Optional[str] = None) -> dict:
    """Return the first JSON object in ``text`` (optionally one containing ``required_key``)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Model response is empty.")
    candidate = strip_code_fences(text)
    for attempt in (candidate, close_truncated_json(candidate)):
        try:
            payload = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and (
            required_key is None or required_key in payload
        ):
            return payload
    decoder = json.JSONDecoder()
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and (
            required_key is None or required_key in payload
        ):
            return payload
    key_note = f" containing {required_key!r}" if required_key else ""
    raise ValueError(f"Model response does not contain a JSON object{key_note}.")


def read_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_replace(path: str, payload: bytes) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    try:
        with open(temporary, "wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: str, payload: Any, indent: Optional[int] = None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=indent, default=_json_default)
    _atomic_replace(path, text.encode("utf-8"))


def atomic_save_npy(path: str, array: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    _atomic_replace(path, buffer.getvalue())


def atomic_save_npz(path: str, **arrays: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer, **{key: np.asarray(value) for key, value in arrays.items()}
    )
    _atomic_replace(path, buffer.getvalue())


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

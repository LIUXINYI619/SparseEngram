"""Stable identifiers for passages, engrams and scenes.

Python's built-in ``hash`` is salted per process, so every persisted identifier
is derived from an MD5 digest instead. Identifiers are immutable once written.
"""

from hashlib import md5

PASSAGE_PREFIX = "passage-"
ENGRAM_PREFIX = "engram-"
SCENE_PREFIX = "scene-"
SOURCE_PREFIX = "source-"


def stable_hash(content: str, prefix: str = "") -> str:
    """Return ``prefix`` followed by the MD5 hex digest of ``content``."""
    return prefix + md5(content.encode("utf-8")).hexdigest()


def passage_id_for(content: str) -> str:
    """Identifier of a passage in the experiential evidence layer."""
    return stable_hash(content, PASSAGE_PREFIX)

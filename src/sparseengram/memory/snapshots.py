"""Versioned memory directories with commit markers.

Each ingestion, withdrawal or rebuild writes a complete new version::

    root/
      CURRENT                  {"version": "v000012"}   (replaced atomically)
      versions/
        v000011/ ... COMMIT.json
        v000012/ ... COMMIT.json
        v000013/ ...            (being written: no COMMIT.json yet)

A new version starts as a hard-link copy of the current one (falling back to a
real copy where links are unavailable). The memory code replaces files through
write-to-temporary-then-rename, so writing a new version never changes a file
shared with an older version. A version becomes visible only after it has been
written completely, verified and given ``COMMIT.json``; ``CURRENT`` is switched
last. After an interruption, uncommitted directories are discarded and the
newest intact committed version is used.
"""

import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..utils.json_utils import atomic_write_json, read_json
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

COMMIT_FILE = "COMMIT.json"
CURRENT_FILE = "CURRENT"


@dataclass
class MemoryVersion:
    name: str
    path: str
    commit: Dict[str, Any] = field(default_factory=dict)

    @property
    def number(self) -> int:
        return int(self.name[1:])


def _file_sizes(root: str) -> Dict[str, int]:
    sizes = {}
    for directory, _, files in os.walk(root):
        for name in files:
            if name == COMMIT_FILE or name.endswith((".tmp", ".lock")):
                continue
            path = os.path.join(directory, name)
            sizes[os.path.relpath(path, root).replace(os.sep, "/")] = os.path.getsize(
                path
            )
    return sizes


def _link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


class VersionedMemoryStore:
    def __init__(self, root: str, keep_versions: int = 3) -> None:
        self.root = root
        self.versions_dir = os.path.join(root, "versions")
        self.keep_versions = max(1, keep_versions)
        os.makedirs(self.versions_dir, exist_ok=True)
        self.recovery_notes: List[str] = self.recover()

    # ------------------------------------------------------------------ inspection
    def _committed(self) -> List[MemoryVersion]:
        versions = []
        for name in sorted(os.listdir(self.versions_dir)):
            path = os.path.join(self.versions_dir, name)
            commit = read_json(os.path.join(path, COMMIT_FILE), default=None)
            if name.startswith("v") and name[1:].isdigit() and commit is not None:
                versions.append(MemoryVersion(name, path, commit))
        return versions

    def list_versions(self) -> List[Dict[str, Any]]:
        current = self.current()
        return [
            {
                "name": version.name,
                "current": current is not None and version.name == current.name,
                **version.commit,
            }
            for version in reversed(self._committed())
        ]

    def current(self) -> Optional[MemoryVersion]:
        pointer = read_json(os.path.join(self.root, CURRENT_FILE), default=None)
        if not pointer:
            return None
        path = os.path.join(self.versions_dir, pointer["version"])
        commit = read_json(os.path.join(path, COMMIT_FILE), default=None)
        return (
            MemoryVersion(pointer["version"], path, commit)
            if commit is not None
            else None
        )

    @staticmethod
    def verify(version: MemoryVersion) -> Optional[str]:
        """Return a problem description, or None when every recorded file is intact."""
        expected = version.commit.get("files", {})
        actual = _file_sizes(version.path)
        missing = sorted(set(expected) - set(actual))
        if missing:
            return f"missing files: {', '.join(missing[:5])}"
        changed = sorted(
            name for name, size in expected.items() if actual.get(name) != size
        )
        if changed:
            return f"files changed after commit: {', '.join(changed[:5])}"
        return None

    # ------------------------------------------------------------------ recovery
    def recover(self) -> List[str]:
        notes = []
        for name in os.listdir(self.versions_dir):
            path = os.path.join(self.versions_dir, name)
            if os.path.isdir(path) and not os.path.exists(
                os.path.join(path, COMMIT_FILE)
            ):
                shutil.rmtree(path, ignore_errors=True)
                notes.append(f"discarded unfinished version {name}")
        current = self.current()
        if current is not None and self.verify(current) is None:
            return notes
        if current is not None:
            notes.append(
                f"version {current.name} failed verification ({self.verify(current)})"
            )
        for candidate in reversed(self._committed()):
            if current is not None and candidate.name == current.name:
                continue
            if self.verify(candidate) is None:
                self._point_to(candidate.name)
                notes.append(f"restored version {candidate.name}")
                return notes
        if current is not None:
            notes.append("no intact earlier version was found")
        return notes

    def _point_to(self, name: str) -> None:
        atomic_write_json(
            os.path.join(self.root, CURRENT_FILE),
            {"version": name, "switched_at": time.time()},
        )

    # ------------------------------------------------------------------ writing
    def _next_name(self) -> str:
        numbers = [
            int(name[1:])
            for name in os.listdir(self.versions_dir)
            if name.startswith("v") and name[1:].isdigit()
        ]
        return f"v{(max(numbers) + 1 if numbers else 1):06d}"

    def begin(self, from_current: bool = True) -> MemoryVersion:
        """Create an uncommitted version, copied from the current one unless ``from_current`` is False."""
        name = self._next_name()
        path = os.path.join(self.versions_dir, name)
        current = self.current() if from_current else None
        if current is not None:
            shutil.copytree(
                current.path,
                path,
                copy_function=_link_or_copy,
                ignore=shutil.ignore_patterns(COMMIT_FILE, "*.tmp"),
            )
        else:
            os.makedirs(path)
        return MemoryVersion(name, path, {"parent": current.name if current else None})

    def commit(
        self,
        version: MemoryVersion,
        label: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> MemoryVersion:
        commit = {
            "label": label,
            "parent": version.commit.get("parent"),
            "committed_at": time.time(),
            "details": details or {},
            "files": _file_sizes(version.path),
        }
        atomic_write_json(os.path.join(version.path, COMMIT_FILE), commit, indent=2)
        version.commit = commit
        self._point_to(version.name)
        self.prune()
        return version

    def abort(self, version: MemoryVersion) -> None:
        if not os.path.exists(os.path.join(version.path, COMMIT_FILE)):
            shutil.rmtree(version.path, ignore_errors=True)

    def prune(self) -> None:
        current = self.current()
        committed = self._committed()
        for version in committed[: max(0, len(committed) - self.keep_versions)]:
            if current is None or version.name != current.name:
                shutil.rmtree(version.path, ignore_errors=True)

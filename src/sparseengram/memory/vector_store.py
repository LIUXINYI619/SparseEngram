"""Ordered record store with one dense vector per record.

Records are JSON payloads keyed by identifier; vectors are kept in a single
float32 matrix aligned with insertion order. Both files are replaced atomically
on ``save``.
"""

import os
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..utils.json_utils import atomic_save_npy, atomic_write_json, read_json


class VectorStore:
    def __init__(self, directory: str, namespace: str) -> None:
        self.directory = directory
        self.namespace = namespace
        self._records_path = os.path.join(directory, f"{namespace}.json")
        self._vectors_path = os.path.join(directory, f"{namespace}.npy")
        self._ids: List[str] = []
        self._index: Dict[str, int] = {}
        self._payloads: Dict[str, dict] = {}
        self._vectors: Optional[np.ndarray] = None
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        records = read_json(self._records_path, default=None)
        if records is None:
            return
        self._ids = [record["id"] for record in records]
        if len(set(self._ids)) != len(self._ids):
            raise ValueError(f"Duplicate identifiers in {self._records_path}.")
        self._index = {
            record_id: position for position, record_id in enumerate(self._ids)
        }
        self._payloads = {record["id"]: record["payload"] for record in records}
        if os.path.exists(self._vectors_path):
            self._vectors = np.load(self._vectors_path, allow_pickle=False).astype(
                np.float32
            )
        if self._ids and (
            self._vectors is None or self._vectors.shape[0] != len(self._ids)
        ):
            raise ValueError(
                f"Vector file does not match records in {self.directory} ({self.namespace})."
            )

    def save(self) -> None:
        os.makedirs(self.directory, exist_ok=True)
        atomic_write_json(
            self._records_path,
            [
                {"id": record_id, "payload": self._payloads[record_id]}
                for record_id in self._ids
            ],
        )
        atomic_save_npy(self._vectors_path, self.matrix())

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, record_id: str) -> bool:
        return record_id in self._index

    def ids(self) -> List[str]:
        return list(self._ids)

    def payload(self, record_id: str) -> dict:
        """The stored payload (mutable; call ``save`` after changing it)."""
        return self._payloads[record_id]

    def position(self, record_id: str) -> int:
        return self._index[record_id]

    @property
    def dim(self) -> Optional[int]:
        return None if self._vectors is None else int(self._vectors.shape[1])

    def matrix(self) -> np.ndarray:
        if self._vectors is None:
            return np.zeros((0, 0), dtype=np.float32)
        return self._vectors

    def vectors(self, record_ids: Sequence[str]) -> np.ndarray:
        if not record_ids:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        return self.matrix()[[self._index[record_id] for record_id in record_ids]]

    # ------------------------------------------------------------------ mutation
    def add(
        self, record_ids: Sequence[str], payloads: Sequence[dict], vectors: np.ndarray
    ) -> List[str]:
        """Append records that are not stored yet; returns the identifiers actually added."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(record_ids) != len(payloads) or (
            len(record_ids) and vectors.shape[0] != len(record_ids)
        ):
            raise ValueError(
                "record_ids, payloads and vectors must have the same length."
            )
        added_rows = []
        added_ids = []
        for row, (record_id, payload) in enumerate(zip(record_ids, payloads)):
            if record_id in self._index or record_id in added_ids:
                continue
            added_ids.append(record_id)
            added_rows.append(row)
            self._payloads[record_id] = payload
        if not added_ids:
            return []
        new_vectors = vectors[added_rows]
        if (
            self._vectors is not None
            and self._vectors.shape[0]
            and new_vectors.shape[1] != self._vectors.shape[1]
        ):
            raise ValueError(
                f"Vector dimension changed from {self._vectors.shape[1]} to {new_vectors.shape[1]}."
            )
        self._vectors = (
            new_vectors
            if self._vectors is None or not self._vectors.shape[0]
            else np.vstack([self._vectors, new_vectors])
        )
        for record_id in added_ids:
            self._index[record_id] = len(self._ids)
            self._ids.append(record_id)
        return added_ids

    def remove(self, record_ids: Iterable[str]) -> None:
        doomed = {record_id for record_id in record_ids if record_id in self._index}
        if not doomed:
            return
        keep = [
            position
            for position, record_id in enumerate(self._ids)
            if record_id not in doomed
        ]
        self._ids = [self._ids[position] for position in keep]
        self._vectors = self._vectors[keep] if self._vectors is not None else None
        self._index = {
            record_id: position for position, record_id in enumerate(self._ids)
        }
        for record_id in doomed:
            self._payloads.pop(record_id, None)

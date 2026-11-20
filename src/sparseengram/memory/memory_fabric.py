"""Dual-layer memory fabric (Section 3.3).

* The conceptual context layer stores scene engrams and their semantic
  representations z_i.
* The experiential evidence layer stores the underlying passages, their
  source identifiers and their own representations (for ordinary semantic
  evidence retrieval).
* The explicit mapping P_i links every engram to the passages that support it,
  each link carrying the scene identifier under which that passage expressed
  the engram's background.

Update rules (Sections 3.2-3.4):
* a new four-field record is appended, never overwritten;
* the same engram-source association ingested again is the same ingestion
  event and only increments a repeat counter;
* an independent source extends P_i without changing distributed counts;
* withdrawing a source removes its links, and an engram is removed only when
  no supporting source remains.
"""

import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from ..data_types import EvidenceLink, SceneEngram
from ..utils.json_utils import atomic_write_json, read_json
from .vector_store import VectorStore


class DualLayerMemoryFabric:
    LINKS_FILE = "fabric_links.json"
    EXTRACTIONS_FILE = "extraction_state.json"

    def __init__(self, directory: str) -> None:
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.context = VectorStore(directory, "conceptual_context")
        self.evidence = VectorStore(directory, "experiential_evidence")

        state = read_json(os.path.join(directory, self.LINKS_FILE), default={})
        self._links: Dict[str, List[EvidenceLink]] = {
            engram_id: [EvidenceLink(**link) for link in links]
            for engram_id, links in state.get("links", {}).items()
        }
        self._repeats: Dict[str, int] = dict(state.get("repeated_associations", {}))
        self.latest_stage: int = int(state.get("latest_stage", 0))
        self._next_passage_order: int = int(state.get("next_passage_order", 0))
        self._next_engram_order: int = int(state.get("next_engram_order", 0))
        self._passage_engrams: Dict[str, List[str]] = defaultdict(list)
        for engram_id, links in self._links.items():
            for link in links:
                self._passage_engrams[link.passage_id].append(engram_id)
        self._extractions: Dict[str, Dict[str, Any]] = read_json(
            os.path.join(directory, self.EXTRACTIONS_FILE), default={}
        )

    # ================================================================== experiential evidence layer
    def has_passage(self, passage_id: str) -> bool:
        return passage_id in self.evidence

    def add_passage(
        self,
        passage_id: str,
        content: str,
        source_id: Optional[str],
        metadata: Dict[str, Any],
        stage: int,
        vector: np.ndarray,
    ) -> bool:
        if passage_id in self.evidence:
            return False
        payload = {
            "content": content,
            "source_id": source_id,
            "metadata": dict(metadata),
            "stage": stage,
            "order": self._next_passage_order,
        }
        self.evidence.add([passage_id], [payload], np.atleast_2d(vector))
        self._next_passage_order += 1
        return True

    def passage(self, passage_id: str) -> Dict[str, Any]:
        return self.evidence.payload(passage_id)

    def passage_text(self, passage_id: str) -> str:
        return self.evidence.payload(passage_id)["content"]

    def passage_ids(self) -> List[str]:
        return self.evidence.ids()

    # ================================================================== extraction state
    def extraction(self, passage_id: str) -> Optional[Dict[str, Any]]:
        return self._extractions.get(passage_id)

    def record_extraction(
        self,
        passage_id: str,
        engrams: List[Dict[str, Any]],
        schema: str,
        dropped_conditions: List[Dict[str, Any]],
        producer: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._extractions[passage_id] = {
            "schema": schema,
            "engrams": engrams,
            "dropped_conditions": dropped_conditions,
            "producer": producer,
        }

    # ================================================================== conceptual context layer
    def has_engram(self, engram_id: str) -> bool:
        return engram_id in self.context

    def add_engram(
        self, engram: SceneEngram, text: str, stage: int, vector: np.ndarray
    ) -> bool:
        engram_id = engram.engram_id
        if engram_id in self.context:
            return False
        payload = engram.to_dict() | {
            "text": text,
            "first_stage": stage,
            "order": self._next_engram_order,
        }
        self.context.add([engram_id], [payload], np.atleast_2d(vector))
        self._next_engram_order += 1
        return True

    def engram(self, engram_id: str) -> SceneEngram:
        return SceneEngram.from_dict(self.context.payload(engram_id))

    def engram_payload(self, engram_id: str) -> Dict[str, Any]:
        return self.context.payload(engram_id)

    def engram_ids(self) -> List[str]:
        return self.context.ids()

    # ================================================================== P_i mapping
    def link(self, engram_id: str, passage_id: str, scene_id: str, stage: int) -> bool:
        """Attach a supporting passage to an engram. Returns False for a repeated ingestion event."""
        links = self._links.setdefault(engram_id, [])
        if any(link.passage_id == passage_id for link in links):
            key = f"{engram_id}|{passage_id}"
            self._repeats[key] = self._repeats.get(key, 0) + 1
            return False
        links.append(
            EvidenceLink(passage_id=passage_id, scene_id=scene_id, stage=stage)
        )
        self._passage_engrams[passage_id].append(engram_id)
        return True

    def evidence_links(self, engram_id: str) -> List[EvidenceLink]:
        return list(self._links.get(engram_id, []))

    def passages_of(self, engram_id: str) -> List[str]:
        return [link.passage_id for link in self._links.get(engram_id, [])]

    def engrams_of(self, passage_id: str) -> List[str]:
        return list(self._passage_engrams.get(passage_id, []))

    # ================================================================== withdrawal
    def withdraw_passage(self, passage_id: str) -> List[str]:
        """Remove one source and its links; return engrams left without any supporting source."""
        orphaned = []
        for engram_id in self._passage_engrams.pop(passage_id, []):
            remaining = [
                link
                for link in self._links.get(engram_id, [])
                if link.passage_id != passage_id
            ]
            if remaining:
                self._links[engram_id] = remaining
            else:
                self._links.pop(engram_id, None)
                orphaned.append(engram_id)
            self._repeats.pop(f"{engram_id}|{passage_id}", None)
        self.evidence.remove([passage_id])
        self._extractions.pop(passage_id, None)
        return orphaned

    def remove_engrams(self, engram_ids: List[str]) -> None:
        self.context.remove(engram_ids)
        for engram_id in engram_ids:
            self._links.pop(engram_id, None)

    # ================================================================== stages and analysis
    def advance_stage(self, stage: int) -> None:
        self.latest_stage = max(self.latest_stage, int(stage))

    def repeated_associations(self) -> int:
        return int(sum(self._repeats.values()))

    def conflict_groups(self) -> List[Dict[str, Any]]:
        """Records describing the same scene with opposite polarity are retained and reported."""
        groups: Dict[tuple, Dict[bool, List[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for engram_id in self.context.ids():
            key, negated = self.engram(engram_id).conflict_key()
            groups[key][negated].append(engram_id)
        conflicts = []
        for key, by_polarity in groups.items():
            if by_polarity.get(True) and by_polarity.get(False):
                conflicts.append(
                    {
                        "affirmed": sorted(by_polarity[False]),
                        "negated": sorted(by_polarity[True]),
                        "subject": key[0],
                        "relation": key[1],
                        "target": key[2],
                        "scene": key[3],
                    }
                )
        return conflicts

    def stats(self) -> Dict[str, Any]:
        link_counts = [len(links) for links in self._links.values()]
        return {
            "engrams": len(self.context),
            "passages": len(self.evidence),
            "evidence_links": int(sum(link_counts)),
            "mean_sources_per_engram": (
                float(np.mean(link_counts)) if link_counts else 0.0
            ),
            "repeated_associations": self.repeated_associations(),
            "passages_extracted": len(self._extractions),
            "latest_stage": self.latest_stage,
        }

    def save(self) -> None:
        self.context.save()
        self.evidence.save()
        atomic_write_json(
            os.path.join(self.directory, self.LINKS_FILE),
            {
                "links": {
                    engram_id: [link.__dict__ for link in links]
                    for engram_id, links in self._links.items()
                },
                "repeated_associations": self._repeats,
                "latest_stage": self.latest_stage,
                "next_passage_order": self._next_passage_order,
                "next_engram_order": self._next_engram_order,
            },
        )
        atomic_write_json(
            os.path.join(self.directory, self.EXTRACTIONS_FILE), self._extractions
        )

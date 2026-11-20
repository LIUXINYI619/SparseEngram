"""Four-field scene engram extraction (Section 3.2, Appendix A.1).

The language model proposes engrams; this module validates them. Every scene
condition must be stated by the passage itself: a condition that the passage
does not support (for example a year supplied from general knowledge) is
dropped and recorded, so the scene item never carries invented background.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from tqdm import tqdm

from ..data_types import SCENE_FIELDS, SceneEngram, SceneItem
from ..llm.base import BaseLLM
from ..prompts.library import PromptLibrary
from ..utils.json_utils import close_truncated_json, extract_json_object
from ..utils.logging_utils import get_logger
from ..utils.text import is_grounded

logger = get_logger(__name__)

EXTRACTION_SCHEMA = "scene-engram-extraction/1"
MAX_FIELD_CHARS = 300


@dataclass
class ExtractionOutput:
    passage_id: str
    engrams: List[SceneEngram] = field(default_factory=list)
    dropped_conditions: List[Dict[str, Any]] = field(default_factory=list)
    raw_response: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


def _clean_item(value) -> Optional[str]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    if not value or len(value) > MAX_FIELD_CHARS:
        return None
    return value


def parse_engram_records(response: str) -> List[Any]:
    payload = extract_json_object(response, required_key="engrams")
    records = payload["engrams"]
    if not isinstance(records, list):
        raise ValueError("'engrams' must be a list.")
    return records


def build_engram(
    record: Any, passage: str, drop_ungrounded: bool
) -> Tuple[Optional[SceneEngram], List[Dict[str, Any]]]:
    """Validate one proposed record; returns the engram (or None) and dropped scene conditions."""
    if isinstance(record, (list, tuple)) and len(record) in (3, 4):
        record = {
            "subject": record[0],
            "relation": record[1],
            "target": record[2],
            "scene": record[3] if len(record) == 4 else None,
        }
    if not isinstance(record, dict):
        return None, []
    subject, relation, target = (
        _clean_item(record.get(key)) for key in ("subject", "relation", "target")
    )
    if not (subject and relation and target):
        return None, []
    try:
        scene = SceneItem.from_mapping(record.get("scene"))
    except TypeError:
        scene = SceneItem()
    dropped = []
    if drop_ungrounded:
        kept = {}
        for name, value in scene.specified().items():
            if is_grounded(value, passage):
                kept[name] = value
            else:
                dropped.append(
                    {
                        "subject": subject,
                        "relation": relation,
                        "target": target,
                        "field": name,
                        "value": value,
                    }
                )
        scene = SceneItem(**kept)
    return (
        SceneEngram(subject=subject, relation=relation, target=target, scene=scene),
        dropped,
    )


class SceneEngramExtractor:
    def __init__(
        self,
        llm: BaseLLM,
        prompts: PromptLibrary,
        max_workers: int = 8,
        max_tokens: int = 4096,
        json_mode: bool = False,
        drop_ungrounded: bool = True,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.max_workers = max_workers
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.drop_ungrounded = drop_ungrounded

    def extract(
        self, passage_id: str, passage: str, source_id: Optional[str] = None
    ) -> ExtractionOutput:
        output = ExtractionOutput(passage_id=passage_id)
        messages = self.prompts.render(
            "scene_engram_extraction",
            source_id=source_id or passage_id,
            passage=passage,
        )
        try:
            response = self.llm.generate(
                messages,
                purpose="scene_engram_extraction",
                max_tokens=self.max_tokens,
                json_mode=self.json_mode,
            )
            output.raw_response = response.text
            output.metadata = dict(response.metadata) | {
                "cache_hit": response.cache_hit
            }
            text = (
                close_truncated_json(response.text)
                if response.metadata.get("finish_reason") == "length"
                else response.text
            )
            records = parse_engram_records(text)
        except (
            Exception
        ) as exc:  # the failure is reported; the passage stays retrievable semantically
            logger.warning("Scene engram extraction failed for %s: %s", passage_id, exc)
            output.error = str(exc)
            return output
        seen = set()
        for record in records:
            engram, dropped = build_engram(record, passage, self.drop_ungrounded)
            output.dropped_conditions.extend(dropped)
            if engram is None or engram.engram_id in seen:
                continue
            seen.add(engram.engram_id)
            output.engrams.append(engram)
        return output

    def batch_extract(
        self,
        passages: Dict[str, Tuple[str, Optional[str]]],
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, ExtractionOutput]:
        """Extract engrams for ``{passage_id: (content, source_id)}`` concurrently.

        ``progress(done, total)`` is called after every passage. If it raises
        (for example to cancel a job), passages not yet started are cancelled
        and the exception propagates.
        """
        if not passages:
            return {}
        results: Dict[str, ExtractionOutput] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    self.extract, passage_id, content, source_id
                ): passage_id
                for passage_id, (content, source_id) in passages.items()
            }
            bar = tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Extracting scene engrams",
                disable=len(futures) < 2 or progress is not None,
            )
            try:
                for future in bar:
                    output = future.result()
                    results[output.passage_id] = output
                    if progress is not None:
                        progress(len(results), len(futures))
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        return results


def scene_fields() -> Tuple[str, ...]:
    return SCENE_FIELDS

"""Convert incoming materials into passages for the experiential evidence layer.

Splitting keeps character offsets so every passage can be traced back to its
position in the source. Units are tried from coarse to fine: paragraphs, then
sentences, then (for a single sentence longer than the limit) fixed windows of
words or CJK characters, so no passage exceeds the token limit.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, List, Optional, Tuple, Union

from .data_types import Chunk
from .utils.hashing import SOURCE_PREFIX, stable_hash
from .utils.text import approx_token_count, word_token_cost

Document = Union[str, Chunk, dict]

_CJK = "぀-ヿ㐀-䶿一-鿿豈-﫿가-힯"
_PARAGRAPH_BREAK = re.compile(r"\n[ \t\r\f\v]*\n\s*")
_SENTENCE_CUT = re.compile(r"[.!?。！？；;]+[\"'”’」』）)\]]*\s*|\n+")
_TOKEN = re.compile(f"[{_CJK}]|[^\\s{_CJK}]+")


@dataclass(frozen=True)
class TextSpan:
    """A piece of a source text: ``text == source[start:end]``."""

    start: int
    end: int
    text: str


def _strip(text: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _cuts(
    text: str, start: int, end: int, pattern: re.Pattern
) -> Iterator[Tuple[int, int]]:
    position = start
    for match in pattern.finditer(text, start, end):
        if match.end() > position:
            span = _strip(
                text,
                position,
                match.end() if pattern is _SENTENCE_CUT else match.start(),
            )
            if span:
                yield span
            position = match.end()
    span = _strip(text, position, end)
    if span:
        yield span


def _token_cost(token: str) -> float:
    if len(token) == 1 and re.match(f"[{_CJK}]", token):
        return 1.0
    return word_token_cost(token)


def _hard_windows(
    text: str, start: int, end: int, max_tokens: int
) -> Iterator[Tuple[int, int]]:
    """Fallback for one over-long sentence: windows of whole words or CJK characters."""
    window_start = None
    window_end = start
    cost = 0.0
    for match in _TOKEN.finditer(text, start, end):
        token_cost = _token_cost(match.group())
        if window_start is not None and cost + token_cost > max_tokens:
            yield window_start, window_end
            window_start, cost = None, 0.0
        if window_start is None:
            window_start = match.start()
        if token_cost > max_tokens:
            # A single huge "word" (for example a URL or an encoded blob): cut by characters.
            piece = max(1, int(max_tokens) * 4)
            for offset in range(match.start(), match.end(), piece):
                yield offset, min(match.end(), offset + piece)
            window_start, cost = None, 0.0
            continue
        cost += token_cost
        window_end = match.end()
    if window_start is not None:
        yield window_start, window_end


def segment_text(text: str, max_tokens: int) -> List[TextSpan]:
    """Paragraphs, else sentences, else hard windows; each segment fits ``max_tokens``."""
    segments: List[TextSpan] = []
    for paragraph in _cuts(text, 0, len(text), _PARAGRAPH_BREAK):
        if approx_token_count(text[paragraph[0] : paragraph[1]]) <= max_tokens:
            segments.append(
                TextSpan(paragraph[0], paragraph[1], text[paragraph[0] : paragraph[1]])
            )
            continue
        for sentence in _cuts(text, paragraph[0], paragraph[1], _SENTENCE_CUT):
            if approx_token_count(text[sentence[0] : sentence[1]]) <= max_tokens:
                segments.append(
                    TextSpan(sentence[0], sentence[1], text[sentence[0] : sentence[1]])
                )
            else:
                segments.extend(
                    TextSpan(a, b, text[a:b])
                    for a, b in _hard_windows(
                        text, sentence[0], sentence[1], max_tokens
                    )
                )
    return segments


def pack_spans(text: str, spans: List[TextSpan], max_tokens: int) -> List[TextSpan]:
    """Greedily merge consecutive segments into passages of at most ``max_tokens``."""
    packed: List[TextSpan] = []
    group_start = group_end = None
    cost = 0
    for span in spans:
        span_cost = approx_token_count(span.text)
        if group_start is not None and cost + span_cost > max_tokens:
            packed.append(TextSpan(group_start, group_end, text[group_start:group_end]))
            group_start = None
        if group_start is None:
            group_start, cost = span.start, 0
        group_end = span.end
        cost += span_cost
    if group_start is not None:
        packed.append(TextSpan(group_start, group_end, text[group_start:group_end]))
    return packed


def chunk_text(text: str, max_tokens: int) -> List[TextSpan]:
    """Split ``text`` into passages of at most ``max_tokens`` with source offsets."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive.")
    return pack_spans(text, segment_text(text, max_tokens), max_tokens)


class BaseTextPreprocessor(ABC):
    @abstractmethod
    def preprocess(self, docs: Iterable[Document]) -> List[Chunk]:
        raise NotImplementedError


class TextPreprocessor(BaseTextPreprocessor):
    """Accepts strings, :class:`Chunk` objects or ``{"title", "text", "stage", "source_id"}`` dicts.

    With ``chunk_token_size`` set, long documents are split with
    :func:`chunk_text`; every piece keeps the document's source identifier and
    its character offsets.
    """

    def __init__(self, chunk_token_size: Optional[int] = None) -> None:
        self.chunk_token_size = chunk_token_size

    def preprocess(self, docs: Iterable[Document]) -> List[Chunk]:
        if isinstance(docs, (str, dict, Chunk)):
            raise TypeError("docs must be a list of documents, not a single document.")
        chunks: List[Chunk] = []
        for doc in docs:
            chunk = self._to_chunk(doc)
            if not chunk.content.strip():
                continue
            if (
                self.chunk_token_size
                and approx_token_count(chunk.content) > self.chunk_token_size
            ):
                chunks.extend(self._split(chunk))
            else:
                chunks.append(chunk)
        return chunks

    @staticmethod
    def _to_chunk(doc: Document) -> Chunk:
        if isinstance(doc, Chunk):
            return doc
        if isinstance(doc, str):
            return Chunk(content=doc)
        if isinstance(doc, dict):
            text = doc.get("text", doc.get("content", ""))
            title = doc.get("title")
            content = f"{title}\n{text}" if title else text
            metadata: dict[str, Any] = {
                key: value
                for key, value in doc.items()
                if key not in {"text", "content", "title", "stage", "source_id", "id"}
            }
            if title:
                metadata["title"] = title
            stage = doc.get("stage")
            return Chunk(
                content=content,
                source_id=doc.get("source_id") or doc.get("id"),
                metadata=metadata,
                stage=int(stage) if stage is not None else None,
            )
        raise TypeError(f"Unsupported document type: {type(doc).__name__}")

    def _split(self, chunk: Chunk) -> List[Chunk]:
        source_id = chunk.source_id or stable_hash(chunk.content, SOURCE_PREFIX)
        return [
            Chunk(
                content=span.text,
                source_id=source_id,
                metadata=dict(chunk.metadata)
                | {
                    "chunk_index": index,
                    "char_start": span.start,
                    "char_end": span.end,
                },
                stage=chunk.stage,
            )
            for index, span in enumerate(
                chunk_text(chunk.content, self.chunk_token_size)
            )
        ]

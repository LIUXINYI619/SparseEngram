"""File parsing and passage planning for uploaded materials.

Upload -> extract text -> preview -> split -> ingest. Supported formats: plain
text, Markdown, PDF with a text layer, and DOCX. Each passage records the page
(PDF) and the character range it came from. Passages reuse the core splitter
:func:`sparseengram.preprocessing.chunk_text`.
"""

import hashlib
import io
import os
import re
import shutil
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..preprocessing import chunk_text
from ..utils.hashing import passage_id_for
from ..utils.text import approx_token_count

SUPPORTED_TYPES = {
    ".txt": "text",
    ".text": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
    ".docx": "docx",
}
MIN_CHUNK_TOKENS = 64
MAX_CHUNK_TOKENS = 2000


class DocumentParseError(ValueError):
    """The file could not be turned into text."""


@dataclass
class TextBlock:
    text: str
    page: Optional[int] = None


@dataclass
class ParsedDocument:
    file_type: str
    blocks: List[TextBlock]
    page_count: Optional[int] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(block.text) for block in self.blocks)


@dataclass
class PlannedChunk:
    index: int
    content: str
    passage_id: str
    page: Optional[int]
    char_start: int
    char_end: int
    tokens: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def file_type_for(filename: str) -> str:
    extension = os.path.splitext(filename)[1].lower()
    if extension not in SUPPORTED_TYPES:
        raise DocumentParseError(
            f"ファイル形式 {extension or '（拡張子なし）'} には対応していません。TXT・Markdown・PDF・DOCX を使用してください。"
        )
    return SUPPORTED_TYPES[extension]


def safe_filename(filename: str) -> str:
    name = os.path.basename(filename.replace("\\", "/")).strip() or "document"
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    return name[:180]


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{4,}", "\n\n\n", text).strip()


def _decode_text(data: bytes, warnings: List[str]) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding != "utf-8-sig":
            warnings.append(f"テキストを {encoding} として読み込みました。")
        return text
    warnings.append("文字コードを判別できなかったため、latin-1 として読み込みました。一部の文字が正しく表示されない可能性があります。")
    return data.decode("latin-1")


def _parse_pdf(data: bytes, warnings: List[str]) -> ParsedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentParseError("PDFの読み取りには pypdf が必要です。インストール：pip install pypdf") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentParseError("PDFが暗号化されているため読み取れません。")
        blocks, empty_pages = [], []
        for number, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                blocks.append(TextBlock(text=text, page=number))
            else:
                empty_pages.append(number)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"PDFの解析に失敗しました：{exc}") from exc
    if not blocks:
        raise DocumentParseError(
            "PDFに抽出可能なテキストがありません。スキャン画像の可能性があります。先にOCR処理を行ってください。"
        )
    if empty_pages:
        shown = ", ".join(map(str, empty_pages[:10])) + (
            " ..." if len(empty_pages) > 10 else ""
        )
        warnings.append(f"テキストのない {len(empty_pages)} ページ（{shown} ページ）をスキップしました。")
    return ParsedDocument(
        "pdf", blocks, page_count=len(reader.pages), warnings=warnings
    )


def _parse_docx(data: bytes, warnings: List[str]) -> ParsedDocument:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise DocumentParseError(
            "DOCXの読み取りには python-docx が必要です。インストール：pip install python-docx"
        ) from exc
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentParseError(f"DOCXの解析に失敗しました：{exc}") from exc
    parts: List[str] = []
    for element in document.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(element, document).text.strip()
            if text:
                parts.append(text)
        elif tag == "tbl":
            rows = []
            for row in Table(element, document).rows:
                cells = []
                for cell in row.cells:
                    value = " ".join(cell.text.split())
                    if (
                        not cells or cells[-1] != value
                    ):  # merged cells repeat their text
                        cells.append(value)
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                parts.append("\n".join(rows))
    text = _clean("\n\n".join(parts))
    if not text:
        raise DocumentParseError("DOCXに抽出可能なテキストがありません。")
    return ParsedDocument("docx", [TextBlock(text=text)], warnings=warnings)


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    file_type = file_type_for(filename)
    if not data:
        raise DocumentParseError("ファイルが空です。")
    warnings: List[str] = []
    if file_type == "pdf":
        return _parse_pdf(data, warnings)
    if file_type == "docx":
        return _parse_docx(data, warnings)
    text = _clean(_decode_text(data, warnings))
    if not text:
        raise DocumentParseError("ファイルにテキストが含まれていません。")
    return ParsedDocument(file_type, [TextBlock(text=text)], warnings=warnings)


def plan_chunks(
    title: str, parsed: ParsedDocument, chunk_tokens: int, include_title: bool = True
) -> List[PlannedChunk]:
    """Split every block into passages; passages never span PDF pages.

    With ``include_title`` the document title is the first line of every
    passage, which gives the extraction model the context it needs to resolve
    references. Identical passages (for example unchanged sections of a new
    version of the same document) share one passage identifier, so they are
    neither extracted nor stored twice.
    """
    chunk_tokens = max(MIN_CHUNK_TOKENS, min(MAX_CHUNK_TOKENS, int(chunk_tokens)))
    prefix = f"{title}\n" if include_title and title else ""
    budget = max(MIN_CHUNK_TOKENS // 2, chunk_tokens - approx_token_count(prefix))
    planned: List[PlannedChunk] = []
    for block in parsed.blocks:
        for span in chunk_text(block.text, budget):
            content = prefix + span.text
            planned.append(
                PlannedChunk(
                    len(planned),
                    content,
                    passage_id_for(content),
                    block.page,
                    span.start,
                    span.end,
                    approx_token_count(content),
                )
            )
    return planned


def preview_text(parsed: ParsedDocument, limit: int = 20000) -> Tuple[str, bool]:
    pieces = []
    for block in parsed.blocks:
        pieces.append(
            f"--- {block.page} ページ ---\n{block.text}" if block.page else block.text
        )
    text = "\n\n".join(pieces)
    return (text[:limit], True) if len(text) > limit else (text, False)


class DocumentFiles:
    """Original uploads, stored as ``files/<document_id>/<filename>``."""

    def __init__(self, root: str) -> None:
        self.root = root
        os.makedirs(root, exist_ok=True)

    def save(self, document_id: str, filename: str, data: bytes) -> str:
        directory = os.path.join(self.root, document_id)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, safe_filename(filename))
        with open(path, "wb") as handle:
            handle.write(data)
        return path

    def path(self, document_id: str, filename: str) -> str:
        return os.path.join(self.root, document_id, safe_filename(filename))

    def read(self, document_id: str, filename: str) -> bytes:
        with open(self.path(document_id, filename), "rb") as handle:
            return handle.read()

    def delete(self, document_id: str) -> None:
        shutil.rmtree(os.path.join(self.root, document_id), ignore_errors=True)

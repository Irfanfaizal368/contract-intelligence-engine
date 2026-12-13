"""Turn uploaded bytes into plain text with page boundaries.

Offsets into ``ParsedDocument.text`` are the coordinate system used everywhere
else (chunks, citations, evaluation), so parsing never rewrites text after the
pages are joined.
"""

import io
import re
import unicodedata
from dataclasses import dataclass, field

from .errors import DocumentParseError, NoExtractableText, UnsupportedFileType

PAGE_SEPARATOR = "\n\n"
SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


@dataclass
class ParsedDocument:
    text: str
    page_starts: list[int] = field(default_factory=lambda: [0])
    warnings: list[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.page_starts)

    def page_at(self, offset: int) -> int:
        page = 1
        for i, start in enumerate(self.page_starts):
            if offset >= start:
                page = i + 1
            else:
                break
        return page


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate PDF line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _join(pages: list[str]) -> ParsedDocument:
    starts, parts, pos = [], [], 0
    for page in pages:
        starts.append(pos)
        parts.append(page)
        pos += len(page) + len(PAGE_SEPARATOR)
    return ParsedDocument(text=PAGE_SEPARATOR.join(parts), page_starts=starts or [0])


def parse_pdf(data: bytes, max_pages: int) -> ParsedDocument:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise DocumentParseError("PDF is password protected.")
            except DocumentParseError:
                raise
            except Exception as exc:
                raise DocumentParseError("PDF is password protected.") from exc
        if len(reader.pages) > max_pages:
            raise DocumentParseError(f"PDF has {len(reader.pages)} pages; the limit is {max_pages}.")
        pages = [_clean(p.extract_text() or "") for p in reader.pages]
    except (PdfReadError, ValueError, KeyError) as exc:
        raise DocumentParseError(f"Could not read PDF: {exc}") from exc
    doc = _join(pages)
    empty = sum(1 for p in pages if len(p) < 20)
    if empty:
        doc.warnings.append(f"{empty} of {len(pages)} pages have no extractable text (scanned images need OCR).")
    return doc


def parse_docx(data: bytes) -> ParsedDocument:
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentParseError(f"Could not read DOCX: {exc}") from exc
    lines = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return _join([_clean("\n".join(lines))])


def parse_text(data: bytes) -> ParsedDocument:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return _join([_clean(data.decode(encoding))])
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("Could not decode text file.")


def parse_document(filename: str, data: bytes, max_pages: int = 500) -> ParsedDocument:
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if suffix not in SUPPORTED:
        raise UnsupportedFileType(f"Unsupported file type '{suffix or filename}'. Use PDF, DOCX, TXT or MD.")
    if not data:
        raise NoExtractableText("The file is empty.")
    if suffix == ".pdf":
        if not data.startswith(b"%PDF"):
            raise DocumentParseError("File has a .pdf extension but is not a PDF.")
        doc = parse_pdf(data, max_pages)
    elif suffix == ".docx":
        doc = parse_docx(data)
    else:
        doc = parse_text(data)
    if len(re.sub(r"\s", "", doc.text)) < 50:
        raise NoExtractableText("No extractable text found. If this is a scanned PDF, run OCR first.")
    return doc

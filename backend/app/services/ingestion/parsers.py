"""Safe file validation (magic bytes + path sanitization) and multi-format text extraction."""

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from markdownify import markdownify as html_to_markdown
from pypdf import PdfReader

SourceType = Literal["pdf", "docx", "txt", "url"]
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md", ".csv", ".json"})
_TEXT_BASED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".csv", ".json"})


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails extension, size, magic-byte, or parsing checks."""


@dataclass(frozen=True)
class ParsedSection:
    """Extracted text segment preserving page number when available."""

    text: str
    page: int | None = None


def sanitize_filename(raw_name: str) -> tuple[str, SourceType]:
    """Strip path traversal characters and validate the allowlisted extension."""
    # Split on both POSIX and Windows separators before taking basename
    cleaned = raw_name.replace("\\", "/").split("/")[-1].strip()
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", cleaned)
    if not cleaned or cleaned.startswith("."):
        raise DocumentValidationError("Invalid or empty filename.")

    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )
    # Map .md, .csv, .json to DB-allowlisted source_type="txt" (zero schema migration required)
    if ext in _TEXT_BASED_EXTENSIONS:
        return cleaned, "txt"
    source_type: SourceType = ext.lstrip(".")  # type: ignore[assignment]
    return cleaned, source_type


def verify_magic_bytes(data: bytes, source_type: SourceType, max_bytes: int) -> None:
    """Verify file size and magic bytes so spoofed extensions/MIME headers are rejected."""
    if not data:
        raise DocumentValidationError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise DocumentValidationError(f"File exceeds maximum size of {max_bytes} bytes.")

    if source_type == "pdf":
        if not data.startswith(b"%PDF-"):
            raise DocumentValidationError("Invalid PDF signature (missing %PDF- header).")
    elif source_type == "docx":
        if not data.startswith(b"PK\x03\x04"):
            raise DocumentValidationError("Invalid DOCX signature (not a valid ZIP archive).")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise DocumentValidationError(
                        "Invalid DOCX archive (missing word/document.xml)."
                    )
        except zipfile.BadZipFile as exc:
            raise DocumentValidationError("Corrupted DOCX archive.") from exc
    elif source_type == "txt":
        if b"\x00" in data:
            raise DocumentValidationError("Binary NUL bytes are not allowed in text uploads.")
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentValidationError("Text upload must be valid UTF-8 text.") from exc


def _format_csv_text(raw_text: str) -> str:
    """Convert CSV rows into readable header-labeled lines for high-recall embeddings."""
    reader = csv.reader(io.StringIO(raw_text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return ""
    headers = [h.strip() or f"col_{idx + 1}" for idx, h in enumerate(rows[0])]
    if len(rows) == 1:
        return " | ".join(headers)

    formatted_lines = [f"# Table Columns: {', '.join(headers)}"]
    for row_idx, row in enumerate(rows[1:], start=1):
        pairs = []
        for idx, value in enumerate(row):
            val = value.strip()
            if not val:
                continue
            label = headers[idx] if idx < len(headers) else f"col_{idx + 1}"
            pairs.append(f"{label}: {val}")
        if pairs:
            formatted_lines.append(f"Row {row_idx}: " + " | ".join(pairs))
    return "\n".join(formatted_lines)


def _flatten_json_value(value: Any, *, prefix: str = "", depth: int = 0) -> list[str]:
    """Flatten nested JSON objects/arrays into readable Markdown lines."""
    if depth > 6:
        return [f"{prefix}: {json.dumps(value, ensure_ascii=False)}"]
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, (dict, list)):
                lines.extend(_flatten_json_value(item, prefix=label, depth=depth + 1))
            else:
                lines.append(f"{label}: {item}")
        return lines
    if isinstance(value, list):
        lines = []
        for idx, item in enumerate(value[:500], start=1):
            if isinstance(item, dict):
                heading = f"## {prefix or 'Item'} {idx}"
                lines.append(heading)
                lines.extend(_flatten_json_value(item, prefix="", depth=depth + 1))
            else:
                label = f"{prefix}[{idx}]" if prefix else f"Item {idx}"
                lines.append(f"{label}: {item}")
        return lines
    return [f"{prefix}: {value}" if prefix else str(value)]


def _format_json_text(raw_text: str) -> str:
    """Validate and format JSON payloads into clean Markdown-friendly text."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DocumentValidationError(f"Invalid JSON document: {exc.msg}") from exc
    return "\n".join(_flatten_json_value(parsed)).strip()


def _try_ocr_pdf_page(data: bytes, page_number: int) -> str:
    """Best-effort optional OCR fallback for scanned PDF pages when pytesseract is installed."""
    try:
        import pytesseract  # type: ignore[import-not-found]
        from pdf2image import convert_from_bytes  # type: ignore[import-not-found]
    except ImportError:
        return ""
    try:
        images = convert_from_bytes(data, first_page=page_number, last_page=page_number)
        if not images:
            return ""
        return str(pytesseract.image_to_string(images[0])).strip()
    except Exception:  # noqa: BLE001
        return ""


def parse_document_bytes(
    data: bytes,
    source_type: SourceType,
    *,
    filename: str = "",
) -> list[ParsedSection]:
    """Extract clean text sections from validated PDF, DOCX, TXT, MD, CSV, or JSON bytes."""
    if source_type == "txt":
        raw_text = data.decode("utf-8-sig").strip()
        if not raw_text:
            return []
        ext = Path(filename).suffix.lower() if filename else ""
        if ext == ".csv":
            formatted = _format_csv_text(raw_text)
            return [ParsedSection(text=formatted, page=1)] if formatted else []
        if ext == ".json":
            formatted = _format_json_text(raw_text)
            return [ParsedSection(text=formatted, page=1)] if formatted else []
        return [ParsedSection(text=raw_text, page=1)]

    if source_type == "pdf":
        reader = PdfReader(io.BytesIO(data))
        sections: list[ParsedSection] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if not extracted:
                extracted = _try_ocr_pdf_page(data, idx)
            if extracted:
                sections.append(ParsedSection(text=extracted, page=idx))
        return sections

    if source_type == "docx":
        doc = DocxDocument(io.BytesIO(data))
        parts: list[str] = []
        for para in doc.paragraphs:
            text = (para.text or "").strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if style_name.startswith("heading 1"):
                parts.append(f"# {text}")
            elif style_name.startswith("heading 2"):
                parts.append(f"## {text}")
            elif style_name.startswith("heading 3"):
                parts.append(f"### {text}")
            else:
                parts.append(text)
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        combined = "\n\n".join(parts).strip()
        return [ParsedSection(text=combined, page=1)] if combined else []

    raise DocumentValidationError(f"Unsupported source_type '{source_type}'.")


def parse_api_json_to_sections(raw_bytes: bytes, title: str) -> list[ParsedSection]:
    """Convert an SSRF-validated JSON API response into indexed RAG sections."""
    raw_text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not raw_text:
        return []
    formatted = _format_json_text(raw_text)
    if not formatted:
        return []
    return [ParsedSection(text=f"# {title}\n\n{formatted}", page=1)]


def parse_html_to_markdown(html_bytes: bytes, content_type: str) -> tuple[str, list[ParsedSection]]:
    """Strip scripts/styles/nav chrome and convert HTML into clean Markdown + page title."""
    raw_text = html_bytes.decode("utf-8", errors="replace")
    if content_type == "text/plain":
        cleaned = raw_text.strip()
        return "Plain Text Document", ([ParsedSection(text=cleaned, page=1)] if cleaned else [])

    soup = BeautifulSoup(raw_text, "html.parser")
    title = (soup.title.string.strip() if soup.title and soup.title.string else "") or "Web Page"

    # Remove non-content elements so navigation/scripts never pollute RAG chunks
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "nav", "footer", "aside"]):
        tag.decompose()

    content_root = (
        soup.find(id="mw-content-text")
        or soup.find("article")
        or soup.find("main")
        or soup.body
        or soup
    )
    md = html_to_markdown(str(content_root), heading_style="ATX")
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    sections = [ParsedSection(text=md, page=1)] if md else []
    return title[:500], sections

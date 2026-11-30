"""Loading documents and splitting them into overlapping chunks."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_text(filename: str, data: bytes) -> str:
    """Extract plain text from an upload. Raises ValueError with a user-facing message."""
    name = filename.lower()
    if name.endswith(".pdf"):
        return _load_pdf(filename, data)
    if name.endswith((".txt", ".md")):
        return _decode_text(filename, data)
    raise ValueError(f"Unsupported file type: {filename} (supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))})")


def _load_pdf(filename: str, data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs are "encrypted" with an empty user password (only editing is restricted).
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"{filename} is password-protected. Remove the password and upload it again.")
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except ValueError:
        raise
    except Exception as exc:  # corrupt, truncated or otherwise unreadable PDFs
        raise ValueError(f"Could not read PDF {filename} - the file seems to be damaged ({exc}).") from exc
    if not text.strip():
        raise ValueError(
            f"No text found in {filename}. It is probably a scanned/image-only PDF - run OCR on it first."
        )
    return text


def _decode_text(filename: str, data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")  # also strips a UTF-8 byte-order mark
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")  # older Windows text files (résumé, café...)
    # Reject binary files that were merely renamed to .txt/.md (images, zips, executables...)
    if text:
        suspicious = sum(1 for ch in text if ch == "�" or (ord(ch) < 32 and ch not in "\n\r\t\f"))
        if suspicious / len(text) > 0.05:
            raise ValueError(f"{filename} does not look like a text file (it contains binary data).")
    return text


@dataclass
class Chunk:
    id: str
    doc_id: str
    index: int
    text: str


def _split_sentences(paragraph: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()]


def chunk_text(doc_id: str, text: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Paragraph/sentence-aware chunking.

    We pack whole sentences into chunks of ~chunk_size characters and carry the
    last ~overlap characters into the next chunk, so an entity mentioned at a
    chunk boundary still has its context on both sides.
    """
    text = re.sub(r"\r\n?", "\n", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences: list[str] = []
    for p in paragraphs:
        sentences.extend(_split_sentences(re.sub(r"\s+", " ", p)))
        sentences.append("\n\n")  # paragraph marker

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if sent == "\n\n":
            current = current.rstrip() + "\n\n" if current else current
            continue
        # Hard-split very long "sentences" (tables, PDFs without punctuation)
        if len(sent) > chunk_size:
            if current.strip():  # flush pending text first so no chunk exceeds chunk_size
                chunks.append(current.strip())
                current = ""
            step = max(1, chunk_size - overlap)  # always advance, even with a bad overlap setting
            while len(sent) > chunk_size:
                chunks.append(sent[:chunk_size].strip())
                sent = sent[step:]
        if current and len(current) + len(sent) + 1 > chunk_size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # start the overlap at a word boundary
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = tail
        current += ("" if not current or current.endswith("\n") else " ") + sent
    if current.strip():
        chunks.append(current.strip())

    return [Chunk(id=f"{doc_id}:{i}", doc_id=doc_id, index=i, text=c) for i, c in enumerate(chunks)]

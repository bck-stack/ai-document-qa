"""
Retrieval pipeline: PDF text extraction, chunking, vector search and a small
persistent document store. No web framework or API client imports here, so the
logic can be unit-tested with a fake embedding function.
"""

from __future__ import annotations

import io
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass
class Chunk:
    text: str
    page: int  # 1-based page where the chunk starts


@dataclass
class Document:
    id: str
    filename: str
    chunks: list[Chunk]
    embeddings: np.ndarray  # shape (n_chunks, dim), L2-normalised
    char_count: int
    pages: int
    uploaded_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def summary(self) -> dict:
        return {
            "document_id": self.id,
            "filename": self.filename,
            "chunks": len(self.chunks),
            "characters": self.char_count,
            "pages": self.pages,
            "uploaded_at": self.uploaded_at,
        }


# ---------------------------------------------------------------------------
# Extraction & chunking
# ---------------------------------------------------------------------------

def extract_pages(pdf_bytes: bytes) -> list[str]:
    """Return the text of every page (empty string for image-only pages)."""
    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        return [(page.extract_text() or "").strip() for page in pdf.pages]


def chunk_pages(pages: list[str], size: int = 350, overlap: int = 60) -> list[Chunk]:
    """
    Split text into overlapping word windows, remembering the page each window starts on.
    Sizes are in words (~1.3 tokens each), keeping chunks well under embedding limits.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words: list[tuple[str, int]] = []
    for page_no, text in enumerate(pages, start=1):
        words.extend((w, page_no) for w in re.sub(r"\s+", " ", text).split())

    chunks: list[Chunk] = []
    i = 0
    while i < len(words):
        window = words[i:i + size]
        chunks.append(Chunk(text=" ".join(w for w, _ in window), page=window[0][1]))
        if i + size >= len(words):
            break
        i += size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------

def normalise(vectors: list[list[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def embed_in_batches(embed: EmbedFn, texts: list[str], batch_size: int = 96) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embed(texts[start:start + batch_size]))
    return normalise(vectors)


def top_k(question_vec: np.ndarray, doc: Document, k: int = 4, min_score: float = 0.0) -> list[tuple[Chunk, float]]:
    """Cosine similarity over all chunks in one matrix product."""
    if not doc.chunks:
        return []
    scores = doc.embeddings @ normalise(question_vec)[0]
    order = np.argsort(-scores)[:k]
    return [(doc.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> tuple[str, str]:
    system = (
        "You answer questions using ONLY the numbered document excerpts provided. "
        "Cite the excerpts you used like [1] or [2][3]. "
        "If the answer is not contained in the excerpts, reply that the document does not say. "
        "Answer in the same language as the question."
    )
    context = "\n\n".join(f"[{n}] (page {c.page})\n{c.text}" for n, (c, _) in enumerate(hits, start=1))
    return system, f"Document excerpts:\n\n{context}\n\nQuestion: {question}"


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class DocumentStore:
    """Thread-safe in-memory store, optionally persisted to a directory (survives restarts)."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir
        self._docs: dict[str, Document] = {}
        self._lock = threading.Lock()
        if data_dir:
            data_dir.mkdir(parents=True, exist_ok=True)
            self._load_all()

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, filename: str, chunks: list[Chunk], embeddings: np.ndarray, char_count: int, pages: int) -> Document:
        doc = Document(id=str(uuid.uuid4()), filename=filename, chunks=chunks,
                       embeddings=embeddings, char_count=char_count, pages=pages)
        with self._lock:
            self._docs[doc.id] = doc
        self._save(doc)
        return doc

    def get(self, doc_id: str) -> Optional[Document]:
        return self._docs.get(doc_id)

    def list(self) -> list[Document]:
        return sorted(self._docs.values(), key=lambda d: d.uploaded_at, reverse=True)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            doc = self._docs.pop(doc_id, None)
        if doc and self.data_dir:
            for suffix in (".json", ".npy"):
                (self.data_dir / f"{doc_id}{suffix}").unlink(missing_ok=True)
        return doc is not None

    # -- persistence --------------------------------------------------------
    def _save(self, doc: Document) -> None:
        if not self.data_dir:
            return
        meta = {
            "id": doc.id, "filename": doc.filename, "char_count": doc.char_count, "pages": doc.pages,
            "uploaded_at": doc.uploaded_at, "chunks": [{"text": c.text, "page": c.page} for c in doc.chunks],
        }
        np.save(self.data_dir / f"{doc.id}.npy", doc.embeddings)
        (self.data_dir / f"{doc.id}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def _load_all(self) -> None:
        for meta_path in self.data_dir.glob("*.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                emb = np.load(self.data_dir / f"{meta['id']}.npy")
                self._docs[meta["id"]] = Document(
                    id=meta["id"], filename=meta["filename"],
                    chunks=[Chunk(**c) for c in meta["chunks"]], embeddings=emb,
                    char_count=meta["char_count"], pages=meta["pages"], uploaded_at=meta["uploaded_at"],
                )
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                continue

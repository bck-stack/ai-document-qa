"""
AI Document Q&A Backend
FastAPI service that accepts PDF uploads, extracts text, generates embeddings
and answers questions with page-cited sources using the OpenAI API.
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import DocumentStore, build_prompt, chunk_pages, embed_in_batches, extract_pages, normalise, top_k

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "350"))        # words
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))   # words
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.2"))  # ignore chunks that are not related to the question
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "25"))
DATA_DIR = os.getenv("DATA_DIR", str(BASE_DIR / "data"))
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", str(BASE_DIR.parent / "frontend")))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]

app = FastAPI(
    title="AI Document Q&A",
    description="Upload a PDF and chat with it using AI",
    version="2.0.0",
)

if CORS_ORIGINS:  # same-origin frontend needs no CORS; only open it for listed origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

store = DocumentStore(Path(DATA_DIR) if DATA_DIR else None)
_client = None


def get_client():
    """Create the OpenAI client lazily so the app starts (and /health works) without a key."""
    global _client
    if _client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured on the server.")
        from openai import OpenAI

        _client = OpenAI(timeout=60, max_retries=3)
    return _client


def embed_texts(texts: List[str]) -> List[List[float]]:
    response = get_client().embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def chat(system: str, user: str) -> str:
    response = get_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.1,
        max_tokens=800,
    )
    return response.choices[0].message.content or ""


def _openai_error(exc: Exception) -> HTTPException:
    logger.exception("OpenAI request failed")
    name = type(exc).__name__
    if name == "AuthenticationError":
        return HTTPException(status_code=503, detail="The OpenAI API key was rejected.")
    if name == "RateLimitError":
        return HTTPException(status_code=429, detail="AI provider rate limit reached, try again shortly.")
    return HTTPException(status_code=502, detail="The AI provider request failed.")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class QuestionRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    ref: int
    page: int
    score: float
    excerpt: str


class AnswerResponse(BaseModel):
    answer: str
    sources: List[Source]
    document_id: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "documents_loaded": len(store),
        "ai_configured": bool(os.getenv("OPENAI_API_KEY")),
    }


@app.post("/upload", summary="Upload a PDF document")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Extract text, split into page-aware chunks, embed and store the document."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB:g} MB.")
    if not contents.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="The file is not a valid PDF.")

    try:
        pages = await asyncio.to_thread(extract_pages, contents)
    except Exception as exc:
        logger.warning("PDF parsing failed for %s: %s", file.filename, exc)
        raise HTTPException(status_code=422, detail="The PDF could not be read (corrupted or encrypted).")

    char_count = sum(len(p) for p in pages)
    if not char_count:
        raise HTTPException(status_code=422, detail="No text found — the PDF is probably scanned and needs OCR first.")

    chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
    try:
        embeddings = await asyncio.to_thread(embed_in_batches, embed_texts, [c.text for c in chunks])
    except HTTPException:
        raise
    except Exception as exc:
        raise _openai_error(exc)

    doc = store.add(file.filename, chunks, embeddings, char_count, len(pages))
    logger.info("Document %s: %d chunks, %d pages from %s", doc.id, len(chunks), len(pages), file.filename)
    return doc.summary()


@app.post("/ask", response_model=AnswerResponse, summary="Ask a question about the document")
async def ask_question(request: QuestionRequest) -> AnswerResponse:
    """Retrieve the most relevant chunks and answer strictly from them, with page citations."""
    doc = store.get(request.document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found. Please upload it first.")

    try:
        q_vec = normalise(await asyncio.to_thread(embed_texts, [request.question]))
        hits = top_k(q_vec, doc, k=TOP_K, min_score=MIN_SCORE)
        if not hits:
            return AnswerResponse(answer="The document does not seem to contain information about this question.", sources=[], document_id=doc.id)
        system, user = build_prompt(request.question, hits)
        answer = await asyncio.to_thread(chat, system, user)
    except HTTPException:
        raise
    except Exception as exc:
        raise _openai_error(exc)

    sources = [
        Source(ref=n, page=chunk.page, score=round(score, 3),
               excerpt=chunk.text[:240] + ("…" if len(chunk.text) > 240 else ""))
        for n, (chunk, score) in enumerate(hits, start=1)
    ]
    return AnswerResponse(answer=answer, sources=sources, document_id=doc.id)


@app.get("/documents", summary="List all loaded documents")
async def list_documents() -> list[dict]:
    return [d.summary() for d in store.list()]


@app.delete("/documents/{document_id}", summary="Delete a document")
async def delete_document(document_id: str) -> dict:
    if not store.delete(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": document_id}


# Serve the frontend (index.html) from the same origin — no CORS needed.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    logger.warning("Frontend directory %s not found — serving the API only.", FRONTEND_DIR)

"""
AI Document Q&A Backend
FastAPI service that accepts PDF uploads, extracts text,
generates embeddings, and answers questions using AI API.
"""
from __future__ import annotations

import os
import uuid
import logging
from typing import List

import pdfplumber
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Document Q&A",
    description="Upload a PDF and chat with it using AI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# In-memory document store (use Redis/DB in production)
document_store: dict[str, dict] = {}

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


class QuestionRequest(BaseModel):
    document_id: str
    question: str


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]
    document_id: str


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks for embedding."""
    words = text.split()
    chunks: List[str] = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + size])
        chunks.append(chunk)
        i += size - overlap
    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of text chunks."""
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def retrieve_relevant_chunks(
    question_embedding: List[float],
    chunk_embeddings: List[List[float]],
    chunks: List[str],
    top_k: int = 4,
) -> List[str]:
    """Return top-k most relevant chunks by cosine similarity."""
    scores = [
        (cosine_similarity(question_embedding, emb), idx)
        for idx, emb in enumerate(chunk_embeddings)
    ]
    scores.sort(key=lambda x: x[0], reverse=True)
    return [chunks[idx] for _, idx in scores[:top_k]]


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "documents_loaded": len(document_store)}


@app.post("/upload", summary="Upload a PDF document")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """
    Accept a PDF file, extract text, split into chunks,
    generate embeddings, and store for later Q&A.
    """
    if not file.filename or not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    contents = await file.read()
    doc_id = str(uuid.uuid4())

    # Extract text from PDF
    text = ""
    with pdfplumber.open(contents) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"

    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from PDF")

    chunks = chunk_text(text)
    logger.info(f"Document {doc_id}: {len(chunks)} chunks from {file.filename}")

    embeddings = embed_texts(chunks)

    document_store[doc_id] = {
        "filename": file.filename,
        "chunks": chunks,
        "embeddings": embeddings,
        "char_count": len(text),
    }

    return {
        "document_id": doc_id,
        "filename": file.filename,
        "chunks": len(chunks),
        "characters": len(text),
    }


@app.post("/ask", response_model=AnswerResponse, summary="Ask a question about the document")
async def ask_question(request: QuestionRequest) -> AnswerResponse:
    """
    Embed the question, retrieve relevant chunks via cosine similarity,
    and generate an answer using the AI chat model.
    """
    doc = document_store.get(request.document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found. Please upload first.")

    question_embedding = embed_texts([request.question])[0]
    relevant_chunks = retrieve_relevant_chunks(
        question_embedding, doc["embeddings"], doc["chunks"]
    )

    context = "\n\n---\n\n".join(relevant_chunks)
    system_prompt = (
        "You are a helpful assistant that answers questions based strictly on the provided document context. "
        "If the answer is not in the context, say so clearly."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {request.question}"

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=800,
    )

    answer = response.choices[0].message.content or ""
    sources = [chunk[:120] + "..." for chunk in relevant_chunks]

    return AnswerResponse(
        answer=answer,
        sources=sources,
        document_id=request.document_id,
    )


@app.get("/documents", summary="List all loaded documents")
async def list_documents() -> dict:
    return {
        doc_id: {
            "filename": info["filename"],
            "chunks": len(info["chunks"]),
            "characters": info["char_count"],
        }
        for doc_id, info in document_store.items()
    }


# Serve frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

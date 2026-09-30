# Enterprise AI Document Q&A

Instantly extract insights and answers from any PDF document using natural language and AI-powered semantic search.

✔ Completely eliminates manual document reading and searching
✔ Guarantees accurate answers by citing exact source excerpts
✔ Ready-to-use full-stack application with clean UI and API

## Use Cases
- **Legal & Contracts:** Quickly verify clauses and terms across lengthy PDF agreements.
- **Financial Analysis:** Extract specific data points from invoices and financial reports.
- **Academic Research:** Chat with research papers to find relevant conclusions and methodologies instantly.

---


## Tech Stack

- **FastAPI** — async Python backend (blocking work runs in worker threads)
- **OpenAI API** — embeddings (`text-embedding-3-small`) + chat (`gpt-4o-mini`), configurable
- **pdfplumber** — page-aware PDF text extraction
- **NumPy** — vectorised cosine similarity search
- **Vanilla JS frontend** — no build step required

---

## Project Structure

```
enterprise-ai-document-qa/
├── backend/
│   ├── main.py        # API routes, OpenAI calls, error handling
│   ├── rag.py         # extraction, chunking, vector search, persistent store
│   ├── tests/         # pytest (fake embeddings, real PDFs — no API key needed)
│   └── .env.example
└── frontend/          # index.html · styles.css · app.js (served by the backend)
```

---

## Setup

```bash
git clone https://github.com/bck-stack/enterprise-ai-document-qa
cd enterprise-ai-document-qa/backend
pip install -r requirements.txt
cp .env.example .env
# Add your OpenAI API key
uvicorn main:app --reload
```

Open `http://localhost:8000` to use the app. The server starts without a key too — `/health` reports
`ai_configured: false` and the status dot in the UI turns amber.

---

## How it works

1. **Upload** — the PDF is validated (type, size, `%PDF` header), text is extracted page by page.
2. **Chunk** — overlapping word windows (`CHUNK_SIZE` / `CHUNK_OVERLAP`), each tagged with its page number.
3. **Embed** — chunks are embedded in batches and L2-normalised; the index is saved to `DATA_DIR`,
   so documents survive a restart.
4. **Ask** — the question is embedded, the `TOP_K` closest chunks are found with one matrix product,
   and the model answers **only** from those numbered excerpts, citing them as `[1]`, `[2]`.
5. **Sources** — every answer returns the excerpts with page numbers and similarity scores.

Scanned PDFs without a text layer, encrypted/corrupt files, missing keys and provider rate limits
all return clear error messages instead of a server error.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health + whether the AI key is configured |
| POST | `/upload` | Upload a PDF document |
| POST | `/ask` | Ask a question about a document |
| GET | `/documents` | List loaded documents |
| DELETE | `/documents/{id}` | Delete a document and its index |

Interactive docs: `http://localhost:8000/docs`

---

## Example Usage

```bash
# Upload a PDF
curl -X POST http://localhost:8000/upload \
  -F "file=@invoice.pdf"
# Returns: {"document_id": "abc-123", "filename": "invoice.pdf", "chunks": 14, "pages": 3, ...}

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"document_id": "abc-123", "question": "What is the total amount?"}'
```

## Example Output

```json
{
  "answer": "The total amount on the invoice is $4,250.00, including VAT [1].",
  "sources": [
    {"ref": 1, "page": 2, "score": 0.812, "excerpt": "...Total: $4,250.00 (VAT incl.)..."},
    {"ref": 2, "page": 2, "score": 0.644, "excerpt": "...line items: consulting 40h × $100..."}
  ],
  "document_id": "abc-123"
}
```

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q
```

---

## Screenshot

![Preview](screenshots/preview.png)

---

## License

MIT

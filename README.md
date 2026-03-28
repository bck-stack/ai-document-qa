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

- **FastAPI** — async Python backend
- **OpenAI API** — embeddings (`text-embedding-3-small`) + chat (`gpt-4o-mini`)
- **pdfplumber** — structured PDF text extraction
- **NumPy** — cosine similarity for vector search
- **Vanilla JS frontend** — no build step required

---

## Setup

```bash
git clone https://github.com/bck-stack/ai-document-qa
cd ai-document-qa/backend
pip install -r requirements.txt
cp .env.example .env
# Add your OpenAI API key
uvicorn main:app --reload
```

Open `http://localhost:8000` to use the app.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health check |
| POST | `/upload` | Upload a PDF document |
| POST | `/ask` | Ask a question about a document |
| GET | `/documents` | List all loaded documents |

---

## Example Usage

```bash
# Upload a PDF
curl -X POST http://localhost:8000/upload \
  -F "file=@invoice.pdf"
# Returns: {"document_id": "abc-123", "chunks": 14}

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"document_id": "abc-123", "question": "What is the total amount?"}'
```

## Example Output

```json
{
  "answer": "The total amount on the invoice is $4,250.00, including VAT.",
  "sources": ["...line items: consulting 40h × $100...", "...Total: $4,250.00 (VAT incl.)..."],
  "document_id": "abc-123"
}
```

---

## Screenshot

![Preview](screenshots/preview.png)

---

## License

MIT

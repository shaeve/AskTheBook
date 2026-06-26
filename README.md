# Book Professor

A full-stack RAG application that turns any uploaded book into an interactive professor. Upload a PDF, DOCX, or TXT and you can chat with a domain-aware AI tutor grounded strictly in the text, or generate chapter-aware quizzes that are scored on five quality dimensions.

## Stack

- **Backend**: FastAPI, ChromaDB (persistent), sentence-transformers (`all-MiniLM-L6-v2`), Groq API (Llama 3.3 70B)
- **Frontend**: React 18, Vite, Tailwind CSS, recharts
- **Parsing**: PyMuPDF (PDF), python-docx (DOCX), plain-text fallback

## Prerequisites

- Python 3.10 or newer
- Node 18 or newer
- A free Groq API key from https://console.groq.com

## Setup

### 1. Backend

From the project root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r ..\requirements.txt

Copy-Item .env.example .env
# Open .env and paste your key into GROQ_API_KEY
notepad .env

python main.py
```

The API starts at http://localhost:8000. The first run downloads the embedding model (~90 MB, one-time).

### 2. Frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## .env file

Create `backend/.env` (copy from `.env.example`) with the following:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_data
UPLOAD_DIR=./uploads
```

Get your free API key at https://console.groq.com — no credit card required.

## Running it on a PDF

### Through the UI (recommended)

1. Start both backend and frontend (above).
2. In your browser at http://localhost:5173, drop a PDF onto the left sidebar upload zone.
3. Wait for `Parsing -> Chunking -> Embedding...` to finish. A 600-page PDF takes ~30 seconds.
4. Click a chapter to scope queries, then either:
   - **Chat tab**: ask questions and get cited answers from the text.
   - **Quiz** button (hover a chapter in the sidebar): generate a 10-question, quality-evaluated exam.

### Through the API directly (no UI)

```powershell
# 1. Upload the PDF
curl.exe -X POST http://localhost:8000/upload `
  -F "file=@d:\path\to\your_book.pdf"

# The response includes a book_id. Use it for everything below.

# 2. List ingested books
curl.exe http://localhost:8000/books

# 3. Chat (scoped to a chapter, optional)
curl.exe -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d '{\"book_id\":\"PASTE_ID\",\"message\":\"Explain the Strategy Pattern\",\"chapter\":1}'

# 4. Generate a quiz for chapter 2
curl.exe -X POST http://localhost:8000/quiz/generate `
  -H "Content-Type: application/json" `
  -d '{\"book_id\":\"PASTE_ID\",\"chapter\":2,\"count\":10}'
```

## Project layout

```
book-professor/
  backend/
    main.py            FastAPI app and routes
    ingest.py          PDF/DOCX/TXT parsing, chunking, embedding, Chroma storage
    retriever.py       Similarity search with MMR re-ranking (lambda=0.7)
    professor.py       LLM system prompt + retrieved-context injection
    quiz_engine.py     Two-step quiz generation, revision, grading
    evaluator.py       Five-dimension question quality auditor
    .env.example       Copy to .env and fill in your GROQ_API_KEY
  frontend/
    src/
      App.jsx
      api.js
      context/AppContext.jsx
      components/
        UploadPanel.jsx
        ChatPanel.jsx
        QuizPanel.jsx
        EvaluationReport.jsx
        TabSwitcher.jsx
  requirements.txt
  README.md
```

## Configuration

Set in `backend/.env`:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Your Groq API key — free at console.groq.com |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Model used for chat, quiz, and evaluation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model (runs locally, no API cost) |
| `CHROMA_PERSIST_DIR` | `./chroma_data` | Persistent vector store directory |
| `UPLOAD_DIR` | `./uploads` | Where uploaded files are saved |

## API endpoints

| Method | Path | Body / params |
|---|---|---|
| `POST` | `/upload` | multipart file (PDF, DOCX, TXT) |
| `GET` | `/books` | list all ingested books |
| `GET` | `/book/{book_id}` | one book's metadata |
| `POST` | `/chat` | `{book_id, message, session_id?, chapter?}` |
| `POST` | `/quiz/generate` | `{book_id, chapter, count?}` |
| `POST` | `/quiz/check` | `{quiz_id, question_id, student_answer}` |
| `POST` | `/suggest-questions` | `{book_id, chapter?}` |

## How quiz generation works

1. **Concept extraction** — one LLM call digests chapter chunks and returns 8-12 concepts tagged with importance and cognitive demand.
2. **Question generation** — a second call drafts questions hitting a 25/40/35 Conceptual/Application/Synthesis distribution.
3. **Quality audit** — every question is scored on five dimensions (concept importance, understanding depth, contextual specificity, discrimination power, cognitive demand match) with weights 0.25/0.30/0.20/0.15/0.10.
4. **PASS / REVISE / REJECT** —
   - Aggregate >= 4.0: PASS
   - 3.0–3.9: REVISE (up to two targeted rewrites, then regenerate)
   - < 3.0: REJECT (one regeneration attempt from the same concept)
5. The final report drives the **Evaluation Report** tab with a recharts radar per question and full revision history.

## Notes

- Groq's free tier has generous rate limits; a 10-question quiz (30+ LLM calls) typically completes in 30–60 seconds.
- Sessions and quizzes are held in memory (`SESSIONS`, `QUIZZES` dicts in `main.py`). Restart loses them; swap for Redis if needed.
- PyMuPDF is significantly more robust than PyPDF2 — it handles broken-font ToUnicode cases that PyPDF2 surfaces as scrambled output.
- Embeddings (`all-MiniLM-L6-v2`) run entirely locally — no API cost, no data sent externally for the retrieval step.

## My approach to the solution

I described the problem statement and generated a detailed prompt for the RAG pipeline. The pipeline takes a book as input and generates quiz questions while also answering questions about the content with citations. Questions generated in the quiz are tested against `evaluator.py` on the following criteria:

- **Faithfulness / groundedness** — claims must be traceable to source chunks
- **Hallucination detection** — unsupported claims cause hard rejection
- **Context precision** — ratio of signal chunks to noise chunks in retrieval
- **Context recall** — atomic facts in the model answer covered by retrieved context
- **Pedagogical quality** — five-dimension scoring (concept importance, understanding depth, contextual specificity, discrimination power, cognitive demand match)

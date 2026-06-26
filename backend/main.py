"""FastAPI app wiring ingest, retriever, professor, quiz_engine, evaluator."""
import os
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from ingest import IngestionService
from retriever import Retriever
from professor import ProfessorService
from quiz_engine import QuizEngine
from evaluator import QuestionEvaluator

load_dotenv()

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Book Professor API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ingestion = IngestionService()
retriever = Retriever()
professor = ProfessorService()
quiz_engine = QuizEngine()
evaluator = QuestionEvaluator()

# In-memory state. Production: swap for Redis / DB.
SESSIONS: Dict[str, List[Dict[str, str]]] = {}
QUIZZES: Dict[str, Dict[str, Any]] = {}


class ChatRequest(BaseModel):
    book_id: str
    message: str
    session_id: Optional[str] = None
    chapter: Optional[int] = None


class QuizRequest(BaseModel):
    book_id: str
    chapter: int
    count: int = 10


class QuizCheckRequest(BaseModel):
    quiz_id: str
    question_id: int
    student_answer: str


class SuggestRequest(BaseModel):
    book_id: str
    chapter: Optional[int] = None


@app.get("/")
def root():
    return {"name": "Book Professor API", "status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(400, f"Unsupported file type: {suffix}")
    file_id = uuid.uuid4().hex[:12]
    target = UPLOAD_DIR / f"{file_id}{suffix}"
    target.write_bytes(await file.read())
    try:
        return ingestion.ingest(str(target), original_name=file.filename)
    except Exception as e:
        raise HTTPException(500, f"Ingestion failed: {e}")


@app.get("/books")
def list_books():
    return {"books": ingestion.list_books()}


@app.get("/book/{book_id}")
def get_book(book_id: str):
    meta = ingestion.get_book(book_id)
    if not meta:
        raise HTTPException(404, "Book not found")
    return meta


@app.post("/chat")
def chat(req: ChatRequest):
    book = ingestion.get_book(req.book_id)
    if not book:
        raise HTTPException(404, "Book not found")
    chunks = retriever.query(
        book_id=req.book_id,
        query=req.message,
        k=6,
        chapter=req.chapter,
    )
    session_id = req.session_id or uuid.uuid4().hex[:12]
    history = SESSIONS.get(session_id, [])
    answer_text, citations, new_history = professor.answer(
        book_summary=book["book_summary"],
        chunks=chunks,
        question=req.message,
        history=history,
    )
    SESSIONS[session_id] = new_history
    return {"answer": answer_text, "citations": citations, "session_id": session_id}


@app.post("/quiz/generate")
def generate_quiz(req: QuizRequest):
    book = ingestion.get_book(req.book_id)
    if not book:
        raise HTTPException(404, "Book not found")

    chunks = retriever.get_chapter_chunks(req.book_id, req.chapter)
    if not chunks:
        raise HTTPException(404, f"No content found for Chapter {req.chapter}")

    chapter_title = next(
        (c["title"] for c in book["chapters"] if c["number"] == req.chapter),
        f"Chapter {req.chapter}",
    )
    book_title = book["book_summary"]["title"]

    concept_map = quiz_engine.extract_concepts(
        book_title=book_title, chapter=req.chapter, chunks=chunks
    )
    questions = quiz_engine.generate_questions(
        book_title=book_title,
        chapter=req.chapter,
        concept_map=concept_map,
        chunks=chunks,
        count=req.count,
    )
    if not questions:
        raise HTTPException(500, "Question generation failed (empty result).")

    final_questions, evaluation_report = evaluator.evaluate_and_filter(
        questions=questions,
        chunks=chunks,
        book_title=book_title,
        chapter=req.chapter,
        chapter_title=chapter_title,
        domain=book["book_summary"].get("domain", ""),
        concept_map=concept_map,
        regen_callback=lambda concept: quiz_engine.regenerate_one(
            book_title=book_title,
            chapter=req.chapter,
            concept=concept,
            chunks=chunks,
        ),
        re_retrieve_callback=lambda qtext, missing: retriever.query(
            book_id=req.book_id,
            query=f"{qtext}\n\nAlso retrieve context covering: {missing}",
            k=10,
            chapter=req.chapter,
        ),
    )

    type_counts = {"conceptual": 0, "application": 0, "synthesis": 0}
    for q in final_questions:
        t = q.get("type", "conceptual")
        type_counts[t] = type_counts.get(t, 0) + 1

    quiz_id = uuid.uuid4().hex[:12]
    result = {
        "quiz_id": quiz_id,
        "book_id": req.book_id,
        "chapter": req.chapter,
        "chapter_title": chapter_title,
        "questions": final_questions,
        "type_breakdown": type_counts,
        "evaluation_report": evaluation_report,
        "concept_map": concept_map,
    }
    QUIZZES[quiz_id] = result
    return result


@app.post("/quiz/check")
def check_answer(req: QuizCheckRequest):
    quiz = QUIZZES.get(req.quiz_id)
    if not quiz:
        raise HTTPException(404, "Quiz not found")
    question = next(
        (q for q in quiz["questions"] if q["question_id"] == req.question_id),
        None,
    )
    if not question:
        raise HTTPException(404, "Question not found")
    verdict, explanation = quiz_engine.grade_answer(
        question=question, student_answer=req.student_answer
    )
    return {
        "verdict": verdict,
        "explanation": explanation,
        "model_answer": question.get("model_answer", ""),
        "chapter_ref": question.get("source_section", ""),
    }


@app.post("/suggest-questions")
def suggest(req: SuggestRequest):
    book = ingestion.get_book(req.book_id)
    if not book:
        raise HTTPException(404, "Book not found")
    if req.chapter:
        chunks = retriever.get_chapter_chunks(req.book_id, req.chapter)
    else:
        chunks = retriever.sample_chunks(req.book_id, 5)
    suggestions = professor.suggest_starters(
        book_summary=book["book_summary"], chunks=chunks, chapter=req.chapter
    )
    return {"suggestions": suggestions}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

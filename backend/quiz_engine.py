"""Two-step quiz generation: concept extraction → question generation, plus grading and revision."""
import os
import re
import json
from typing import List, Dict, Optional, Tuple

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _safe_json_load(text: str):
    if not text:
        print("[DEBUG] _safe_json_load received empty text")
        return None
    cleaned = _strip_fences(text)
    # Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Try extracting array first, then object
    for pattern in [r"(\[.*\])", r"(\{.*\})"]:
        m = re.search(pattern, cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
    print(f"[DEBUG] _safe_json_load failed. Raw response: {repr(text[:500])}")
    return None


class QuizEngine:
    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

    def _format_chunks(
        self, chunks: List[Dict], max_chars: int = 8000
    ) -> str:
        out, total = [], 0
        for c in chunks:
            m = c.get("metadata", {})
            block = (
                f"[Chapter {m.get('chapter_number', '?')} "
                f"\"{m.get('chapter_title', '')}\", "
                f"page {m.get('page_number', '?')}]\n{c['text']}"
            )
            if total + len(block) > max_chars:
                break
            out.append(block)
            total += len(block)
        return "\n\n".join(out)

    def extract_concepts(
        self, book_title: str, chapter: int, chunks: List[Dict]
    ) -> List[Dict]:
        if not self.client:
            return []
        text = self._format_chunks(chunks, max_chars=6000)
        prompt = (
            f"From this excerpt of Chapter {chapter} of '{book_title}', list the 6-8 most important concepts.\n\n"
            f"Text:\n{text}\n\n"
            "Return ONLY a valid JSON array. No explanation before or after. Example:\n"
            '[{"concept": "gradient descent", "importance": "core", "chapter_location": "Chapter 1", "cognitive_demand": "understanding"}]\n\n'
            "importance must be one of: core, supporting, contextual\n"
            "cognitive_demand must be one of: recall, understanding, application, analysis\n\n"
            "JSON array:"
        )
        print(f"[DEBUG] extract_concepts prompt length: {len(prompt)} chars")
        msg = self.client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=1000,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.choices[0].message.content
        print(f"[DEBUG] extract_concepts raw: {repr(raw[:300])}")
        data = _safe_json_load(raw)
        return data if isinstance(data, list) else []

    def generate_questions(
        self,
        book_title: str,
        chapter: int,
        concept_map: List[Dict],
        chunks: List[Dict],
        count: int = 10,
    ) -> List[Dict]:
        if not self.client:
            return []
        text = self._format_chunks(chunks, max_chars=5000)
        # Cap at 5 questions to stay within free tier token limits
        actual_count = min(count, 5)
        concepts_simple = [c.get("concept", "") for c in concept_map[:6]]
        prompt = (
            f"Generate {actual_count} exam questions for Chapter {chapter} of '{book_title}'.\n\n"
            f"Key concepts to cover: {', '.join(concepts_simple)}\n\n"
            f"Source text:\n{text}\n\n"
            f"Mix of question types: conceptual (explain/describe), application (apply to scenario), synthesis (connect concepts).\n\n"
            "Return ONLY a valid JSON array. No explanation before or after. Example format:\n"
            '[{"question_id": 1, "question": "...", "type": "conceptual", "bloom_level": "Understanding", '
            '"target_concepts": ["concept1"], "source_section": "Chapter X", '
            '"model_answer": "...", "why_this_question_matters": "...", "hint": "..."}]\n\n'
            "JSON array:"
        )
        print(f"[DEBUG] generate_questions prompt length: {len(prompt)} chars")
        msg = self.client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=2000,
            temperature=0.4,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.choices[0].message.content
        print(f"[DEBUG] generate_questions raw response: {repr(raw[:300])}")
        data = _safe_json_load(raw)
        if not isinstance(data, list):
            return []
        for i, q in enumerate(data):
            q["question_id"] = i + 1
        return data

    def regenerate_one(
        self,
        book_title: str,
        chapter: int,
        concept: str,
        chunks: List[Dict],
    ) -> Optional[Dict]:
        if not self.client:
            return None
        text = self._format_chunks(chunks, max_chars=20000)
        prompt = (
            f"Generate ONE high-quality exam question for Chapter {chapter} of "
            f"'{book_title}', targeting the concept: \"{concept}\".\n\n"
            "The question must:\n"
            "- Require understanding, not recall\n"
            "- Be specific to this book's treatment of the concept\n"
            "- Have a clear model answer derivable from the source text\n\n"
            f"SOURCE TEXT:\n{text}\n\n"
            "Return ONLY valid JSON (one object, no array, no markdown):\n"
            "{\n"
            "  \"question_id\": 1,\n"
            "  \"question\": str,\n"
            "  \"type\": \"conceptual\" | \"application\" | \"synthesis\",\n"
            "  \"bloom_level\": str,\n"
            f"  \"target_concepts\": [\"{concept}\"],\n"
            "  \"source_section\": str,\n"
            "  \"model_answer\": str,\n"
            "  \"why_this_question_matters\": str,\n"
            "  \"hint\": str\n"
            "}"
        )
        msg = self.client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=1200,
            temperature=0.5,
            messages=[{"role": "user", "content": prompt}],
        )
        data = _safe_json_load(msg.choices[0].message.content)
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and data:
            return data[0]
        return None

    def revise(
        self,
        question: Dict,
        lowest_dim: str,
        rationale: str,
        chunks: List[Dict],
        book_title: str,
        chapter: int,
    ) -> Optional[Dict]:
        if not self.client:
            return None
        text = self._format_chunks(chunks, max_chars=20000)
        prompt = (
            f"This question scored low on {lowest_dim}.\n\n"
            f"Original question: {json.dumps(question)}\n\n"
            f"Weakness: {rationale}\n\n"
            f"Rewrite it to improve {lowest_dim} while keeping the same concept target. "
            "Keep the same question_id and target_concepts.\n\n"
            f"SOURCE TEXT (chapter {chapter} of '{book_title}'):\n{text}\n\n"
            "Return ONLY a single JSON object with the same keys as the original. No preamble, no markdown."
        )
        msg = self.client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=1200,
            temperature=0.4,
            messages=[{"role": "user", "content": prompt}],
        )
        data = _safe_json_load(msg.choices[0].message.content)
        return data if isinstance(data, dict) else None

    def grade_answer(
        self, question: Dict, student_answer: str
    ) -> Tuple[str, str]:
        if not self.client:
            return ("partial", "[API key not configured]")
        prompt = (
            "Grade a student's answer to an exam question.\n\n"
            f"QUESTION: {question['question']}\n\n"
            f"MODEL ANSWER (from the textbook): {question['model_answer']}\n\n"
            f"STUDENT ANSWER: {student_answer}\n\n"
            "Evaluate strictly. Output ONLY valid JSON with exactly these keys:\n"
            "{\n"
            "  \"verdict\": \"correct\" | \"partial\" | \"incorrect\",\n"
            "  \"explanation\": str\n"
            "}\n\n"
            "Explanation should be 2-3 sentences, naming what's right and what's missing. "
            "Return only JSON, no preamble."
        )
        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=500,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            data = _safe_json_load(msg.choices[0].message.content)
            if isinstance(data, dict):
                return (
                    data.get("verdict", "partial"),
                    data.get("explanation", ""),
                )
        except Exception as e:
            return ("partial", f"[Grading error: {e}]")
        return ("partial", "Unable to parse evaluation.")
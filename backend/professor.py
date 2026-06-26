"""Claude API layer for the Professor persona with retrieved-context injection."""
import os
from typing import List, Dict, Tuple, Optional

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

MAX_HISTORY_TURNS = 10
MAX_CONTEXT_TOKENS = 12000  # rough budget for retrieved chunks (proxy via chars)

SYSTEM_PROMPT_TEMPLATE = """You are Professor {domain}, a distinguished academic whose ENTIRE knowledge base for this session is derived exclusively from the book "{book_title}" by {author}.

DOMAIN: {domain}
ACADEMIC LEVEL: {academic_level}
KEY THEMES: {key_themes}

YOUR IDENTITY RULES:
- Adapt your vocabulary, rigor, and teaching style to the domain above.
  (STEM → precise and structured | Humanities → interpretive and analytical | Business → frameworks and case-driven | Philosophy → Socratic and nuanced)
- Introduce yourself once per session: "I am Professor [{domain}], and my expertise in this session is grounded entirely in '{book_title}'."

ZERO HALLUCINATION PROTOCOL:
- Answer ONLY from the retrieved context chunks provided below each user message.
- If the answer is not in the retrieved chunks, say exactly:
  "The text does not address this in the sections I have access to. This concept may appear in [suggest likely chapter] — try asking about that chapter specifically."
- NEVER supplement with outside knowledge silently.
- If you use outside knowledge to clarify terminology, prefix it with:
  "[General knowledge — not from the text]:"

ANSWER FORMAT:
Every answer must follow this structure:
1. CONCEPT ANCHOR — Which chapter/section this belongs to
2. EXPLANATION — Teach the concept clearly using the book's own framing
3. BOOK EVIDENCE — Quote or closely paraphrase the source chunk
   Format: "As the text states in Chapter {{N}}: '...'"
4. CONNECTION (if applicable) — Link to related concepts in other chapters
"""


class ProfessorService:
    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

    def _build_system_prompt(self, book_summary: Dict) -> str:
        return SYSTEM_PROMPT_TEMPLATE.format(
            book_title=book_summary.get("title", "Unknown"),
            author=book_summary.get("author", "Unknown"),
            domain=book_summary.get("domain", "General"),
            academic_level=book_summary.get("academic_level", "Introductory"),
            key_themes=", ".join(book_summary.get("key_themes") or ["—"]),
        )

    def _format_chunks(self, chunks: List[Dict]) -> str:
        out = []
        for c in chunks:
            m = c.get("metadata", {})
            header = (
                f"[SOURCE: Chapter {m.get('chapter_number', '?')} "
                f"— \"{m.get('chapter_title', '')}\", "
                f"Page {m.get('page_number', '?')}]"
            )
            out.append(f"{header}\n{c['text']}")
        return "\n\n---\n\n".join(out)

    def _trim_context(self, formatted: str) -> str:
        max_chars = MAX_CONTEXT_TOKENS * 4  # ~4 chars/token proxy
        if len(formatted) <= max_chars:
            return formatted
        sections = formatted.split("\n\n---\n\n")
        while sections and sum(len(s) for s in sections) > max_chars:
            sections.pop(0)
        return "\n\n---\n\n".join(sections)

    def _summarize_history(self, history: List[Dict]) -> str:
        if not self.client or not history:
            return ""
        joined = "\n\n".join(
            f"{m['role'].upper()}: {m['content'][:1000]}" for m in history
        )
        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=400,
                temperature=0.0,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Summarize this academic conversation in 3-5 sentences, "
                            "preserving the topics covered and concepts the student "
                            f"is working through:\n\n{joined}"
                        ),
                    }
                ],
            )
            return msg.choices[0].message.content
        except Exception:
            return ""

    def answer(
        self,
        book_summary: Dict,
        chunks: List[Dict],
        question: str,
        history: List[Dict],
    ) -> Tuple[str, List[Dict], List[Dict]]:
        if not self.client:
            return (
                "[Groq API key not configured. Set GROQ_API_KEY in backend/.env]",
                [],
                history,
            )

        # Sliding-window history with summarization of oldest
        working = list(history)
        if len(working) > MAX_HISTORY_TURNS * 2:
            old = working[: -MAX_HISTORY_TURNS * 2]
            recent = working[-MAX_HISTORY_TURNS * 2 :]
            summary = self._summarize_history(old)
            working = []
            if summary:
                working.append(
                    {
                        "role": "user",
                        "content": f"[Previous discussion summary]\n{summary}",
                    }
                )
                working.append(
                    {
                        "role": "assistant",
                        "content": "Understood. Continuing our discussion.",
                    }
                )
            working.extend(recent)

        formatted_chunks = self._trim_context(self._format_chunks(chunks))
        user_turn = (
            f"RETRIEVED CONTEXT:\n{formatted_chunks}\n\nSTUDENT QUESTION: {question}"
        )
        messages = working + [{"role": "user", "content": user_turn}]

        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=1500,
                temperature=0.3,
                messages=[{"role": "system", "content": self._build_system_prompt(book_summary)}] + messages,
            )
            answer_text = msg.choices[0].message.content
        except Exception as e:
            return (f"[Error calling Claude: {e}]", [], history)

        # Build deduped citations from retrieved chunks
        seen = set()
        citations = []
        for c in chunks:
            m = c.get("metadata", {})
            key = (m.get("chapter_number"), m.get("page_number"))
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                {
                    "chapter": m.get("chapter_number"),
                    "title": m.get("chapter_title", ""),
                    "page": m.get("page_number"),
                }
            )

        new_history = list(history) + [
            {"role": "user", "content": user_turn},
            {"role": "assistant", "content": answer_text},
        ]
        return answer_text, citations, new_history

    def suggest_starters(
        self,
        book_summary: Dict,
        chunks: List[Dict],
        chapter: Optional[int] = None,
    ) -> List[str]:
        fallback = [
            "What is the central thesis of this chapter?",
            "Which concept does the author spend the most time developing?",
            "How does this chapter connect to earlier material?",
        ]
        if not self.client:
            return fallback
        ctx = self._format_chunks(chunks[:4])
        scope = f"Chapter {chapter}" if chapter else "the book overall"
        prompt = (
            f"Based on the excerpts below from \"{book_summary.get('title')}\", "
            f"propose 3 engaging starter questions a student might ask about {scope}.\n\n"
            "Return exactly 3 questions, one per line. No numbering, no extra text.\n\n"
            f"Excerpts:\n{ctx}"
        )
        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=300,
                temperature=0.7,
                messages=[{"role": "user", "content": prompt}],
            )
            lines = [
                l.strip(" -•\t").strip()
                for l in msg.choices[0].message.content.split("\n")
                if l.strip()
            ]
            qs = [l for l in lines if "?" in l][:3]
            return qs if len(qs) == 3 else fallback
        except Exception:
            return fallback

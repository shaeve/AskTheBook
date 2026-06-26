"""File parsing, chunking, embedding, and storage to ChromaDB."""
import os
import re
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import fitz  # PyMuPDF
from docx import Document
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from groq import Groq
from dotenv import load_dotenv
import tiktoken

load_dotenv()

CHROMA_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_data"))
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
EMBED_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

BOOKS_META_FILE = CHROMA_DIR / "books.json"

CHAPTER_REGEX = re.compile(
    r"^\s*(?:CHAPTER|Chapter|chapter)\s+(\d+|[IVXLCDM]+)\b[\.\s:—–\-]*(.*?)$",
    re.MULTILINE,
)


def _roman_to_int(s: str) -> Optional[int]:
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    try:
        total, prev = 0, 0
        for c in reversed(s.upper()):
            v = vals[c]
            if v < prev:
                total -= v
            else:
                total += v
                prev = v
        return total if total > 0 else None
    except KeyError:
        return None


class IngestionService:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.anthropic = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
        self._load_meta()

    def _load_meta(self):
        if BOOKS_META_FILE.exists():
            self.books_meta = json.loads(BOOKS_META_FILE.read_text(encoding="utf-8"))
        else:
            self.books_meta = {}

    def _save_meta(self):
        BOOKS_META_FILE.write_text(
            json.dumps(self.books_meta, indent=2), encoding="utf-8"
        )

    def list_books(self) -> List[Dict]:
        return list(self.books_meta.values())

    def get_book(self, book_id: str) -> Optional[Dict]:
        return self.books_meta.get(book_id)

    def _slug(self, s: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9]+", "_", s.lower()).strip("_")
        return s[:44] or "book"

    def _parse_pdf(self, path: str) -> Tuple[List[Dict], Optional[List[Dict]]]:
        doc = fitz.open(path)
        pages = [
            {"page": i + 1, "text": page.get_text("text")}
            for i, page in enumerate(doc)
        ]
        outline = []
        toc = doc.get_toc()  # [[level, title, page], ...]
        for level, title, page_num in toc:
            if level == 1 and title.strip():
                outline.append({"title": title.strip(), "page": page_num})
        doc.close()
        return pages, outline if outline else None

    def _parse_docx(self, path: str) -> Tuple[List[Dict], Optional[List[Dict]]]:
        doc = Document(path)
        full_text, outline = [], []
        para_buf, page_num = [], 1
        PARAS_PER_PAGE = 30
        for para in doc.paragraphs:
            text = para.text or ""
            style = (para.style.name or "").lower() if para.style else ""
            if style.startswith("heading 1") and text.strip():
                outline.append({"title": text.strip(), "page": page_num})
            para_buf.append(text)
            if len(para_buf) >= PARAS_PER_PAGE:
                full_text.append({"page": page_num, "text": "\n".join(para_buf)})
                page_num += 1
                para_buf = []
        if para_buf:
            full_text.append({"page": page_num, "text": "\n".join(para_buf)})
        return full_text, outline if outline else None

    def _parse_txt(self, path: str) -> Tuple[List[Dict], Optional[List[Dict]]]:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        pages = []
        i, page_num = 0, 1
        while i < len(text):
            pages.append({"page": page_num, "text": text[i : i + 3000]})
            i += 3000
            page_num += 1
        return pages, None

    def _detect_chapters_from_regex(self, pages: List[Dict]) -> List[Dict]:
        chapters = []
        for p in pages:
            for m in CHAPTER_REGEX.finditer(p["text"]):
                num_str = m.group(1)
                title = m.group(2).strip()
                try:
                    num = int(num_str)
                except ValueError:
                    num = _roman_to_int(num_str)
                if num is None:
                    continue
                if any(c["number"] == num for c in chapters):
                    continue
                chapters.append(
                    {
                        "number": num,
                        "title": title or f"Chapter {num}",
                        "page_start": p["page"],
                    }
                )
        return sorted(chapters, key=lambda c: c["number"])

    def _chapter_map(self, pages, outline) -> List[Dict]:
        if outline:
            chapters = []
            for i, item in enumerate(outline):
                m = re.match(
                    r"(?:Chapter|CHAPTER)\s*(\d+|[IVXLCDM]+)", item["title"]
                )
                if m:
                    try:
                        num = int(m.group(1))
                    except ValueError:
                        num = _roman_to_int(m.group(1)) or (i + 1)
                else:
                    num = i + 1
                clean_title = re.sub(
                    r"^(?:Chapter|CHAPTER)\s*\d+[\.\s:—–\-]*",
                    "",
                    item["title"],
                ).strip() or item["title"]
                chapters.append(
                    {
                        "number": num,
                        "title": clean_title,
                        "page_start": item["page"],
                    }
                )
            return chapters
        return self._detect_chapters_from_regex(pages)

    def _assign_chapters(
        self, pages: List[Dict], chapters: List[Dict]
    ) -> List[Dict]:
        if not chapters:
            for p in pages:
                p["chapter_number"] = 0
                p["chapter_title"] = "Untitled"
            return pages
        sorted_ch = sorted(chapters, key=lambda c: c["page_start"])
        for p in pages:
            assigned = sorted_ch[0]
            for c in sorted_ch:
                if c["page_start"] <= p["page"]:
                    assigned = c
                else:
                    break
            p["chapter_number"] = assigned["number"]
            p["chapter_title"] = assigned["title"]
        return pages

    def _chunk_pages(
        self,
        pages: List[Dict],
        book_title: str,
        target_tokens: int = 512,
        overlap: int = 64,
    ) -> List[Dict]:
        chunks = []
        chunk_idx = 0
        for page in pages:
            text = page["text"]
            if not text or not text.strip():
                continue
            tokens = self.tokenizer.encode(text)
            i = 0
            while i < len(tokens):
                window = tokens[i : i + target_tokens]
                if len(window) < 30:
                    break
                chunk_text = self.tokenizer.decode(window).strip()
                if chunk_text:
                    chunks.append(
                        {
                            "text": chunk_text,
                            "metadata": {
                                "book_title": book_title,
                                "chapter_number": int(page.get("chapter_number", 0)),
                                "chapter_title": page.get("chapter_title", ""),
                                "page_number": int(page["page"]),
                                "chunk_index": chunk_idx,
                            },
                        }
                    )
                    chunk_idx += 1
                i += target_tokens - overlap
        return chunks

    def _extract_book_summary(self, sample_text: str, fallback_title: str) -> Dict:
        if not self.anthropic:
            return {
                "title": fallback_title,
                "author": "Unknown",
                "domain": "General",
                "academic_level": "Introductory",
                "key_themes": [],
            }
        prompt = (
            "Read the opening pages of a book and extract structured metadata.\n\n"
            "Return ONLY a valid JSON object (no preamble, no markdown fences) with exactly these keys:\n"
            "- title (string)\n"
            "- author (string)\n"
            "- domain (string — e.g., \"Machine Learning\", \"World Literature\", \"Philosophy\", \"Software Design\")\n"
            "- academic_level (string — one of: \"Introductory\", \"Intermediate\", \"Advanced\", \"Graduate\")\n"
            "- key_themes (array of 3-6 short strings)\n\n"
            "If a field cannot be determined, make a best inference from style and content.\n\n"
            f"OPENING PAGES:\n\"\"\"\n{sample_text[:12000]}\n\"\"\"\n"
        )
        try:
            msg = self.anthropic.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=600,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = msg.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE)
            data = json.loads(raw)
            data.setdefault("title", fallback_title)
            data.setdefault("author", "Unknown")
            data.setdefault("domain", "General")
            data.setdefault("academic_level", "Introductory")
            data.setdefault("key_themes", [])
            return data
        except Exception as e:
            return {
                "title": fallback_title,
                "author": "Unknown",
                "domain": "General",
                "academic_level": "Introductory",
                "key_themes": [],
                "_summary_error": str(e),
            }

    def ingest(self, path: str, original_name: str = "") -> Dict:
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            pages, outline = self._parse_pdf(path)
        elif ext == ".docx":
            pages, outline = self._parse_docx(path)
        elif ext == ".txt":
            pages, outline = self._parse_txt(path)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        chapters = self._chapter_map(pages, outline)
        self._assign_chapters(pages, chapters)

        # ~3000 tokens worth of text
        sample = " ".join(p["text"] for p in pages[:30])[:15000]
        fallback_title = Path(original_name or path).stem
        book_summary = self._extract_book_summary(sample, fallback_title)

        if not chapters:
            chapters = [
                {"number": 1, "title": book_summary["title"], "page_start": 1}
            ]

        book_title = book_summary["title"]
        slug = self._slug(book_title)
        book_id = hashlib.sha1(f"{book_title}|{path}".encode()).hexdigest()[:12]

        chunks = self._chunk_pages(pages, book_title)

        collection_name = f"book_{slug}_{book_id}"
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        collection = self.client.create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )

        BATCH = 64
        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]
            texts = [c["text"] for c in batch]
            embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()
            collection.add(
                ids=[f"chunk_{c['metadata']['chunk_index']}" for c in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[c["metadata"] for c in batch],
            )

        meta = {
            "book_id": book_id,
            "collection": collection_name,
            "book_summary": book_summary,
            "chapters": chapters,
            "chunk_count": len(chunks),
            "page_count": len(pages),
            "source_file": str(path),
            "status": "ready",
        }
        self.books_meta[book_id] = meta
        self._save_meta()
        return meta
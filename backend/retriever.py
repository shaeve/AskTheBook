"""ChromaDB retrieval with MMR (Maximal Marginal Relevance)."""
import os
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_data"))
EMBED_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class Retriever:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)

    def _resolve_collection(self, book_id: str):
        for c in self.client.list_collections():
            if c.name.endswith(book_id):
                return self.client.get_collection(c.name)
        return None

    def query(
        self,
        book_id: str,
        query: str,
        k: int = 6,
        chapter: Optional[int] = None,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
    ) -> List[Dict]:
        collection = self._resolve_collection(book_id)
        if not collection:
            return []

        q_embedding = self.embedder.encode(query).tolist()
        fetch_k = k * 3 if use_mmr else k
        where = {"chapter_number": {"$eq": int(chapter)}} if chapter else None

        try:
            results = collection.query(
                query_embeddings=[q_embedding],
                n_results=fetch_k,
                where=where,
                include=["documents", "metadatas", "embeddings", "distances"],
            )
        except Exception:
            # Retry without filter if filter syntax fails
            results = collection.query(
                query_embeddings=[q_embedding],
                n_results=fetch_k,
                include=["documents", "metadatas", "embeddings", "distances"],
            )

        if not results.get("ids") or not results["ids"][0]:
            return []

        candidates = []
        for i in range(len(results["ids"][0])):
            candidates.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "embedding": results["embeddings"][0][i]
                    if results.get("embeddings")
                    else None,
                    "distance": results["distances"][0][i],
                }
            )

        if not use_mmr or len(candidates) <= k:
            for c in candidates:
                c.pop("embedding", None)
            return candidates[:k]

        return self._mmr(q_embedding, candidates, k, mmr_lambda)

    def _mmr(
        self,
        query_embedding: List[float],
        candidates: List[Dict],
        k: int,
        lam: float,
    ) -> List[Dict]:
        q = np.array(query_embedding)
        for c in candidates:
            c["_emb"] = (
                np.array(c["embedding"]) if c.get("embedding") is not None else None
            )
        remaining = [c for c in candidates if c["_emb"] is not None]
        if not remaining:
            return candidates[:k]

        for c in remaining:
            c["_q_sim"] = _cosine(q, c["_emb"])

        first = max(remaining, key=lambda c: c["_q_sim"])
        selected = [first]
        remaining.remove(first)

        while len(selected) < k and remaining:
            best, best_score = None, -1e9
            for c in remaining:
                max_div = max(_cosine(c["_emb"], s["_emb"]) for s in selected)
                score = lam * c["_q_sim"] - (1 - lam) * max_div
                if score > best_score:
                    best_score = score
                    best = c
            selected.append(best)
            remaining.remove(best)

        for c in selected:
            c.pop("_emb", None)
            c.pop("_q_sim", None)
            c.pop("embedding", None)
        return selected

    def get_chapter_chunks(self, book_id: str, chapter: int) -> List[Dict]:
        collection = self._resolve_collection(book_id)
        if not collection:
            return []
        results = collection.get(
            where={"chapter_number": {"$eq": int(chapter)}},
            include=["documents", "metadatas"],
        )
        chunks = []
        for i, doc in enumerate(results.get("documents", []) or []):
            chunks.append(
                {
                    "id": results["ids"][i],
                    "text": doc,
                    "metadata": results["metadatas"][i],
                }
            )
        return chunks

    def sample_chunks(self, book_id: str, n: int = 5) -> List[Dict]:
        collection = self._resolve_collection(book_id)
        if not collection:
            return []
        results = collection.get(limit=n, include=["documents", "metadatas"])
        chunks = []
        for i, doc in enumerate(results.get("documents", []) or []):
            chunks.append(
                {
                    "id": results["ids"][i],
                    "text": doc,
                    "metadata": results["metadatas"][i],
                }
            )
        return chunks

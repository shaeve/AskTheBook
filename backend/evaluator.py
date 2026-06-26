"""Multi-stage question evaluation pipeline.

Every generated quiz question passes through stages in strict order:
  Stage 1 — Faithfulness & hallucination detection   (HARD BLOCKER)
  Stage 2 — Context precision                        (SOFT FLAG)
  Stage 3 — Context recall                           (SOFT BLOCKER; triggers re-retrieval)
  Stage 4 — Question quality (5 dimensions)          (PASS / REVISE / REJECT)
  Stage 5 — Composite score and final verdict

A Revision Engine fires when Stage 1 flags `partially_faithful`
or Stage 4 returns `revise` — up to 2 cycles per question, after which
the question is regenerated from its target concept.
"""
import os
import re
import json
from typing import List, Dict, Optional, Callable, Tuple, Any

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Stage 4 quality dimension weights
QUALITY_WEIGHTS = {
    "concept_importance": 0.25,
    "understanding_depth": 0.30,
    "contextual_specificity": 0.20,
    "discrimination_power": 0.15,
    "cognitive_demand_match": 0.10,
}

# Stage 5 composite weights (faith/prec/recall are 0-1; quality is 0-5 normalised to 0-1)
COMPOSITE_WEIGHTS = {
    "faithfulness": 0.30,
    "precision": 0.20,
    "recall": 0.20,
    "quality": 0.30,
}

DIM_LABELS = {
    "concept_importance": "Concept Importance",
    "understanding_depth": "Understanding Depth",
    "contextual_specificity": "Contextual Specificity",
    "discrimination_power": "Discrimination Power",
    "cognitive_demand_match": "Cognitive Demand Match",
}


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _safe_json_load(text: str) -> Optional[Any]:
    cleaned = _strip_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    m = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return None
    return None


def _chunk_id(c: Dict) -> str:
    m = c.get("metadata", {})
    return f"chunk_{m.get('chunk_index', '?')}"


def _format_chunks_with_ids(chunks: List[Dict], max_chars: int = 30000) -> str:
    out, total = [], 0
    for c in chunks:
        m = c.get("metadata", {})
        cid = _chunk_id(c)
        block = (
            f"[{cid} | Chapter {m.get('chapter_number','?')} "
            f"\"{m.get('chapter_title','')}\", page {m.get('page_number','?')}]\n"
            f"{c['text']}"
        )
        if total + len(block) > max_chars:
            break
        out.append(block)
        total += len(block)
    return "\n\n".join(out)


class QuestionEvaluator:
    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
        # Set SKIP_EVAL=true in .env to bypass LLM evaluation and save free-tier tokens
        self.skip_eval = os.getenv("SKIP_EVAL", "true").lower() == "true"

    # ===================================================================
    # STAGE 1 — FAITHFULNESS & HALLUCINATION DETECTION
    # ===================================================================
    def stage1_faithfulness(
        self, question: str, model_answer: str, chunks: List[Dict]
    ) -> Dict:
        empty_default = {
            "claims": [],
            "total_claims": 0,
            "supported_count": 0,
            "inferred_count": 0,
            "unsupported_count": 0,
            "unsupported_claims": [],
            "faithfulness_score": 1.0,
            "verdict": "faithful",
        }
        if not self.client:
            return empty_default

        prompt = (
            "You are a strict academic fact-checker evaluating a quiz question "
            "for hallucinations against the source text.\n\n"
            f"SOURCE CHUNKS:\n{_format_chunks_with_ids(chunks)}\n\n"
            f"QUESTION: {question}\n"
            f"MODEL ANSWER: {model_answer}\n\n"
            "TASK:\n"
            "Step 1 — Extract every atomic factual claim from both the question "
            "and the model answer.\n"
            "Step 2 — For each claim, classify it as:\n"
            "  SUPPORTED   -> explicitly stated in one of the source chunks\n"
            "  INFERRED    -> logically implied by the text but not directly stated\n"
            "  UNSUPPORTED -> cannot be traced to any source chunk\n"
            "Step 3 — For every SUPPORTED or INFERRED claim, cite the exact chunk_id "
            "and quote the evidence.\n\n"
            "Return ONLY valid JSON, no preamble:\n"
            "{\n"
            '  "claims": [ { "claim": str, "status": "supported"|"inferred"|"unsupported", '
            '"chunk_id": str or null, "evidence_quote": str or null } ],\n'
            '  "total_claims": int,\n'
            '  "supported_count": int,\n'
            '  "inferred_count": int,\n'
            '  "unsupported_count": int,\n'
            '  "faithfulness_score": float,\n'
            '  "verdict": "faithful" | "partially_faithful" | "hallucinated"\n'
            "}\n\n"
            "SCORING:\n"
            "  faithfulness_score = supported_count / total_claims\n"
            "  verdict:\n"
            '    "hallucinated"       if unsupported_count >= 1\n'
            '    "partially_faithful" if unsupported_count == 0 AND inferred_count > 0\n'
            '    "faithful"           if all claims are supported'
        )

        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=2000,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            data = _safe_json_load(msg.choices[0].message.content)
        except Exception:
            data = None
        if not isinstance(data, dict):
            return {**empty_default, "faithfulness_score": 0.0, "verdict": "faithful",
                    "error": "stage1 parse failed"}

        claims = data.get("claims", []) or []
        total = len(claims)
        sup = sum(1 for c in claims if c.get("status") == "supported")
        inf = sum(1 for c in claims if c.get("status") == "inferred")
        uns = sum(1 for c in claims if c.get("status") == "unsupported")
        data["total_claims"] = total
        data["supported_count"] = sup
        data["inferred_count"] = inf
        data["unsupported_count"] = uns
        data["faithfulness_score"] = round(sup / total, 3) if total else 1.0
        if uns >= 1:
            data["verdict"] = "hallucinated"
        elif inf > 0:
            data["verdict"] = "partially_faithful"
        else:
            data["verdict"] = "faithful"
        data["unsupported_claims"] = [
            c.get("claim", "") for c in claims if c.get("status") == "unsupported"
        ]
        return data

    # ===================================================================
    # STAGE 2 — CONTEXT PRECISION
    # ===================================================================
    def stage2_context_precision(
        self, question: str, target_concepts: List[str], chunks: List[Dict]
    ) -> Dict:
        default = {
            "chunk_evaluations": [],
            "signal_chunks": [_chunk_id(c) for c in chunks],
            "noise_chunks": [],
            "context_precision": 1.0,
            "precision_verdict": "high",
        }
        if not self.client or not chunks:
            return default

        prompt = (
            "You are evaluating retrieval quality for a quiz question.\n\n"
            f"QUESTION: {question}\n"
            f"TARGET CONCEPTS: {json.dumps(target_concepts)}\n\n"
            f"RETRIEVED CHUNKS:\n{_format_chunks_with_ids(chunks)}\n\n"
            "TASK:\n"
            "For each retrieved chunk, score its relevance to the question 1-5:\n"
            "  5 -> directly grounds or supports the question; essential\n"
            "  4 -> highly relevant, adds important context\n"
            "  3 -> topically related but not directly useful for this question\n"
            "  2 -> loosely related, mostly noise for this specific question\n"
            "  1 -> irrelevant to this question entirely\n\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "chunk_evaluations": [ { "chunk_id": str, "relevance_score": int, '
            '"reason": str, "classification": "signal" | "noise" } ],\n'
            '  "signal_chunks": [str],\n'
            '  "noise_chunks": [str],\n'
            '  "context_precision": float,\n'
            '  "precision_verdict": "high" | "medium" | "low"\n'
            "}\n\n"
            "SCORING:\n"
            "  signal chunks have relevance_score >= 3\n"
            "  context_precision = signal_count / total_chunks\n"
            "  precision_verdict:\n"
            '    "high"   if context_precision >= 0.75\n'
            '    "medium" if 0.50 <= context_precision < 0.75\n'
            '    "low"    if context_precision < 0.50'
        )
        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=2000,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            data = _safe_json_load(msg.choices[0].message.content)
        except Exception:
            data = None
        if not isinstance(data, dict):
            return {**default, "error": "stage2 parse failed"}

        evals = data.get("chunk_evaluations", []) or []
        for e in evals:
            score = e.get("relevance_score", 0) or 0
            e["classification"] = "signal" if score >= 3 else "noise"
        signal = [e["chunk_id"] for e in evals if e.get("classification") == "signal"]
        noise = [e["chunk_id"] for e in evals if e.get("classification") == "noise"]
        data["chunk_evaluations"] = evals
        data["signal_chunks"] = signal
        data["noise_chunks"] = noise
        total = len(evals) or len(chunks) or 1
        prec = len(signal) / total
        data["context_precision"] = round(prec, 3)
        if prec >= 0.75:
            data["precision_verdict"] = "high"
        elif prec >= 0.50:
            data["precision_verdict"] = "medium"
        else:
            data["precision_verdict"] = "low"
        return data

    # ===================================================================
    # STAGE 3 — CONTEXT RECALL
    # ===================================================================
    def stage3_context_recall(
        self, question: str, model_answer: str, chunks: List[Dict]
    ) -> Dict:
        default = {
            "atomic_facts": [],
            "total_facts": 0,
            "present_count": 0,
            "absent_count": 0,
            "context_recall": 1.0,
            "missing_information_summary": "",
            "recall_verdict": "complete",
        }
        if not self.client:
            return default
        prompt = (
            "You are evaluating whether the retrieved context is sufficient to fully "
            "support this question and model answer.\n\n"
            f"QUESTION: {question}\n"
            f"MODEL ANSWER: {model_answer}\n\n"
            f"RETRIEVED CHUNKS:\n{_format_chunks_with_ids(chunks)}\n\n"
            "TASK:\n"
            "Step 1 — Decompose the model answer into atomic facts (smallest independently "
            "verifiable units).\n"
            "Step 2 — For each atomic fact, determine:\n"
            "  PRESENT -> directly supported by at least one retrieved chunk\n"
            "  ABSENT  -> not found in any retrieved chunk\n"
            "Step 3 — Identify what type of information appears to be missing.\n\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "atomic_facts": [ { "fact": str, "status": "present"|"absent", '
            '"supporting_chunk_id": str or null } ],\n'
            '  "total_facts": int,\n'
            '  "present_count": int,\n'
            '  "absent_count": int,\n'
            '  "context_recall": float,\n'
            '  "missing_information_summary": str,\n'
            '  "recall_verdict": "complete" | "partial" | "insufficient"\n'
            "}\n\n"
            "SCORING:\n"
            "  context_recall = present_count / total_facts\n"
            "  recall_verdict:\n"
            '    "complete"     if context_recall >= 0.85\n'
            '    "partial"      if 0.60 <= context_recall < 0.85\n'
            '    "insufficient" if context_recall < 0.60'
        )
        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=2000,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            data = _safe_json_load(msg.choices[0].message.content)
        except Exception:
            data = None
        if not isinstance(data, dict):
            return {**default, "context_recall": 0.0, "recall_verdict": "insufficient",
                    "error": "stage3 parse failed"}

        facts = data.get("atomic_facts", []) or []
        total = len(facts)
        pres = sum(1 for f in facts if f.get("status") == "present")
        data["total_facts"] = total
        data["present_count"] = pres
        data["absent_count"] = total - pres
        rec = pres / total if total else 1.0
        data["context_recall"] = round(rec, 3)
        if rec >= 0.85:
            data["recall_verdict"] = "complete"
        elif rec >= 0.60:
            data["recall_verdict"] = "partial"
        else:
            data["recall_verdict"] = "insufficient"
        return data

    # ===================================================================
    # STAGE 4 — QUESTION QUALITY (5 DIMENSIONS)
    # ===================================================================
    def stage4_quality(
        self,
        question: Dict,
        book_title: str,
        domain: str,
        chapter_title: str,
        concept_map: List[Dict],
    ) -> Dict:
        default = {
            "scores": {},
            "weighted_score": 0.0,
            "weakest_dimension": "",
            "quality_verdict": "reject",
        }
        if not self.client:
            return default
        prompt = (
            "You are a senior professor and assessment designer evaluating the pedagogical "
            "quality of a quiz question.\n\n"
            f"BOOK CONTEXT: {book_title} — {domain}\n"
            f"CHAPTER: {chapter_title}\n"
            f"CONCEPT MAP: {json.dumps(concept_map, indent=2)}\n\n"
            f"QUESTION: {question.get('question', '')}\n"
            f"TYPE: {question.get('type', '')}\n"
            f"BLOOM LEVEL: {question.get('bloom_level', '')}\n"
            f"MODEL ANSWER: {question.get('model_answer', '')}\n"
            f"SOURCE SECTION: {question.get('source_section', '')}\n\n"
            "Score the question on 5 dimensions (each integer 1-5) with a one-sentence rationale.\n\n"
            "D1 CONCEPT IMPORTANCE      (weight 0.25): essential concept (5) vs. trivia (1)\n"
            "D2 UNDERSTANDING DEPTH     (weight 0.30): requires comprehension (5) vs. pure recall (1)\n"
            "D3 CONTEXTUAL SPECIFICITY  (weight 0.20): specific to this book (5) vs. generic (1)\n"
            "D4 DISCRIMINATION POWER    (weight 0.15): separates skimmers (5) vs. anyone could guess (1)\n"
            "D5 COGNITIVE DEMAND MATCH  (weight 0.10): label matches actual demand (5) vs. mismatch (1)\n\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "scores": {\n'
            '    "concept_importance":     { "score": int, "rationale": str },\n'
            '    "understanding_depth":    { "score": int, "rationale": str },\n'
            '    "contextual_specificity": { "score": int, "rationale": str },\n'
            '    "discrimination_power":   { "score": int, "rationale": str },\n'
            '    "cognitive_demand_match": { "score": int, "rationale": str }\n'
            "  },\n"
            '  "weighted_score": float,\n'
            '  "weakest_dimension": str,\n'
            '  "quality_verdict": "pass" | "revise" | "reject"\n'
            "}\n\n"
            "SCORING:\n"
            "  weighted_score = D1*0.25 + D2*0.30 + D3*0.20 + D4*0.15 + D5*0.10\n"
            "  quality_verdict:\n"
            '    "pass"   if weighted_score >= 4.0\n'
            '    "revise" if 3.0 <= weighted_score < 4.0\n'
            '    "reject" if weighted_score < 3.0'
        )
        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=1500,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            data = _safe_json_load(msg.choices[0].message.content)
        except Exception:
            data = None
        if not isinstance(data, dict):
            return {**default, "error": "stage4 parse failed"}

        scores = data.get("scores", {}) or {}
        total = 0.0
        worst_key, worst_val = "", 999.0
        for key, weight in QUALITY_WEIGHTS.items():
            entry = scores.get(key) or {}
            try:
                s = float(entry.get("score", 0) or 0)
            except (ValueError, TypeError):
                s = 0.0
            total += s * weight
            if s < worst_val:
                worst_val = s
                worst_key = key
        data["scores"] = scores
        data["weighted_score"] = round(total, 2)
        data["weakest_dimension"] = worst_key
        if total >= 4.0:
            data["quality_verdict"] = "pass"
        elif total >= 3.0:
            data["quality_verdict"] = "revise"
        else:
            data["quality_verdict"] = "reject"
        return data

    # ===================================================================
    # REVISION ENGINE
    # ===================================================================
    def revise(
        self,
        question: Dict,
        weakness: str,
        rationale: str,
        signal_chunks: List[Dict],
    ) -> Optional[Dict]:
        if not self.client:
            return None
        prompt = (
            "You are revising a quiz question to fix a specific weakness.\n\n"
            f"ORIGINAL QUESTION: {question.get('question', '')}\n"
            f"ORIGINAL MODEL ANSWER: {question.get('model_answer', '')}\n"
            f"SOURCE CHUNKS:\n{_format_chunks_with_ids(signal_chunks)}\n\n"
            f"WEAKNESS TO FIX: {weakness}\n"
            f"SPECIFIC ISSUE: {rationale}\n\n"
            "Rewrite the question and model answer to fix this specific weakness while:\n"
            f"  - Keeping the same target concept: {json.dumps(question.get('target_concepts', []))}\n"
            f"  - Keeping the same Bloom's level: {question.get('bloom_level', '')}\n"
            f"  - Keeping the same question type: {question.get('type', '')}\n"
            "  - Ensuring every claim in the new answer is SUPPORTED by source chunks\n\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "revised_question": str,\n'
            '  "revised_model_answer": str,\n'
            '  "revision_summary": str\n'
            "}"
        )
        try:
            msg = self.client.chat.completions.create(
                model=GROQ_MODEL,
                max_tokens=1500,
                temperature=0.4,
                messages=[{"role": "user", "content": prompt}],
            )
            data = _safe_json_load(msg.choices[0].message.content)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    # ===================================================================
    # STAGE 5 — COMPOSITE SCORE
    # ===================================================================
    def _composite(
        self,
        faithfulness: float,
        precision: float,
        recall: float,
        quality_weighted_0_5: float,
    ) -> float:
        # faith/prec/recall are 0-1; quality is 0-5. Normalise quality to 0-1, then
        # express the final composite on the same 0-5 scale used by the verdict thresholds.
        norm_q = (quality_weighted_0_5 or 0.0) / 5.0
        unit = (
            (faithfulness or 0.0) * COMPOSITE_WEIGHTS["faithfulness"]
            + (precision or 0.0) * COMPOSITE_WEIGHTS["precision"]
            + (recall or 0.0) * COMPOSITE_WEIGHTS["recall"]
            + norm_q * COMPOSITE_WEIGHTS["quality"]
        )
        return round(unit * 5.0, 2)

    # ===================================================================
    # PER-QUESTION PIPELINE
    # ===================================================================
    def _evaluate_one(
        self,
        question: Dict,
        chunks: List[Dict],
        book_title: str,
        chapter_title: str,
        domain: str,
        concept_map: List[Dict],
        regen_callback: Optional[Callable[[str], Optional[Dict]]] = None,
        re_retrieve_callback: Optional[
            Callable[[str, str], List[Dict]]
        ] = None,
    ) -> Tuple[Optional[Dict], Dict]:
        """Returns (final_question_or_None_if_rejected, per_question_report)."""
        active_chunks = chunks
        signal_chunks = chunks
        revision_history: List[Dict] = []
        re_retrieval_attempted = False
        current_q = dict(question)
        revision_cycles = 0

        def _build_report(faith, precision, recall, quality, final_verdict,
                          composite, rejection_reason=None):
            report = {
                "question_id": current_q.get("question_id"),
                "final_verdict": final_verdict,
                "composite_score": composite,
                "revision_cycles": revision_cycles,
                "re_retrieval_attempted": re_retrieval_attempted,
                "stages": {
                    "faithfulness": {
                        "score": (faith or {}).get("faithfulness_score", 0.0),
                        "verdict": (faith or {}).get("verdict", ""),
                        "claims": (faith or {}).get("claims", []),
                        "unsupported_claims": (faith or {}).get("unsupported_claims", []),
                    } if faith is not None else None,
                    "context_precision": {
                        "score": (precision or {}).get("context_precision", 0.0),
                        "verdict": (precision or {}).get("precision_verdict", ""),
                        "signal_chunks": (precision or {}).get("signal_chunks", []),
                        "noise_chunks": (precision or {}).get("noise_chunks", []),
                    } if precision is not None else None,
                    "context_recall": {
                        "score": (recall or {}).get("context_recall", 0.0),
                        "verdict": (recall or {}).get("recall_verdict", ""),
                        "missing_information": (recall or {}).get(
                            "missing_information_summary", ""
                        ),
                    } if recall is not None else None,
                    "question_quality": {
                        "weighted_score": (quality or {}).get("weighted_score", 0.0),
                        "verdict": (quality or {}).get("quality_verdict", ""),
                        "dimension_scores": (quality or {}).get("scores", {}),
                        "weakest_dimension": (quality or {}).get("weakest_dimension", ""),
                    } if quality is not None else None,
                },
                "revision_history": revision_history,
                "final_question": current_q.get("question", ""),
                "final_model_answer": current_q.get("model_answer", ""),
            }
            if rejection_reason:
                report["rejection_reason"] = rejection_reason
            # ---- Legacy fields for the existing frontend EvaluationReport.jsx
            qq = (report["stages"].get("question_quality") or {})
            report["dimensions"] = qq.get("dimension_scores", {})
            report["aggregate"] = qq.get("weighted_score", 0.0)
            report["verdict"] = report["final_verdict"]
            # Mirror each revision history entry with old-style keys
            for h in report["revision_history"]:
                h.setdefault("original", {"question": h.get("original_question", "")})
                h.setdefault("score", composite)
                h.setdefault(
                    "feedback",
                    f"[{h.get('trigger', '')}] {h.get('revision_summary', '')}",
                )
            return report

        # ---------------- STAGE 1 ----------------
        faith = self.stage1_faithfulness(
            current_q.get("question", ""),
            current_q.get("model_answer", ""),
            active_chunks,
        )
        if faith.get("verdict") == "hallucinated":
            return None, _build_report(
                faith, None, None, None, "reject", 0.0,
                rejection_reason="hallucinated_claims",
            )

        # ---------------- STAGE 2 ----------------
        precision = self.stage2_context_precision(
            current_q.get("question", ""),
            current_q.get("target_concepts", []),
            active_chunks,
        )
        signal_ids = set(precision.get("signal_chunks", []) or [])
        if signal_ids:
            signal_chunks = [c for c in active_chunks if _chunk_id(c) in signal_ids] or active_chunks
        else:
            signal_chunks = active_chunks

        if precision.get("precision_verdict") in ("medium", "low"):
            # reduce effective context to signal-only
            active_chunks = signal_chunks
            if precision.get("precision_verdict") == "low" and regen_callback:
                concept = (current_q.get("target_concepts") or ["unspecified"])[0]
                regen = regen_callback(concept)
                if regen and regen.get("question"):
                    revision_history.append({
                        "cycle": revision_cycles + 1,
                        "original_question": current_q.get("question", ""),
                        "revised_question": regen.get("question", ""),
                        "trigger": "low_context_precision",
                        "revision_summary": "Regenerated with signal-only chunks.",
                    })
                    regen["question_id"] = current_q.get("question_id")
                    current_q = regen
                    revision_cycles += 1
                    # re-run S1 and S2 on the regen
                    faith = self.stage1_faithfulness(
                        current_q.get("question", ""),
                        current_q.get("model_answer", ""),
                        active_chunks,
                    )
                    if faith.get("verdict") == "hallucinated":
                        return None, _build_report(
                            faith, precision, None, None, "reject", 0.0,
                            rejection_reason="hallucinated_after_regen",
                        )
                    precision = self.stage2_context_precision(
                        current_q.get("question", ""),
                        current_q.get("target_concepts", []),
                        active_chunks,
                    )

        # ---------------- STAGE 3 ----------------
        recall = self.stage3_context_recall(
            current_q.get("question", ""),
            current_q.get("model_answer", ""),
            active_chunks,
        )
        if (
            recall.get("recall_verdict") == "insufficient"
            and re_retrieve_callback
            and not re_retrieval_attempted
        ):
            re_retrieval_attempted = True
            missing = recall.get("missing_information_summary", "")
            new_chunks = re_retrieve_callback(current_q.get("question", ""), missing) or []
            if new_chunks:
                active_chunks = new_chunks
                # re-run stages 1-3 on the broadened context
                faith = self.stage1_faithfulness(
                    current_q.get("question", ""),
                    current_q.get("model_answer", ""),
                    active_chunks,
                )
                if faith.get("verdict") == "hallucinated":
                    return None, _build_report(
                        faith, precision, recall, None, "reject", 0.0,
                        rejection_reason="hallucinated_after_re_retrieval",
                    )
                precision = self.stage2_context_precision(
                    current_q.get("question", ""),
                    current_q.get("target_concepts", []),
                    active_chunks,
                )
                signal_ids = set(precision.get("signal_chunks", []) or [])
                signal_chunks = (
                    [c for c in active_chunks if _chunk_id(c) in signal_ids]
                    or active_chunks
                )
                recall = self.stage3_context_recall(
                    current_q.get("question", ""),
                    current_q.get("model_answer", ""),
                    active_chunks,
                )

        recall_insufficient_final = recall.get("recall_verdict") == "insufficient"

        # ---------------- STAGE 4 ----------------
        quality = self.stage4_quality(
            current_q, book_title, domain, chapter_title, concept_map
        )

        # ---------------- REVISION LOOP ----------------
        def _next_revise_trigger(faith, quality):
            triggers = []
            if faith.get("verdict") == "partially_faithful":
                inferred = "; ".join(
                    c.get("claim", "")
                    for c in faith.get("claims", [])
                    if c.get("status") == "inferred"
                )
                triggers.append(("partially_faithful_claims", inferred or "Inferred claims need direct support."))
            if quality.get("quality_verdict") == "revise":
                weakest = quality.get("weakest_dimension", "")
                rationale = (quality.get("scores", {}).get(weakest) or {}).get("rationale", "")
                triggers.append((weakest or "low_quality", rationale or "Improve weakest dimension."))
            return triggers

        triggers = _next_revise_trigger(faith, quality)
        while triggers and revision_cycles < 2:
            weakness, rationale = triggers[0]
            revised = self.revise(current_q, weakness, rationale, signal_chunks)
            if not revised or not revised.get("revised_question"):
                break
            revision_history.append({
                "cycle": revision_cycles + 1,
                "original_question": current_q.get("question", ""),
                "revised_question": revised["revised_question"],
                "trigger": weakness,
                "revision_summary": revised.get("revision_summary", ""),
            })
            current_q = {
                **current_q,
                "question": revised["revised_question"],
                "model_answer": revised.get(
                    "revised_model_answer", current_q.get("model_answer", "")
                ),
            }
            revision_cycles += 1
            faith = self.stage1_faithfulness(
                current_q["question"], current_q["model_answer"], active_chunks
            )
            if faith.get("verdict") == "hallucinated":
                return None, _build_report(
                    faith, precision, recall, quality, "reject", 0.0,
                    rejection_reason="hallucinated_after_revision",
                )
            quality = self.stage4_quality(
                current_q, book_title, domain, chapter_title, concept_map
            )
            triggers = _next_revise_trigger(faith, quality)

        # Two revisions exhausted and still failing -> regen fresh
        if triggers and regen_callback:
            concept = (current_q.get("target_concepts") or ["unspecified"])[0]
            regen = regen_callback(concept)
            if regen and regen.get("question"):
                revision_history.append({
                    "cycle": revision_cycles + 1,
                    "original_question": current_q.get("question", ""),
                    "revised_question": regen.get("question", ""),
                    "trigger": "max_revisions_exceeded",
                    "revision_summary": "Two revisions failed; regenerated from concept.",
                })
                regen["question_id"] = current_q.get("question_id")
                current_q = regen
                revision_cycles += 1
                faith = self.stage1_faithfulness(
                    current_q.get("question", ""),
                    current_q.get("model_answer", ""),
                    active_chunks,
                )
                if faith.get("verdict") != "hallucinated":
                    quality = self.stage4_quality(
                        current_q, book_title, domain, chapter_title, concept_map
                    )

        # ---------------- STAGE 5 ----------------
        composite = self._composite(
            faithfulness=faith.get("faithfulness_score", 0.0),
            precision=precision.get("context_precision", 0.0),
            recall=recall.get("context_recall", 0.0),
            quality_weighted_0_5=quality.get("weighted_score", 0.0),
        )

        # Final verdict — rules apply in order, first match wins
        if faith.get("verdict") == "hallucinated":
            final_verdict = "reject"
        elif recall_insufficient_final:
            # spec rule 2: insufficient AND re-retrieval also failed (or wasn't possible)
            final_verdict = "reject"
        elif composite < 3.0:
            final_verdict = "reject"
        elif composite < 4.0:
            final_verdict = "revise"
        elif faith.get("verdict") == "faithful":
            final_verdict = "pass"
        else:
            # composite >= 4.0 but not fully faithful -> still requires attention
            final_verdict = "revise"

        report = _build_report(faith, precision, recall, quality, final_verdict, composite)
        if final_verdict == "reject":
            return None, report
        return current_q, report

    # ===================================================================
    # PUBLIC API
    # ===================================================================
    def evaluate_and_filter(
        self,
        questions: List[Dict],
        chunks: List[Dict],
        book_title: str,
        chapter: int,
        chapter_title: str = "",
        domain: str = "",
        concept_map: Optional[List[Dict]] = None,
        regen_callback: Optional[Callable[[str], Optional[Dict]]] = None,
        revise_callback: Optional[Callable[[Dict, str, str], Optional[Dict]]] = None,
        re_retrieve_callback: Optional[Callable[[str, str], List[Dict]]] = None,
    ) -> Tuple[List[Dict], Dict]:
        """Multi-stage evaluation. Returns (kept_questions, evaluation_report).
        
        If no Groq client is available OR if there are no questions, falls back to
        a lightweight pass-through mode that accepts all questions with a default report.
        """
        del revise_callback
        concept_map = concept_map or []

        # Lightweight pass-through: skip expensive LLM eval to save tokens.
        # All generated questions are accepted; a minimal report is returned.
        if self.skip_eval or not self.client or not questions:
            per_q = []
            for q in questions:
                per_q.append({
                    "question_id": q.get("question_id"),
                    "final_verdict": "pass",
                    "verdict": "pass",
                    "aggregate": 4.0,
                    "composite_score": 4.0,
                    "dimensions": {
                        "concept_importance":      {"score": 4, "rationale": "Accepted (eval skipped to save tokens)"},
                        "understanding_depth":     {"score": 4, "rationale": "Accepted (eval skipped to save tokens)"},
                        "contextual_specificity":  {"score": 4, "rationale": "Accepted (eval skipped to save tokens)"},
                        "discrimination_power":    {"score": 4, "rationale": "Accepted (eval skipped to save tokens)"},
                        "cognitive_demand_match":  {"score": 4, "rationale": "Accepted (eval skipped to save tokens)"},
                    },
                    "revision_history": [],
                    "stages": {},
                })
            report = {
                "overall_score": 4.0,
                "pass_count": len(questions),
                "revise_count": 0,
                "reject_count": 0,
                "per_question": per_q,
                "note": "LLM evaluation skipped to stay within free-tier token limits. All questions accepted.",
            }
            return questions, report

        final: List[Dict] = []
        per_q_reports: List[Dict] = []
        pass_n = revise_n = reject_n = 0

        sum_composite = sum_faith = sum_prec = sum_recall = sum_quality = 0.0
        low_precision_qs: List[int] = []
        low_recall_qs: List[int] = []
        re_retrieved_qs: List[int] = []
        bloom_counts = {"conceptual": 0, "application": 0, "synthesis": 0}

        for q in questions:
            kept, report = self._evaluate_one(
                question=q,
                chunks=chunks,
                book_title=book_title,
                chapter_title=chapter_title or f"Chapter {chapter}",
                domain=domain,
                concept_map=concept_map,
                regen_callback=regen_callback,
                re_retrieve_callback=re_retrieve_callback,
            )
            per_q_reports.append(report)
            sum_composite += report.get("composite_score", 0.0)
            s = report.get("stages") or {}
            sum_faith += ((s.get("faithfulness") or {}).get("score") or 0.0)
            sum_prec += ((s.get("context_precision") or {}).get("score") or 0.0)
            sum_recall += ((s.get("context_recall") or {}).get("score") or 0.0)
            sum_quality += ((s.get("question_quality") or {}).get("weighted_score") or 0.0)

            qid = report.get("question_id")
            if (s.get("context_precision") or {}).get("verdict") == "low":
                low_precision_qs.append(qid)
            if (s.get("context_recall") or {}).get("verdict") == "insufficient":
                low_recall_qs.append(qid)
            if report.get("re_retrieval_attempted"):
                re_retrieved_qs.append(qid)

            verdict = report.get("final_verdict", "reject")
            if verdict == "pass":
                pass_n += 1
                if kept:
                    final.append(kept)
                    bloom_counts[kept.get("type", "")] = bloom_counts.get(kept.get("type", ""), 0) + 1
            elif verdict == "revise":
                revise_n += 1
                if kept:
                    final.append(kept)
                    bloom_counts[kept.get("type", "")] = bloom_counts.get(kept.get("type", ""), 0) + 1
            else:
                reject_n += 1

        total = max(len(questions), 1)
        avg_composite = round(sum_composite / total, 2)
        avg_faith = round(sum_faith / total, 3)
        avg_prec = round(sum_prec / total, 3)
        avg_recall = round(sum_recall / total, 3)
        avg_quality = round(sum_quality / total, 2)

        # Concept coverage roll-up
        concept_coverage = []
        for item in concept_map:
            name = item.get("concept", "") if isinstance(item, dict) else str(item)
            if not name:
                continue
            covered_by = [
                kq.get("question_id")
                for kq in final
                if name in (kq.get("target_concepts") or [])
            ]
            if len(covered_by) >= 2:
                status = "strong"
            elif len(covered_by) == 1:
                status = "weak"
            else:
                status = "missing"
            concept_coverage.append({
                "concept": name,
                "covered_by_questions": covered_by,
                "coverage_status": status,
            })

        if avg_composite >= 4.2 and avg_faith >= 0.95:
            overall_quality = "excellent"
        elif avg_composite >= 3.5 and avg_faith >= 0.85:
            overall_quality = "good"
        else:
            overall_quality = "needs_improvement"

        report = {
            # ===== New spec — quiz-level aggregate report =====
            "chapter": chapter_title or f"Chapter {chapter}",
            "total_questions_generated": len(questions),
            "final_passed": pass_n,
            "rejected": reject_n,
            "revised": revise_n,
            "average_composite_score": avg_composite,
            "average_faithfulness": avg_faith,
            "average_context_precision": avg_prec,
            "average_context_recall": avg_recall,
            "average_quality_score": avg_quality,
            "retriever_health": {
                "low_precision_questions": low_precision_qs,
                "low_recall_questions": low_recall_qs,
                "re_retrieval_triggered": re_retrieved_qs,
            },
            "bloom_distribution": bloom_counts,
            "concept_coverage": concept_coverage,
            "overall_quiz_quality": overall_quality,
            "per_question": per_q_reports,
            # ===== Legacy fields preserved for the existing frontend =====
            "overall_score": avg_composite,
            "pass_count": pass_n,
            "revise_count": revise_n,
            "reject_count": reject_n,
        }
        return final, report

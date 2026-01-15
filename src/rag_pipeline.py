from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import config


@dataclass
class RetrievedChunk:
    score: float
    chunk_id: int
    complaint_id: str
    product_category: str
    chunk_text: str
    issue: Optional[str] = None
    company: Optional[str] = None
    state: Optional[str] = None
    year_month: Optional[str] = None


class RAGPipeline:
    def __init__(
        self,
        index_path: Path = config.FAISS_INDEX_PATH,
        chunks_path: Path = config.FAISS_CHUNKS_PATH,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        generator_model_name: str = "google/flan-t5-small",
        retrieval_k: int = 5,
        max_context_chars: int = 1800,
    ) -> None:
        self.index_path = index_path
        self.chunks_path = chunks_path
        self.embedding_model_name = embedding_model_name
        self.generator_model_name = os.getenv("RAG_GENERATOR_MODEL", generator_model_name)
        self.retrieval_k = retrieval_k
        self.max_context_chars = max_context_chars

        self._embedder = None
        self._generator = None
        self._index = None
        self._chunks_df: Optional[pd.DataFrame] = None

    def _load(self) -> None:
        if self._index is None:
            import faiss

            if not self.index_path.exists():
                raise FileNotFoundError(f"FAISS index not found at {self.index_path}")
            self._index = faiss.read_index(str(self.index_path))

        if self._chunks_df is None:
            if not self.chunks_path.exists():
                raise FileNotFoundError(f"Chunk metadata not found at {self.chunks_path}")
            self._chunks_df = pd.read_csv(self.chunks_path, compression="gzip")

        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)

        if self._generator is None:
            from transformers import pipeline

            self._generator = pipeline(
                task="text2text-generation",
                model=self.generator_model_name,
            )

    @staticmethod
    def _extract_narrative(text: str) -> str:
        if not isinstance(text, str):
            return ""
        marker = "Consumer Narrative:"
        idx = text.find(marker)
        if idx >= 0:
            text = text[idx + len(marker) :]
        return " ".join(text.strip().split())

    @staticmethod
    def _ensure_bullets(text: str, max_bullets: int = 3) -> str:
        text = str(text or "").strip()
        if not text:
            return ""

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if any(ln.startswith("-") for ln in lines):
            return "\n".join(lines)

        # Fallback: paragraph -> bullets (best-effort)
        parts = [p.strip() for p in text.replace(";", ".").split(".") if p.strip()]
        parts = parts[:max_bullets]
        return "\n".join(f"- {p}." for p in parts)

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievedChunk]:
        self._load()
        assert self._embedder is not None
        assert self._index is not None
        assert self._chunks_df is not None

        k = self.retrieval_k if k is None else int(k)
        if k <= 0:
            return []

        vec = self._embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self._index.search(vec, k)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx is None or int(idx) < 0:
                continue
            row = self._chunks_df.iloc[int(idx)]
            results.append(
                RetrievedChunk(
                    score=float(score),
                    chunk_id=int(row.get("chunk_id")),
                    complaint_id=str(row.get("complaint_id")),
                    product_category=str(row.get("product_category")),
                    chunk_text=str(row.get("chunk_text")),
                    issue=row.get("issue"),
                    company=row.get("company"),
                    state=row.get("state"),
                    year_month=row.get("year_month"),
                )
            )

        return results

    def _format_context(self, chunks: List[RetrievedChunk]) -> str:
        parts: List[str] = []
        for c in chunks:
            snippet = self._extract_narrative(str(c.chunk_text))
            if not snippet:
                snippet = str(c.chunk_text).strip().replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:320] + "..."
            parts.append(snippet)

        context = "\n".join(parts).strip()
        if len(context) > self.max_context_chars:
            context = context[: self.max_context_chars] + "..."
        return context

    def format_sources_markdown(self, chunks: List[RetrievedChunk], max_sources: int = 5) -> str:
        if not chunks:
            return "No sources retrieved."

        lines: List[str] = []
        for i, c in enumerate(chunks[:max_sources], start=1):
            meta_parts: List[str] = [
                f"complaint_id={c.complaint_id}",
                f"category={c.product_category}",
            ]
            if c.issue:
                meta_parts.append(f"issue={c.issue}")
            if c.state:
                meta_parts.append(f"state={c.state}")

            snippet = self._extract_narrative(str(c.chunk_text))
            if not snippet:
                snippet = str(c.chunk_text).strip().replace("\n", " ")
            if len(snippet) > 260:
                snippet = snippet[:260] + "..."

            lines.append(f"{i}. ({'; '.join(meta_parts)}) {snippet}")

        return "\n".join(lines)

    def generate(self, question: str, context: str) -> str:
        self._load()
        assert self._generator is not None

        prompt = (
            "You are a financial analyst assistant for CrediTrust.\n"
            "Summarize the recurring themes across the complaint excerpts.\n"
            "Use ONLY the excerpts; do not invent facts.\n"
            "Do NOT copy the excerpts verbatim.\n"
            "Write exactly 3 bullet points, each starting with '- '.\n"
            "Do not refer to excerpt numbers or say 'excerpt'.\n"
            "Example answer format:\n"
            "- Payment posting issues (online/phone payments not applied as expected).\n"
            "- Fraud/identity theft concerns and unauthorized accounts/transactions.\n"
            "- Dispute/investigation handling problems and credit reporting inaccuracies.\n"
            "If the excerpts are insufficient, reply exactly: I don't have enough information in the provided complaints.\n\n"
            f"Question: {question}\n"
            f"Excerpts:\n{context}\n"
            "Answer:\n"
        )

        out = self._generator(
            prompt,
            max_new_tokens=140,
            do_sample=False,
            truncation=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.1,
        )
        if not out:
            return ""
        return str(out[0].get("generated_text", "")).strip()

    @staticmethod
    def _fallback_summary(snippets: List[str]) -> str:
        cleaned = [" ".join(str(s).split()) for s in snippets if str(s).strip()]
        if not cleaned:
            return "I don't have enough information in the provided complaints."

        # Lightweight theme extraction from the retrieved snippets.
        try:
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

            extra_stop = {
                "xxxx",
                "xx",
                "xxx",
                "account",
                "accounts",
                "company",
                "consumer",
                "narrative",
                "product",
                "issue",
                "sub",
                "told",
                "called",
                "call",
                "phone",
                "said",
                "time",
            }
            stop = set(ENGLISH_STOP_WORDS).union(extra_stop)

            vectorizer = TfidfVectorizer(stop_words=stop, max_features=60, ngram_range=(1, 2))
            tfidf = vectorizer.fit_transform(cleaned)
            terms = vectorizer.get_feature_names_out().tolist()
            weights = tfidf.sum(axis=0).A1
            ranked = [t for t, _ in sorted(zip(terms, weights), key=lambda x: x[1], reverse=True)]
        except Exception:
            ranked = []

        joined = " ".join(cleaned).lower()
        bullets: List[str] = []
        seen: set[str] = set()

        def add(b: str) -> None:
            if b not in seen:
                bullets.append(b)
                seen.add(b)

        if any(k in joined for k in ["fraud", "unauthorized", "stolen", "identity", "scam", "ssn", "social security", "opened", "in my name"]):
            add("- Fraud/identity-theft concerns (unauthorized accounts/transactions, or activity in someone else's name).")

        if any(k in joined for k in ["payment", "paid", "late", "fee", "interest", "balance"]):
            add("- Payment posting, balances, and fee/interest disputes (payments not reflected, late marks, unexpected charges).")

        if any(k in joined for k in ["dispute", "investigation", "credit report", "credit reporting", "reporting", "late payment", "inaccurate"]):
            add("- Dispute/investigation handling and credit reporting issues (slow, unclear outcomes, or inaccurate reporting).")

        # If we still need bullets, use top TF-IDF terms to form a generic theme.
        if len(bullets) < 3 and ranked:
            top = ", ".join(ranked[:5])
            add(f"- Commonly mentioned topics include: {top}.")

        # Ensure exactly 3 bullets.
        bullets = bullets[:3]
        while len(bullets) < 3:
            add("- Customers report a range of recurring issues; additional details vary by complaint.")
            add("- Many complaints emphasize confusion and frustration during resolution, including unclear communication or follow-up.")

        return "\n".join(bullets)

    def answer(self, question: str, k: Optional[int] = None) -> tuple[str, List[RetrievedChunk]]:
        retrieved = self.retrieve(question, k=k)
        context = self._format_context(retrieved)
        answer = self.generate(question, context)
        answer = self._ensure_bullets(answer)

        # If the model output is clearly low-quality (too short or references excerpts),
        # fall back to a deterministic theme summary.
        lowered = answer.lower().strip()
        bullet_count = sum(1 for ln in answer.splitlines() if ln.strip().startswith("-"))
        if len(lowered) < 30 or "excerpt" in lowered or bullet_count != 3:
            snippets = [self._extract_narrative(str(c.chunk_text)) for c in retrieved]
            answer = self._fallback_summary(snippets)

        return answer, retrieved

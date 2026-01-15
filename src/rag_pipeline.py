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
        for i, c in enumerate(chunks, start=1):
            # Use primarily narrative text for generation. The stored chunk text
            # includes metadata headers (Product/Issue/Company/etc.) that smaller
            # models tend to copy verbatim.
            raw = str(c.chunk_text)
            cleaned_lines: List[str] = []
            for line in raw.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith(
                    (
                        "Product:",
                        "Sub-product:",
                        "Issue:",
                        "Sub-issue:",
                        "Company:",
                        "State:",
                        "Consumer Narrative:",
                    )
                ):
                    continue
                cleaned_lines.append(stripped)

            snippet = " ".join(cleaned_lines).strip()
            if not snippet:
                snippet = raw.strip().replace("\n", " ")
            if len(snippet) > 280:
                snippet = snippet[:280] + "..."

            # Keep generator context as plain text (no metadata), which improves
            # instruction-following for smaller T5 models.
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

            snippet = c.chunk_text.strip().replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:320] + "..."

            lines.append(f"{i}. ({'; '.join(meta_parts)}) {snippet}")

        return "\n".join(lines)

    def generate(self, question: str, context: str) -> str:
        self._load()
        assert self._generator is not None

        prompt = (
            "Answer the question using ONLY the provided context. "
            "If the context is insufficient, reply exactly: I don't have enough information in the provided complaints.\n\n"
            f"question: {question}\n"
            f"context: {context}\n"
        )

        out = self._generator(
            prompt,
            max_new_tokens=140,
            do_sample=False,
            truncation=True,
        )
        if not out:
            return ""
        return str(out[0].get("generated_text", "")).strip()

    def answer(self, question: str, k: Optional[int] = None) -> tuple[str, List[RetrievedChunk]]:
        retrieved = self.retrieve(question, k=k)
        context = self._format_context(retrieved)
        answer = self.generate(question, context)
        return answer, retrieved

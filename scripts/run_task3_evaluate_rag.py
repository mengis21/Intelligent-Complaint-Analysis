import argparse
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src import config
from src.rag_pipeline import RAGPipeline


DEFAULT_QUESTIONS: List[str] = [
    "What are the most common issues people report with credit cards?",
    "What problems do consumers face with savings or checking accounts?",
    "Summarize typical complaints about personal loans.",
    "What kinds of complaints appear around money transfers or virtual currency?",
    "How do consumers describe disputes or unauthorized transactions?",
    "What are common company response problems mentioned in these complaints?",
]


def to_markdown_table(rows: List[Tuple[str, str, str, int, str]]) -> str:
    header = "| Question | Generated Answer | Retrieved Sources | Quality Score (1-5) | Comments |\n|---|---|---|---:|---|"
    lines = [header]
    for q, a, s, score, comment in rows:
        q = q.replace("\n", " ")
        a = a.replace("\n", " ")
        s = s.replace("\n", " ")
        comment = comment.replace("\n", " ")
        lines.append(f"| {q} | {a} | {s} | {score} | {comment} |")
    return "\n".join(lines)


def _auto_score(answer: str) -> tuple[int, str]:
    lowered = answer.strip().lower()
    if not lowered:
        return 1, "Empty answer"
    if "don't have enough information" in lowered or lowered == "i don't know.":
        return 2, "Model could not answer from context"
    if len(answer) < 40:
        return 2, "Very short; may be under-specified"
    if len(answer) > 260:
        return 4, "Detailed and likely synthesized"
    return 3, "Looks reasonable; verify themes match sources"


def run(out_path: Path, k: int) -> None:
    rag = RAGPipeline(retrieval_k=k)

    rows: List[Tuple[str, str, str, int, str]] = []
    for question in DEFAULT_QUESTIONS:
        answer, sources = rag.answer(question, k=k)
        answer = " ".join(str(answer).split())
        score, comment = _auto_score(answer)

        # show 1-2 sources with tiny snippets to make evaluation easier
        top = []
        for c in sources[: min(2, len(sources))]:
            snippet = c.chunk_text.strip().replace("\n", " ")
            if len(snippet) > 140:
                snippet = snippet[:140] + "..."
            top.append(f"{c.complaint_id} ({c.product_category}) — {snippet}")

        if len(answer) > 360:
            answer = answer[:357] + "..."

        rows.append((question, answer, "<br>".join(top), score, comment))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# Task 3: Qualitative RAG Evaluation\n\n"
        "This table is generated automatically. Edit the Quality Score / Comments after review if needed.\n\n"
        + to_markdown_table(rows)
        + "\n"
    )
    out_path.write_text(content)

    print(f"Wrote evaluation report: {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 3: run a small qualitative RAG evaluation")
    parser.add_argument("--out", type=Path, default=config.EVALUATION_REPORT_PATH)
    parser.add_argument("--k", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.out, k=args.k)

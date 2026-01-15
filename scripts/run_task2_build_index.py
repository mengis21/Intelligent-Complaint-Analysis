import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src import chunking, config


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def stratified_sample(
    df: pd.DataFrame,
    label_col: str,
    n_total: int,
    random_state: int = 42,
) -> pd.DataFrame:
    if label_col not in df.columns:
        raise ValueError(f"Missing stratification column: {label_col}")

    counts = df[label_col].value_counts(dropna=False)
    if counts.empty:
        raise ValueError(f"No rows available for stratification by {label_col}")

    fractions = counts / counts.sum()
    raw_alloc = (fractions * n_total).astype(float)
    base_alloc = np.floor(raw_alloc).astype(int)

    base_alloc[base_alloc < 1] = 1

    # Fix rounding to hit n_total
    remainder = n_total - int(base_alloc.sum())
    if remainder != 0:
        order = (raw_alloc - base_alloc).sort_values(ascending=False)
        labels = list(order.index)

        if remainder > 0:
            for i in range(remainder):
                base_alloc[labels[i % len(labels)]] += 1
        else:
            for i in range(abs(remainder)):
                label = labels[i % len(labels)]
                if base_alloc[label] > 1:
                    base_alloc[label] -= 1

    parts: List[pd.DataFrame] = []
    for label, n in base_alloc.items():
        group = df[df[label_col] == label]
        n = min(int(n), len(group))
        parts.append(group.sample(n=n, random_state=random_state))

    sampled = pd.concat(parts, ignore_index=True)

    if len(sampled) > n_total:
        sampled = sampled.sample(n=n_total, random_state=random_state).reset_index(drop=True)

    return sampled.reset_index(drop=True)


def build_chunks(sampled: pd.DataFrame, chunk_size: int, chunk_overlap: int) -> pd.DataFrame:
    required = ["complaint_id", "document_text", "product_category"]
    missing = [c for c in required if c not in sampled.columns]
    if missing:
        raise ValueError(f"Sampled data missing required columns: {missing}")

    records: List[Dict[str, object]] = []
    chunk_id = 0

    for row in sampled.itertuples(index=False):
        text = getattr(row, "document_text")
        for part in chunking.chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            record = {
                "chunk_id": chunk_id,
                "complaint_id": getattr(row, "complaint_id"),
                "product_category": getattr(row, "product_category"),
                "year_month": getattr(row, "year_month", None),
                "date_received": getattr(row, "date_received", None),
                "issue": getattr(row, "issue", None),
                "company": getattr(row, "company", None),
                "state": getattr(row, "state", None),
                "chunk_text": part,
            }
            records.append(record)
            chunk_id += 1

    return pd.DataFrame.from_records(records)


def write_task2_summary(
    sampled: pd.DataFrame,
    chunks: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dist = sampled["product_category"].value_counts().to_dict()
    lines = ["# Task 2 Summary", ""]
    lines.append(f"Sampled complaints: {len(sampled):,}")
    lines.append(f"Generated chunks: {len(chunks):,}")
    if "chunk_text" in chunks.columns and len(chunks):
        mean_len = int(chunks["chunk_text"].str.len().mean())
        lines.append(f"Average chunk length (chars): {mean_len:,}")

    lines.append("")
    lines.append("## Sample Distribution (product_category)")
    for label, count in dist.items():
        lines.append(f"- {label}: {count:,}")

    lines.append("")
    lines.append("## Index")
    lines.append(f"Embedding model: {model_name}")
    lines.append(f"FAISS index path: {config.FAISS_INDEX_PATH}")
    lines.append(f"Chunk metadata path: {config.FAISS_CHUNKS_PATH}")

    output_path.write_text("\n".join(lines))


def run(
    filtered_path: Path,
    sample_out: Path,
    sample_size: int,
    chunk_size: int,
    chunk_overlap: int,
    model_name: str,
    batch_size: int,
) -> None:
    print(f"Loading filtered dataset: {filtered_path}")
    df = pd.read_csv(filtered_path)

    sampled = stratified_sample(df, label_col="product_category", n_total=sample_size, random_state=42)
    sample_out.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(sample_out, index=False)
    print(f"Saved stratified sample: {sample_out} ({len(sampled):,} rows)")

    print("Chunking documents...")
    chunks_df = build_chunks(sampled, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Built {len(chunks_df):,} chunks")

    from sentence_transformers import SentenceTransformer
    import faiss

    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    texts = chunks_df["chunk_text"].astype(str).tolist()
    print("Embedding chunks...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    config.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.FAISS_INDEX_PATH))
    chunks_df.to_csv(config.FAISS_CHUNKS_PATH, index=False, compression="gzip")

    write_task2_summary(sampled, chunks_df, model_name=model_name, output_path=config.TASK2_REPORT_PATH)

    print(f"Saved FAISS index: {config.FAISS_INDEX_PATH}")
    print(f"Saved chunk metadata: {config.FAISS_CHUNKS_PATH}")
    print(f"Task 2 summary written to {config.TASK2_REPORT_PATH}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 2: sample, chunk, embed, and build FAISS index")
    parser.add_argument("--filtered", type=Path, default=config.FILTERED_DATA_PATH)
    parser.add_argument("--sample-out", type=Path, default=config.SAMPLED_DATA_PATH)
    parser.add_argument("--sample-size", type=int, default=12000)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        filtered_path=args.filtered,
        sample_out=args.sample_out,
        sample_size=args.sample_size,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        model_name=args.model,
        batch_size=args.batch_size,
    )

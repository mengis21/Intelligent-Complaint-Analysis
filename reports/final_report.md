# Intelligent Complaint Analysis for Financial Services

## Introduction
CrediTrust Financial receives thousands of customer complaints every month across its core products (Credit Cards, Personal Loans, Savings Accounts, and Money Transfers). Manually reading narratives to identify emerging trends is slow and inconsistent.

This project delivers a Retrieval-Augmented Generation (RAG) assistant that:
- Retrieves the most relevant complaint excerpts using semantic search (FAISS + sentence-transformers embeddings)
- Generates a concise, evidence-backed answer grounded in the retrieved excerpts
- Displays sources so product/support/compliance teams can verify claims

## Data
We use CFPB complaint data. The core text signal is the **Consumer complaint narrative**.

### Task 1 — EDA & Preprocessing
Pipeline: `scripts/run_task1_preprocessing.py`

What we did:
- Loaded the full CFPB dataset
- Filtered to in-scope product categories (mapped to 4 canonical categories)
- Removed complaints without narratives and applied light cleaning (lowercasing, whitespace normalization, basic boilerplate removal)

Outputs:
- `data/filtered_complaints.csv`
- EDA summary: `reports/task1_summary.md`
- Plots: `reports/images/product_distribution.png`, `reports/images/narrative_word_count.png`, `reports/images/monthly_trend.png`

## Building the Vector Index (Task 2)
Pipeline: `scripts/run_task2_build_index.py`

Key choices:
- **Sampling strategy:** stratified sampling over `product_category` to keep proportional representation (10k–15k target)
- **Chunking:** fixed-size character chunks with overlap (default 500 chars, overlap 50) to balance context and retrieval granularity
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (fast, strong baseline, 384-dim)
- **Vector store:** FAISS `IndexFlatIP` with normalized embeddings (cosine similarity)

Outputs:
- `vector_store/index.faiss`
- `vector_store/chunks.csv.gz`
- Summary: `reports/task2_summary.md`

## RAG Pipeline (Task 3)
Implementation: `src/rag_pipeline.py`

Flow:
1. Embed the user’s question using the same embedding model
2. Retrieve top-$k$ chunks from FAISS
3. Format a compact context window
4. Generate a grounded answer with a constrained prompt

Evaluation:
- Script: `scripts/run_task3_evaluate_rag.py`
- Output: `reports/evaluation.md`

## UI (Task 4)
App: `app.py` (Gradio)

Requirements met:
- Text input box
- Ask button
- Answer display
- Sources display under the answer
- Clear button

### Screenshot(s)
Run the app and save screenshots to `reports/images/`:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Then capture and save:
- `reports/images/gradio_app_home.png` (empty state)
- `reports/images/gradio_app_answer.png` (after asking a question)

## Conclusion
This RAG assistant turns unstructured complaint narratives into fast, evidence-backed insights. It reduces time-to-trend discovery and enables non-technical stakeholders to explore customer pain points with transparent sources.

Next improvements:
- Add product filters in the UI (e.g., compare Credit Cards vs Money Transfers)
- Stronger generator model (or an internal hosted LLM)
- More rigorous evaluation (human scoring + retrieval metrics)

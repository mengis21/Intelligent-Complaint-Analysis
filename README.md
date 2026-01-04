# Intelligent Complaint Analysis

Internal RAG assistant that helps CrediTrust Financial teams surface actionable insights from customer complaints across credit cards, personal loans, savings accounts, and money transfers.

## Repository Layout

```
.
├── data/               # Raw files (ignored) and processed artefacts
├── vector_store/       # Persisted FAISS/Chroma indices
├── notebooks/          # Exploratory notebooks
├── src/                # Reusable modules
├── tests/              # Unit tests
├── reports/            # Generated figures, tables, and write-ups
├── scripts/            # Reproducible pipelines
├── app.py              # Chat interface (Task 4)
├── requirements.txt    # Python dependencies
├── README.md           # Project overview
└── .gitignore
```

## Getting Started

1. Create and activate a virtual environment.
2. Install dependencies from `requirements.txt`.
3. Place CFPB raw data into `data/raw/`.
4. Run the Task 1 and Task 2 pipelines (to be added) from the `scripts/` directory.

## Roadmap

- **Task 1:** EDA and preprocessing (interim)
- **Task 2:** Chunking, embeddings, vector store (interim)
- **Task 3:** RAG pipeline and evaluation
- **Task 4:** Interactive UI with source citations

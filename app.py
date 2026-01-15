from __future__ import annotations

import gradio as gr

from src.rag_pipeline import RAGPipeline


def build_app() -> gr.Blocks:
    rag = RAGPipeline()

    def ask(question: str) -> tuple[str, str]:
        question = (question or "").strip()
        if not question:
            return "Please enter a question.", ""

        try:
            answer, sources = rag.answer(question)
            sources_md = rag.format_sources_markdown(sources)

            answer_md = str(answer or "").strip()
            if not answer_md:
                answer_md = "I don't have enough information in the provided complaints."

            return answer_md, sources_md
        except FileNotFoundError as e:
            return (
                "Index not found. Build it first by running: `python scripts/run_task2_build_index.py`",
                f"Error: {e}",
            )
        except Exception as e:
            return (
                "An error occurred while generating the answer. Check the terminal logs for details.",
                f"Error: {type(e).__name__}: {e}",
            )

    with gr.Blocks(title="CrediTrust Complaint Assistant") as demo:
        gr.Markdown(
            "# Intelligent Complaint Analysis\n"
            "Ask a question about customer complaints and get an evidence-backed answer.\n\n"
            "**Tip:** The first question can take a minute (models may load/download)."
        )

        with gr.Row():
            question = gr.Textbox(
                label="Your question",
                placeholder="e.g., Why are people unhappy with Credit Cards?",
                lines=2,
            )

        with gr.Row():
            ask_btn = gr.Button("Ask")
            clear_btn = gr.Button("Clear")

        answer = gr.Markdown(label="Answer")
        sources = gr.Markdown(label="Sources")

        ask_btn.click(fn=ask, inputs=[question], outputs=[answer, sources])
        question.submit(fn=ask, inputs=[question], outputs=[answer, sources])

        clear_btn.click(fn=lambda: ("", "", ""), inputs=[], outputs=[question, answer, sources])

        gr.Markdown(
            "**Note:** This demo uses a local RAG pipeline. Build the index first with `python scripts/run_task2_build_index.py`."
        )

    return demo.queue()


if __name__ == "__main__":
    build_app().launch(show_error=True)

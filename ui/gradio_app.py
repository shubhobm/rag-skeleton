import time

import gradio as gr

from backend import generate, ingest, vectorstore
from backend.chunking import split_text
from backend.config import (
    ANSWER_MODELS,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_MODELS,
)

MODEL_CHOICES = list(EMBEDDING_MODELS.keys())
ANSWER_MODEL_CHOICES = ["None (retrieval only)"] + list(ANSWER_MODELS.keys())


def do_ingest(file, embedding_model, chunk_size, chunk_overlap):
    if file is None:
        return "Upload a file first.", refresh_documents(embedding_model)

    with open(file.name, "rb") as f:
        raw = f.read()
    filename = file.name.split("/")[-1]

    text = ingest.extract_text(filename, raw)
    if not text.strip():
        return f"No extractable text in {filename}.", refresh_documents(embedding_model)

    chunks = split_text(text, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
    if not chunks:
        return "Chunking produced 0 chunks — increase chunk size.", refresh_documents(embedding_model)

    document_id = vectorstore.new_document_id()
    vectorstore.add_chunks(embedding_model, document_id, filename, chunks)

    status = f"Ingested '{filename}' into {len(chunks)} chunks (model: {embedding_model})."
    return status, refresh_documents(embedding_model)


def refresh_documents(embedding_model):
    docs = vectorstore.list_documents(embedding_model)
    rows = [[d["filename"], d["document_id"], d["num_chunks"]] for d in docs]
    return rows


def do_reset(embedding_model):
    vectorstore.reset_collection(embedding_model)
    return f"Cleared all documents for '{embedding_model}'.", refresh_documents(embedding_model)


def do_query(question, embedding_model, top_k, hybrid_weight, answer_model):
    if not question.strip():
        return "Enter a question.", "", ""

    t0 = time.perf_counter()
    chunks = vectorstore.query(embedding_model, question, int(top_k), hybrid_weight)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not chunks:
        return "No documents ingested yet.", "", f"retrieval: {retrieval_ms:.0f} ms"

    chunk_md = "\n\n".join(
        f"**[{i + 1}] {c['filename']} (chunk {c['chunk_index']}, score={c['score']:.3f})**\n\n{c['text']}"
        for i, c in enumerate(chunks)
    )

    answer = ""
    timing = f"retrieval: {retrieval_ms:.0f} ms"
    if answer_model != "None (retrieval only)":
        if not generate.is_configured(answer_model):
            answer = f"_No API key configured for {answer_model} — retrieval-only mode._"
        else:
            t1 = time.perf_counter()
            answer = generate.generate_answer(question, [c["text"] for c in chunks], answer_model)
            gen_ms = (time.perf_counter() - t1) * 1000
            timing += f" | generation: {gen_ms:.0f} ms"

    return chunk_md, answer, timing


def build_ui(app):
    with gr.Blocks(title="RAG Skeleton") as demo:
        gr.Markdown(
            "# RAG Parameter Lab\n"
            "Upload documents, then tune chunking and retrieval parameters "
            "and observe how they change what gets retrieved (and, optionally, the generated answer)."
        )

        with gr.Tab("1. Ingest"):
            with gr.Row():
                with gr.Column():
                    file_in = gr.File(label="Document (.pdf, .docx, .txt, .md)")
                    embedding_model_in = gr.Dropdown(
                        MODEL_CHOICES, value=DEFAULT_EMBEDDING_MODEL, label="Embedding model"
                    )
                    chunk_size_in = gr.Slider(100, 3000, value=800, step=50, label="Chunk size (chars)")
                    chunk_overlap_in = gr.Slider(0, 500, value=100, step=10, label="Chunk overlap (chars)")
                    ingest_btn = gr.Button("Ingest", variant="primary")
                    reset_btn = gr.Button("Clear all documents for this model")
                with gr.Column():
                    ingest_status = gr.Markdown()
                    docs_table = gr.Dataframe(
                        headers=["filename", "document_id", "num_chunks"],
                        label="Ingested documents (per embedding model)",
                    )

            ingest_btn.click(
                do_ingest,
                inputs=[file_in, embedding_model_in, chunk_size_in, chunk_overlap_in],
                outputs=[ingest_status, docs_table],
            )
            reset_btn.click(do_reset, inputs=[embedding_model_in], outputs=[ingest_status, docs_table])
            embedding_model_in.change(refresh_documents, inputs=[embedding_model_in], outputs=[docs_table])
            demo.load(refresh_documents, inputs=[embedding_model_in], outputs=[docs_table])

        with gr.Tab("2. Query"):
            with gr.Row():
                with gr.Column():
                    question_in = gr.Textbox(label="Question", lines=2)
                    embedding_model_q = gr.Dropdown(
                        MODEL_CHOICES, value=DEFAULT_EMBEDDING_MODEL, label="Embedding model"
                    )
                    top_k_in = gr.Slider(1, 20, value=4, step=1, label="top_k")
                    hybrid_weight_in = gr.Slider(
                        0.0, 1.0, value=0.5, step=0.05,
                        label="Hybrid weight (1 = pure embedding, 0 = pure keyword/BM25)",
                    )
                    answer_model_in = gr.Dropdown(
                        ANSWER_MODEL_CHOICES,
                        value="None (retrieval only)",
                        label="Generate answer with",
                    )
                    query_btn = gr.Button("Search", variant="primary")
                with gr.Column():
                    timing_out = gr.Markdown()
                    answer_out = gr.Markdown(label="Generated answer")
                    chunks_out = gr.Markdown(label="Retrieved chunks")

            query_btn.click(
                do_query,
                inputs=[
                    question_in,
                    embedding_model_q,
                    top_k_in,
                    hybrid_weight_in,
                    answer_model_in,
                ],
                outputs=[chunks_out, answer_out, timing_out],
            )

    return gr.mount_gradio_app(app, demo, path="/")

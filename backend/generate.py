import os

from openai import OpenAI

from backend.config import ANSWER_MODELS

_clients: dict[str, OpenAI] = {}


def is_configured(answer_model_label: str) -> bool:
    spec = ANSWER_MODELS.get(answer_model_label)
    return bool(spec and os.environ.get(spec["api_key_env"]))


def _get_client(answer_model_label: str) -> OpenAI:
    if answer_model_label not in _clients:
        spec = ANSWER_MODELS[answer_model_label]
        api_key = os.environ[spec["api_key_env"]]
        _clients[answer_model_label] = OpenAI(api_key=api_key, base_url=spec["base_url"])
    return _clients[answer_model_label]


def generate_raw(prompt: str, answer_model_label: str) -> str:
    """Send a prompt straight to the model, with no RAG context wrapping."""
    spec = ANSWER_MODELS[answer_model_label]
    response = _get_client(answer_model_label).chat.completions.create(
        model=spec["model"],
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def generate_answer(question: str, chunks: list[str], answer_model_label: str) -> str:
    """Synthesize an answer from retrieved chunks. This is the step
    students optimize retrieval parameters *for* — better chunks in,
    better grounded answer out."""
    spec = ANSWER_MODELS[answer_model_label]
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(chunks))
    prompt = (
        "Answer the question using only the context below. If the context "
        "doesn't contain the answer, say so explicitly. Cite sources inline "
        "like [1], [2].\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    response = _get_client(answer_model_label).chat.completions.create(
        model=spec["model"],
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content

"""Ask questions about the PCA chapter using version B chunks and Ollama."""

from dataclasses import dataclass

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from chunk_search import (
    CHAPTER_PATH,
    HEADINGS,
    MODEL_LIMIT,
    MODEL_NAME,
    chunk_text,
    load_lines,
    rank_chunks,
    split_sections,
)

OLLAMA_MODEL = "llama3.2"
OLLAMA_OPTIONS = {
    "num_ctx": 8192,  # tokens the model can hold at once
    "temperature": 0,  # repeatable answers, so test runs can be compared
}
TOP_K = 4
SOURCE_PREVIEW = 90  # characters of each source to print; raise it to check citations

SYSTEM_PROMPT = (
    "Answer the question using only the provided sources. "
    "Cite the sources you use inline with their bracketed numbers, e.g. [1], [2]. "
    'If the answer is not in the sources, say "I don\'t know".'
)

TEST_QUESTIONS = [
    "how well does PCA catch fraudulent card payments?",
    "how do I decide how many components to keep?",
    "is it safe to share customer data after transforming it with PCA?",
    "how do I bake bread?",
    "what is a transformer in deep learning?",
]


@dataclass
class Index:
    """Everything needed to search the chapter."""

    model: SentenceTransformer
    chunks: list[str]
    embeddings: np.ndarray


def build_chunks_b(model: SentenceTransformer) -> list[str]:
    lines = load_lines(CHAPTER_PATH)
    sections = split_sections(lines)
    missing = HEADINGS - {heading for heading, _ in sections}
    assert not missing, f"Headings not found: {missing}"

    chunks = [
        f"{heading}: {chunk}"
        for heading, body in sections
        for chunk in chunk_text(body, model.tokenizer)
    ]
    longest = max(len(model.tokenizer(chunk)["input_ids"]) for chunk in chunks)
    assert longest <= MODEL_LIMIT, f"Longest chunk has {longest} tokens"
    return chunks


def load_index() -> Index:
    """Load the embedding model and embed the chapter. Call this once."""
    model = SentenceTransformer(MODEL_NAME)
    chunks = build_chunks_b(model)
    embeddings = model.encode(chunks, normalize_embeddings=True)
    return Index(model, chunks, embeddings)


def retrieve(question: str, index: Index, k: int = TOP_K) -> list[str]:
    order = rank_chunks(question, index.model, index.embeddings)
    return [index.chunks[i] for i in order[:k]]


def build_prompt(question: str, sources: list[str]) -> str:
    numbered = "\n\n".join(
        f"[{i}] {source}" for i, source in enumerate(sources, start=1)
    )
    return f"Sources:\n\n{numbered}\n\nQuestion: {question}"


def ask(question: str, index: Index) -> tuple[ollama.ChatResponse, list[str]]:
    sources = retrieve(question, index)
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, sources)},
        ],
        options=OLLAMA_OPTIONS,
    )
    return response, sources


def print_result(question: str, response: ollama.ChatResponse, sources: list[str]) -> None:
    print(f"\n{'=' * 80}\nQ: {question}\n")
    print(response.message.content)
    print("\nSources:")
    for i, source in enumerate(sources, start=1):
        print(f"  [{i}] {source[:SOURCE_PREVIEW]}...")
    print(
        f"\ndone_reason={response.done_reason}, "
        f"prompt_tokens={response.prompt_eval_count}, "
        f"output_tokens={response.eval_count}"
    )


def main() -> None:
    index = load_index()
    for question in TEST_QUESTIONS:
        response, sources = ask(question, index)
        print_result(question, response, sources)


if __name__ == "__main__":
    main()

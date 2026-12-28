"""Compare two ways of chunking a book chapter for semantic search."""

import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHAPTER_PATH = Path("06-principal-component-analysis.txt")
CHUNK_SIZE = 200
OVERLAP = 50
MODEL_LIMIT = 256  # tokens the model reads; anything after is silently dropped

HEADINGS = {
    "Understanding Principal Component Analysis",
    "Filtering Noise",
    "Anonymizing Data",
    "Visualizing High-Dimensional Data",
    "Anomaly Detection",
    "Using PCA to Detect Credit Card Fraud",
    "Using PCA to Predict Bearing Failure",
    "Multivariate Anomaly Detection",
    "Summary",
}

# (question, phrase from the book that a correct chunk must contain)
TESTS = [
    ("how well does PCA catch fraudulent card payments?", "50% of the fraudulent"),
    ("is it safe to share customer data after transforming it with PCA?", "no risk of divulging"),
    ("how do I clean up a grainy picture?", "approach to using PCA for noise reduction"),
    ("how do I decide how many components to keep?", "scree plot, which charts"),
    ("is there a better option than PCA for plotting data in 2D?", "stochastic neighbor embedding"),
    ("how many days ahead can you tell that a machine will break?", "three days before"),
]


def is_page_furniture(line: str) -> bool:
    """True for page headers, footers and lines holding only a page number."""
    return bool(
        re.match(r"\s*\d+\s*\|\s*Chapter \d+", line)  # 126   |   Chapter 6: ...
        or re.search(r"\|\s*\d+\s*$", line)  # Filtering Noise   |   133
        or re.fullmatch(r"\s*\d+\s*", line)  # 125
    )


def load_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").replace("\f", "")
    lines = text.splitlines()[1:]  # line 1 is a label added to the file, not book text
    return [line for line in lines if not is_page_furniture(line)]


def join_lines(lines: list[str]) -> str:
    """Rejoin words split across lines, then collapse all whitespace."""
    text = re.sub(r"\u2010\s*\n\s*", "", "\n".join(lines))
    return re.sub(r"\s+", " ", text).strip()


def split_sections(lines: list[str]) -> list[tuple[str, str]]:
    """Return (heading, text) pairs, cutting wherever a line is a known heading."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in lines:
        if line.rstrip() in HEADINGS:
            sections.append((line.rstrip(), []))
        else:
            sections[-1][1].append(line)
    return [(heading, join_lines(body)) for heading, body in sections]


def chunk_text(text: str, tokenizer, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    # Each offset is the (start, end) character position of one token in `text`
    offsets = tokenizer(
        text, return_offsets_mapping=True, add_special_tokens=False, verbose=False
    )["offset_mapping"]

    chunks = []
    for start in range(0, len(offsets), size - overlap):
        window = offsets[start : start + size]
        chunks.append(text[window[0][0] : window[-1][1]])
        if start + size >= len(offsets):  # this chunk reached the end
            break
    return chunks


def rank_chunks(query: str, model: SentenceTransformer, embeddings: np.ndarray) -> np.ndarray:
    """Return chunk indexes, best match first."""
    query_vec = model.encode(query, normalize_embeddings=True)
    return np.argsort(-(embeddings @ query_vec), kind="stable")


def evaluate(label: str, chunks: list[str], model: SentenceTransformer) -> None:
    # A phrase that no chunk contains is a broken test, not a search failure
    for _, phrase in TESTS:
        assert any(phrase in chunk for chunk in chunks), f"Not in any chunk: {phrase!r}"

    # Default special tokens included, because they count towards the limit too
    longest = max(len(model.tokenizer(chunk)["input_ids"]) for chunk in chunks)
    assert longest <= MODEL_LIMIT, f"Longest chunk has {longest} tokens"

    embeddings = model.encode(chunks, normalize_embeddings=True)
    print(f"\n=== {label}: {len(chunks)} chunks, longest {longest} tokens ===")

    positions = []
    for query, phrase in TESTS:
        order = rank_chunks(query, model, embeddings)
        position = next(p for p, i in enumerate(order, start=1) if phrase in chunks[i])
        positions.append(position)
        print(f"  #{position:<3} {query}")
        print(f"       top chunk: {chunks[order[0]][:90]}...")

    first = sum(p == 1 for p in positions)
    top3 = sum(p <= 3 for p in positions)
    print(f"  First: {first}/{len(TESTS)} | Top-3: {top3}/{len(TESTS)}")


def main():
    model = SentenceTransformer(MODEL_NAME)
    lines = load_lines(CHAPTER_PATH)

    chunks_a = chunk_text(join_lines(lines), model.tokenizer)

    sections = split_sections(lines)
    missing = HEADINGS - {heading for heading, _ in sections}
    assert not missing, f"Headings not found: {missing}"
    chunks_b = [
        f"{heading}: {chunk}"
        for heading, body in sections
        for chunk in chunk_text(body, model.tokenizer)
    ]

    evaluate("A: whole chapter", chunks_a, model)
    evaluate("B: by section, with heading", chunks_b, model)


if __name__ == "__main__":
    main()

from collections.abc import Callable

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60


def load_data(path: str = "glossary.json") -> pd.DataFrame:
    df = pd.read_json(path)
    df["text"] = df["term"] + ": " + df["meaning"]
    return df


def semantic_scores(
    query: str,
    model: SentenceTransformer,
    embeddings: np.ndarray,
) -> np.ndarray:
    # Normalised vectors -> dot product equals cosine similarity
    query_vec = model.encode(query, normalize_embeddings=True)
    return embeddings @ query_vec


def tfidf_scores(
    query: str,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
) -> np.ndarray:
    # TfidfVectorizer outputs L2-normalised rows by default
    query_vec = vectorizer.transform([query])
    return (tfidf_matrix @ query_vec.T).toarray().ravel()


def score_and_rank(
    query: str,
    terms: list[str],
    score_fn: Callable[[str], np.ndarray],
) -> tuple[dict[str, int], float]:
    """Score all entries for a query and return ({term: position}, top_score), with 1 as best."""
    scores = score_fn(query)
    order = np.argsort(-scores, kind="stable")
    ranks = {terms[idx]: rank for rank, idx in enumerate(order, start=1)}
    return ranks, float(scores[order[0]])


def rrf_scores(
    sem_ranks: dict[str, int],
    tfidf_ranks: dict[str, int],
    terms: list[str],
    rrf_k: int = RRF_K,
) -> dict[str, float]:
    """Fuse full 1-based rank maps with Reciprocal Rank Fusion."""
    return {
        term: 1.0 / (rrf_k + sem_ranks[term]) + 1.0 / (rrf_k + tfidf_ranks[term])
        for term in terms
    }


def semantic_search(
    query: str,
    model: SentenceTransformer,
    embeddings: np.ndarray,
    terms: list[str],
    k: int = 3,
) -> list[tuple[str, float]]:
    scores = semantic_scores(query, model, embeddings)
    top_idx = np.argsort(-scores, kind="stable")[:k]
    return [(terms[i], float(scores[i])) for i in top_idx]


def tfidf_search(
    query: str,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    terms: list[str],
    k: int = 3,
) -> list[tuple[str, float]]:
    scores = tfidf_scores(query, vectorizer, tfidf_matrix)
    top_idx = np.argsort(-scores, kind="stable")[:k]
    return [(terms[i], float(scores[i])) for i in top_idx]


def hybrid_search(
    query: str,
    model: SentenceTransformer,
    embeddings: np.ndarray,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    terms: list[str],
    k: int = 3,
    rrf_k: int = RRF_K,
) -> list[tuple[str, float]]:
    sem_ranks, _ = score_and_rank(
        query, terms, lambda q: semantic_scores(q, model, embeddings)
    )
    kw_ranks, _ = score_and_rank(
        query, terms, lambda q: tfidf_scores(q, vectorizer, tfidf_matrix)
    )
    fused = rrf_scores(sem_ranks, kw_ranks, terms, rrf_k=rrf_k)
    ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return ranked[:k]


def evaluate_set(
    label: str,
    tests: list[tuple[str, str]],
    model: SentenceTransformer,
    embeddings: np.ndarray,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    terms: list[str],
    rrf_k: int = RRF_K,
) -> tuple[dict[str, int], dict[str, int], list[float]]:
    term_set = set(terms)
    first_hits = {"semantic": 0, "tfidf": 0, "hybrid": 0}
    top3_hits = {"semantic": 0, "tfidf": 0, "hybrid": 0}
    sem_top1_scores: list[float] = []

    print(f"=== {label} ({len(tests)} questions) ===")
    for query, expected in tests:
        assert expected in term_set, f"Expected term not in glossary: {expected!r}"

        sem_ranks, top_sem_score = score_and_rank(
            query, terms, lambda q: semantic_scores(q, model, embeddings)
        )
        kw_ranks, _ = score_and_rank(
            query, terms, lambda q: tfidf_scores(q, vectorizer, tfidf_matrix)
        )
        fused = rrf_scores(sem_ranks, kw_ranks, terms, rrf_k=rrf_k)
        hyb_order = sorted(fused, key=lambda term: fused[term], reverse=True)
        hyb_ranks = {term: rank for rank, term in enumerate(hyb_order, start=1)}

        s_pos = sem_ranks[expected]
        t_pos = kw_ranks[expected]
        h_pos = hyb_ranks[expected]

        for name, pos in (("semantic", s_pos), ("tfidf", t_pos), ("hybrid", h_pos)):
            if pos == 1:
                first_hits[name] += 1
            if pos <= 3:
                top3_hits[name] += 1

        sem_top1_scores.append(top_sem_score)

        print(f"\nQuery:    {query}")
        print(f"Expected: {expected}")
        print(f"  Positions -> Semantic: #{s_pos} | TF-IDF: #{t_pos} | Hybrid: #{h_pos}")

    n = len(tests)
    print(f"\n--- {label} Summary ---")
    print(
        f"  Semantic -> First: {first_hits['semantic']}/{n} | Top-3: {top3_hits['semantic']}/{n}"
    )
    print(
        f"  TF-IDF   -> First: {first_hits['tfidf']}/{n} | Top-3: {top3_hits['tfidf']}/{n}"
    )
    print(
        f"  Hybrid   -> First: {first_hits['hybrid']}/{n} | Top-3: {top3_hits['hybrid']}/{n}\n"
    )

    return first_hits, top3_hits, sem_top1_scores


def main():
    df = load_data()
    texts = df["text"].tolist()
    terms = df["term"].tolist()
    assert len(terms) == len(set(terms)), "Duplicate terms found in glossary!"

    # 1. Embed glossary once with SentenceTransformers
    print(f"Loading {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(texts, normalize_embeddings=True)
    print(f"Embeddings shape: {embeddings.shape} (expected: ({len(df)}, 384))")
    assert embeddings.shape == (len(df), 384), "Unexpected embedding shape!"

    # 2. Fit TF-IDF on the same texts
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}\n")

    # 3. Original 8 questions (already inspected — sanity check only)
    original_tests = [
        ("model memorised the answers instead of learning", "Overfitting"),
        ("accidentally letting future answers sneak into the learning phase", "Data leakage"),
        ("putting wildly different input ranges onto the same playing field", "Feature scaling"),
        ("when the alarm goes off, how often is there an actual fire", "Precision"),
        ("what fraction of all real emergencies did the detector catch", "Recall"),
        ("guessing outcomes far beyond anything seen during practice", "Extrapolation"),
        ("live inputs look nothing like historical ones so performance collapses", "Domain shift"),
        ("splitting a category column into separate binary yes-or-no flags", "One-hot encoding"),
    ]

    # 4. 8 new holdout questions (written before running anything)
    holdout_tests = [
        ("how do I save a trained model to disk so I don't have to retrain it later?", "Serialization (pickle, joblib)"),
        ("how many clusters should I pick if adding more barely shrinks the spread?", "Inertia / elbow method"),
        ("why is 99% right still misleading when almost every example belongs to one group?", "Accuracy"),
        ("how do I bundle scaling with my model so validation folds aren't touched during fitting?", "Pipeline"),
        ("how do I reject bad API inputs automatically, like a negative distance?", "Pydantic"),
        ("how do I run my trained model from another language without needing Python?", "ONNX"),
        ("how do I tell if my server has actually finished loading the model instead of just starting up?", "Liveness / readiness check"),
        ("why can deleting little everyday words like 'not' hurt sentiment scores?", "Stop words"),
    ]

    orig_first, orig_top3, orig_top_scores = evaluate_set(
        "FIRST 8 QUESTIONS (SEEN SET)",
        original_tests,
        model,
        embeddings,
        vectorizer,
        tfidf_matrix,
        terms,
    )

    hyb_first_ok = orig_first["hybrid"] == 5
    hyb_top3_ok = orig_top3["hybrid"] == 6
    print(
        f"RRF sanity check (first 8): first={orig_first['hybrid']}/8 (expected 5), "
        f"top-3={orig_top3['hybrid']}/8 (expected 6) -> "
        f"{'PASS' if hyb_first_ok and hyb_top3_ok else 'MISMATCH (check tie ordering)'}\n"
    )

    _, _, holdout_top_scores = evaluate_set(
        "NEW 8 QUESTIONS (UNSEEN HOLDOUT)",
        holdout_tests,
        model,
        embeddings,
        vectorizer,
        tfidf_matrix,
        terms,
    )

    # 5. Out-of-domain queries & semantic cutoff check
    out_of_domain_queries = [
        "how do I bake bread?",
        "what is the capital city of Japan?",
        "best way to fix a leaking kitchen tap",
        "who won the football match last night?",
    ]

    out_domain_top_scores = []
    print("=== OUT-OF-DOMAIN QUERIES (Semantic Top-1) ===")
    for query in out_of_domain_queries:
        top_term, top_score = semantic_search(query, model, embeddings, terms, k=1)[0]
        out_domain_top_scores.append(top_score)
        print(f"  {query:<42} -> {top_term} ({top_score:.3f})")

    max_out = max(out_domain_top_scores)
    print("\n=== CUTOFF ANALYSIS (Semantic Top-1 Scores) ===")
    print(f"First 8 range:       {min(orig_top_scores):.3f} to {max(orig_top_scores):.3f}")
    print(f"Holdout 8 range:     {min(holdout_top_scores):.3f} to {max(holdout_top_scores):.3f}")
    print(f"Out-of-domain range: {min(out_domain_top_scores):.3f} to {max_out:.3f}")
    min_all_in = min(orig_top_scores + holdout_top_scores)
    if min_all_in > max_out:
        print(f"Clean separation! Suggested cutoff (midpoint): {(min_all_in + max_out) / 2:.3f}")
    else:
        print(
            f"Overlap detected (min_in={min_all_in:.3f} <= max_out={max_out:.3f}). "
            f"Try a cutoff around {max_out + 0.02:.3f}."
        )


if __name__ == "__main__":
    main()

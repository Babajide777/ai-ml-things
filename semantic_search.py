import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_data():
    df = pd.read_json("glossary.json")
    df["text"] = df["term"] + " " + df["meaning"]
    return df


def semantic_search(
    query: str,
    model: SentenceTransformer,
    embeddings: np.ndarray,
    terms: list[str],
    k: int = 3,
) -> list[tuple[str, float]]:
    # Normalised vectors -> dot product equals cosine similarity
    query_vec = model.encode(query, normalize_embeddings=True)
    scores = embeddings @ query_vec
    top_idx = np.argsort(scores)[::-1][:k]
    return [(terms[i], float(scores[i])) for i in top_idx]


def tfidf_search(
    query: str,
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    terms: list[str],
    k: int = 3,
) -> list[tuple[str, float]]:
    # TfidfVectorizer outputs L2-normalised rows by default
    query_vec = vectorizer.transform([query])
    scores = (tfidf_matrix @ query_vec.T).toarray().ravel()
    top_idx = np.argsort(scores)[::-1][:k]
    return [(terms[i], float(scores[i])) for i in top_idx]


def main():
    df = load_data()
    texts = df["text"].tolist()
    terms = df["term"].tolist()

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(texts, normalize_embeddings=True)
    assert embeddings.shape == (len(df), 384), "Unexpected embedding shape!"
    
    
    # 2. Fit TF-IDF on the same texts
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}\n")

    # 3. 8 paraphrased questions avoiding the glossary's own wording
    in_domain_tests = [
        ("model memorised the answers instead of learning", "Overfitting"),
        ("accidentally letting future answers sneak into the learning phase", "Data leakage"),
        ("putting wildly different input ranges onto the same playing field", "Feature scaling"),
        ("when the alarm goes off, how often is there an actual fire", "Precision"),
        ("what fraction of all real emergencies did the detector catch", "Recall"),
        ("guessing outcomes far beyond anything seen during practice", "Extrapolation"),
        ("live inputs look nothing like historical ones so performance collapses", "Domain shift"),
        ("splitting a category column into separate binary yes-or-no flags", "One-hot encoding"),
    ]

    sem_hits = 0
    tfidf_hits = 0
    in_domain_top_scores = []

    print("=== IN-DOMAIN EVALUATION (Top-3) ===")
    for query, expected in in_domain_tests:
        sem_results = semantic_search(query, model, embeddings, terms, k=3)
        print(f"Semantic results: {sem_results}")
        tfidf_results = tfidf_search(query, vectorizer, tfidf_matrix, terms, k=3)
        print(f"TF-IDF results: {tfidf_results}")

        sem_terms = [t for t, _ in sem_results]
        tfidf_terms = [t for t, _ in tfidf_results]

        sem_ok = expected in sem_terms
        tfidf_ok = expected in tfidf_terms
        sem_hits += int(sem_ok)
        tfidf_hits += int(tfidf_ok)
        in_domain_top_scores.append(sem_results[0][1])

        print(f"\nQuery:    {query}")
        print(f"Expected: {expected}")
        print(f"  Semantic [{'HIT' if sem_ok else 'MISS'}]: "
              + ", ".join(f"{t} ({s:.3f})" for t, s in sem_results))
        print(f"  TF-IDF   [{'HIT' if tfidf_ok else 'MISS'}]: "
              + ", ".join(f"{t} ({s:.3f})" for t, s in tfidf_results))

    print("\n=== SUMMARY ===")
    print(f"Semantic Top-3 accuracy: {sem_hits}/{len(in_domain_tests)}")
    print(f"TF-IDF   Top-3 accuracy: {tfidf_hits}/{len(in_domain_tests)}")

    # 4. 4 out-of-domain questions the glossary cannot answer
    out_of_domain_queries = [
        "how do I bake bread?",
        "what is the capital city of Japan?",
        "best way to fix a leaking kitchen tap",
        "who won the football match last night?",
    ]

    out_domain_top_scores = []
    print("\n=== OUT-OF-DOMAIN QUERIES (Semantic Top-1) ===")
    for query in out_of_domain_queries:
        top_term, top_score = semantic_search(query, model, embeddings, terms, k=1)[0]
        out_domain_top_scores.append(top_score)
        print(f"  {query:<42} -> {top_term} ({top_score:.3f})")

    # 5. Compare score distributions and suggest a cutoff
    min_in = min(in_domain_top_scores)
    max_in = max(in_domain_top_scores)
    min_out = min(out_domain_top_scores)
    max_out = max(out_domain_top_scores)
    suggested_cutoff = (min_in + max_out) / 2

    print("\n=== CUTOFF ANALYSIS (Semantic Top-1 Scores) ===")
    print(f"In-domain range:     {min_in:.3f} to {max_in:.3f}")
    print(f"Out-of-domain range: {min_out:.3f} to {max_out:.3f}")
    if min_in > max_out:
        print(f"Clean separation! Suggested cutoff (midpoint): {suggested_cutoff:.3f}")
    else:
        print(f"Overlap detected (min_in={min_in:.3f} <= max_out={max_out:.3f}). "
              f"Try a cutoff around {max_out + 0.02:.3f} to reject out-of-domain queries.")

if __name__ == "__main__":
    main()
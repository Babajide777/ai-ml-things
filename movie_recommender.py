import json

import kagglehub
from kagglehub import KaggleDatasetAdapter

DATASET = "tmdb/tmdb-movie-metadata"
file_path = "tmdb_5000_movies.csv"
file_path_credits = "tmdb_5000_credits.csv"
EXPECTED_ROWS = 4803
JSON_COLUMNS = ("genres", "keywords", "cast", "crew")
TOP_BILLED_CAST = 5


def load_movies():
    return kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        DATASET,
        file_path,
        pandas_kwargs={"compression": "zip"},
    )


def load_credits():
    return kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        DATASET,
        file_path_credits,
        pandas_kwargs={"compression": "zip"},
    )
    

def merge_movies_credits(movies, credits):
    # Both frames have title; keep the movies title and drop the credits copy.
    credits = credits.drop(columns=["title"])
    merged = movies.merge(credits, left_on="id", right_on="movie_id")
    print(f"merged rows: {len(merged)}")
    if len(merged) != EXPECTED_ROWS:
        raise ValueError(
            f"expected {EXPECTED_ROWS} rows after the merge, got {len(merged)}; some IDs didn't match"
        )
    return merged


def names_from_json(raw, limit=None):
    names = [item["name"] for item in json.loads(raw)]
    if limit is not None:
        return names[:limit]
    return names


def print_json_samples(df):
    for column in JSON_COLUMNS:
        print(f"{column}: {df.loc[0, column]}")

    print("parsed genres:", names_from_json(df.loc[0, "genres"]))
    print("parsed keywords:", names_from_json(df.loc[0, "keywords"]))
    print("top billed cast:", names_from_json(df.loc[0, "cast"], limit=TOP_BILLED_CAST))
    print("parsed crew:", names_from_json(df.loc[0, "crew"]))


def main():
    movies = load_movies()
    credits = load_credits()
    df = merge_movies_credits(movies, credits)
    print("columns:", list(df.columns))
    print_json_samples(df)


if __name__ == "__main__":
    main()
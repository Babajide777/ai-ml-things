import json

import kagglehub
from kagglehub import KaggleDatasetAdapter

DATASET = "tmdb/tmdb-movie-metadata"
file_path = "tmdb_5000_movies.csv"
file_path_credits = "tmdb_5000_credits.csv"
EXPECTED_ROWS = 4803
TOP_BILLED_CAST = 5
NAME_COLUMNS = ("genre_names", "keyword_names", "top_cast", "directors")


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


def directors_from_crew(raw):
    """Keep a name only when that credit's job is Director.

    Returns a list so co-directors (the Wachowskis, the Coen brothers) all stay.
    Other jobs are dropped, so a director who also wrote or produced is kept once.
    """
    directors = []
    for item in json.loads(raw):
        if item["job"] == "Director":
            directors.append(item["name"])
    return directors


def add_parsed_columns(df):
    df["genre_names"] = df["genres"].apply(names_from_json)
    df["keyword_names"] = df["keywords"].apply(names_from_json)
    df["top_cast"] = df["cast"].apply(lambda raw: names_from_json(raw, limit=TOP_BILLED_CAST))
    df["directors"] = df["crew"].apply(directors_from_crew)
    return df


def print_gaps(df):
    empty_keywords = int(df["keyword_names"].map(len).eq(0).sum())
    empty_cast = int(df["top_cast"].map(len).eq(0).sum())
    no_director = int(df["directors"].map(len).eq(0).sum())
    print(f"empty keyword lists: {empty_keywords}")
    print(f"empty cast: {empty_cast}")
    print(f"no director: {no_director}")


def squash_token(name):
    # Capitalize each word, then drop the spaces: "science fiction" -> "ScienceFiction".
    # Leaving the rest of the word alone keeps "McDormand" from becoming "Mcdormand".
    return "".join(word[:1].upper() + word[1:] for word in name.split())


def squash_tokens(names):
    return [squash_token(name) for name in names]


def tokenize_names(df):
    # Cast and directors have to be one token each, or "Sam Worthington" matches
    # every other Sam. Genres and keywords get the same treatment: "Science Fiction"
    # and "space war" are each one concept, and a leftover space would let those
    # words match unrelated films on their own.
    for column in NAME_COLUMNS:
        df[column] = df[column].apply(squash_tokens)
    return df


def build_features(row):
    parts = [row["title"]]
    for column in NAME_COLUMNS:
        parts.extend(row[column])
    return " ".join(parts)


def main():
    movies = load_movies()
    credits = load_credits()
    df = merge_movies_credits(movies, credits)
    df = add_parsed_columns(df)
    print_gaps(df)

    avatar = df.loc[df["title"] == "Avatar"].iloc[0]
    print("Avatar directors:", avatar["directors"])

    df = tokenize_names(df)
    df["features"] = df.apply(build_features, axis=1)
    print("Avatar features:", df.loc[df["title"] == "Avatar", "features"].iloc[0])


if __name__ == "__main__":
    main()

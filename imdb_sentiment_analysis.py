from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

RANDOM_STATE = 42


def load_data():
    ds = load_dataset("stanfordnlp/imdb")
    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    return train_df, test_df


def preprocess_data(df):
    df = df.dropna()
    df = df.drop_duplicates()
    df = df.reset_index(drop=True)
    return df


def print_class_balance(df, name):
    counts = df["label"].value_counts().sort_index()
    shares = df["label"].value_counts(normalize=True).sort_index()
    print(f"{name} class balance (0=negative, 1=positive):")
    for label in counts.index:
        print(f"  {label}: {counts[label]} ({shares[label]:.1%})")


def remove_train_test_overlap(train_df, test_df):
    overlap = set(train_df["text"]) & set(test_df["text"])
    print(f"reviews in both train and test: {len(overlap)}")

    merged = train_df.merge(test_df, on="text", how="inner", suffixes=("_train", "_test"))
    noisy = set(merged.loc[merged["label_train"] != merged["label_test"], "text"])
    print(f"overlapping reviews with different labels: {len(noisy)}")
    if noisy:
        train_df = train_df[~train_df["text"].isin(noisy)].reset_index(drop=True)
        print(f"train size after dropping label conflicts: {len(train_df)}")

    # Keep the training copy. A test row the model already saw does not measure generalization.
    test_df = test_df[~test_df["text"].isin(overlap)].reset_index(drop=True)
    return train_df, test_df


def make_baseline_pipeline():
    return make_pipeline(
        CountVectorizer(ngram_range=(1, 2), min_df=20),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )


def main():
    train_df, test_df = load_data()
    train_df = preprocess_data(train_df)
    test_df = preprocess_data(test_df)
    print_class_balance(train_df, "train")
    print_class_balance(test_df, "test")
    train_df, test_df = remove_train_test_overlap(train_df, test_df)
    print(f"test size after removing overlap: {len(test_df)}")
    print_class_balance(test_df, "test after removing overlap")

    baseline = make_baseline_pipeline()
    baseline.fit(train_df["text"], train_df["label"])
    accuracy = baseline.score(test_df["text"], test_df["label"])
    print(f"baseline test accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    main()
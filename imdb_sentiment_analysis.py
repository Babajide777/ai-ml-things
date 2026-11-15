from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline

RANDOM_STATE = 42
C_VALUES = [0.01, 0.1, 1, 10]
BOOK_CORRECT_NEGATIVE = 10795
BOOK_CORRECT_POSITIVE = 10966
BOOK_TEST_SIZE = 24800
NEW_REVIEWS = [
    "The long lines and poor customer service really turned me off.",
    "The food was great.",
    "not bad at all",
]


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


def make_search_pipeline():
    return Pipeline([
        ("vectorizer", CountVectorizer(ngram_range=(1, 2), min_df=20)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def search_param_grid():
    # ngram_range and min_df stay at the baseline settings. The search covers the three requested choices.
    return {
        "vectorizer": [
            CountVectorizer(ngram_range=(1, 2), min_df=20),
            TfidfVectorizer(ngram_range=(1, 2), min_df=20),
        ],
        "vectorizer__stop_words": ["english", None],
        "clf__C": C_VALUES,
    }


def search_models(train_df):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        estimator=make_search_pipeline(),
        param_grid=search_param_grid(),
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(train_df["text"], train_df["label"])
    return grid


def report_search(grid):
    print("=== Count vs TF-IDF, stop words, C ===")
    rows = zip(
        grid.cv_results_["mean_test_score"],
        grid.cv_results_["std_test_score"],
        grid.cv_results_["params"],
    )
    for mean, std, params in sorted(rows, key=lambda row: row[0], reverse=True):
        name = type(params["vectorizer"]).__name__
        stop_words = params["vectorizer__stop_words"]
        c = params["clf__C"]
        print(f"{name}, stop_words={stop_words}, C={c}: CV accuracy {mean:.4f} +/- {std:.4f}")

    best = grid.best_params_
    print(
        f"best: {type(best['vectorizer']).__name__}, "
        f"stop_words={best['vectorizer__stop_words']}, C={best['clf__C']}"
    )


def evaluate_on_test(model, test_df):
    y_true = test_df["label"]
    y_pred = model.predict(test_df["text"])
    y_proba = model.predict_proba(test_df["text"])[:, 1]
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    correct_negative = int(matrix[0, 0])
    correct_positive = int(matrix[1, 1])
    correct = correct_negative + correct_positive
    n = len(test_df)
    book_correct = BOOK_CORRECT_NEGATIVE + BOOK_CORRECT_POSITIVE

    print("=== test evaluation ===")
    print(f"accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_true, y_proba):.4f}")
    print("confusion matrix (rows=actual [0, 1], cols=predicted [0, 1]):")
    print(matrix)
    print(
        f"correct: {correct_negative} negative + {correct_positive} positive "
        f"= {correct} of {n} ({correct / n:.1%})"
    )
    print(
        f"book: {BOOK_CORRECT_NEGATIVE} negative + {BOOK_CORRECT_POSITIVE} positive "
        f"= {book_correct} of about {BOOK_TEST_SIZE} ({book_correct / BOOK_TEST_SIZE:.1%})"
    )


def score_new_text(model):
    probabilities = model.predict_proba(NEW_REVIEWS)[:, 1]
    print("=== new text (probability of positive) ===")
    for review, probability in zip(NEW_REVIEWS, probabilities):
        print(f"{probability:.4f}  {review}")


def print_top_coefficients(model, n=15):
    words = model.named_steps["vectorizer"].get_feature_names_out()
    coefficients = model.named_steps["clf"].coef_[0]
    order = coefficients.argsort()

    print("=== 15 most positive coefficients ===")
    for index in order[-n:][::-1]:
        print(f"{coefficients[index]: .4f}  {words[index]}")

    print("=== 15 most negative coefficients ===")
    for index in order[:n]:
        print(f"{coefficients[index]: .4f}  {words[index]}")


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

    grid = search_models(train_df)
    report_search(grid)
    model = grid.best_estimator_
    evaluate_on_test(model, test_df)
    score_new_text(model)
    print_top_coefficients(model)

if __name__ == "__main__":
    main()
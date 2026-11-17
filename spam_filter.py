from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

RANDOM_STATE = 42
TEST_SIZE = 0.2
C_VALUES = [0.01, 0.1, 1, 10, 30, 100]


def load_data():
    ds = load_dataset("ucirvine/sms_spam")
    return ds["train"].to_pandas()


def preprocess_data(df):
    df = df.drop_duplicates()
    df = df.reset_index(drop=True)
    return df


def split_data(df):
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    return train_df, test_df


def check_class_balance(df):
    print(df["label"].value_counts())
    print(df["label"].value_counts(normalize=True))


def make_naive_bayes_pipeline():
    return Pipeline([
        ("vectorizer", CountVectorizer(ngram_range=(1, 2), min_df=20)),
        ("classifier", MultinomialNB(alpha=1.0)),
    ])


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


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



def report_baseline(train_df):
    scores = cross_val_score(
        make_naive_bayes_pipeline(),
        train_df["sms"],
        train_df["label"],
        cv=make_cv(),
        scoring="accuracy",
        n_jobs=-1,
    )
    print(f"baseline CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")


def search_models(train_df):
    grid = GridSearchCV(
        estimator=make_naive_bayes_pipeline(),
        param_grid=search_param_grid(),
        cv=make_cv(),
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(train_df["sms"], train_df["label"])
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
    y_pred = model.predict(test_df["sms"])
    y_proba = model.predict_proba(test_df["sms"])[:, 1]
    return y_true, y_pred, y_proba



def main():
    df = load_data()
    df = preprocess_data(df)
    train_df, test_df = split_data(df)
    check_class_balance(train_df)
    check_class_balance(test_df)



if __name__ == "__main__":
    main()
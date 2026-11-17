from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
TEST_SIZE = 0.2
# Accuracy is about 87% for a filter that calls every message ham.
# Average precision scores how well spam is ranked above ham.
CV_SCORING = "average_precision"
MIN_SPAM_PRECISION = 0.99
SPAM_LABEL = 1
NGRAM_RANGES = [(1, 1), (1, 2)]
ALPHA_VALUES = [0.01, 0.1, 0.5, 1.0, 5.0]
C_VALUES = [0.01, 0.1, 1, 10, 30, 100]
NEW_MESSAGES = [
    (
        "book ham",
        "Can you attend a code review on Tuesday? Need to make sure the logic is rock solid.",
    ),
    (
        "book spam",
        "Why pay more for expensive meds when you can order them online and save $$$?",
    ),
    (
        "own borderline",
        "URGENT: can you call me? Not a prize, just locked out. Please reply or text me back.",
    ),
]


def load_data():
    ds = load_dataset("ucirvine/sms_spam")
    df = ds["train"].to_pandas()
    print("columns:", list(df.columns))
    print(f"rows: {len(df)}, missing values: {int(df.isna().sum().sum())}")
    return df


def preprocess_data(df):
    print(f"rows before cleaning: {len(df)}")
    df = df.copy()
    df["sms"] = df["sms"].astype(str).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"rows after strip and drop_duplicates: {len(df)}")
    return df


def print_class_balance(df, name):
    counts = df["label"].value_counts().sort_index()
    shares = df["label"].value_counts(normalize=True).sort_index()
    print(f"{name} class balance (0=ham, 1=spam):")
    for label in counts.index:
        print(f"  {label}: {counts[label]} ({shares[label]:.1%})")


def split_data(df):
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_naive_bayes_pipeline():
    return Pipeline([
        ("vectorizer", CountVectorizer()),
        ("clf", MultinomialNB()),
    ])


def naive_bayes_param_grid():
    return {
        "vectorizer__ngram_range": NGRAM_RANGES,
        "clf__alpha": ALPHA_VALUES,
    }


def make_logistic_pipeline():
    return Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def logistic_param_grid():
    return {
        "vectorizer__ngram_range": NGRAM_RANGES,
        "clf__C": C_VALUES,
    }


def spam_probability(model, texts):
    spam_index = list(model.classes_).index(SPAM_LABEL)
    return model.predict_proba(texts)[:, spam_index]


def search_models(pipeline, param_grid, train_df):
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=make_cv(),
        scoring=CV_SCORING,
        n_jobs=-1,
    )
    grid.fit(train_df["sms"], train_df["label"])
    return grid


def format_params(params):
    return ", ".join(f"{key.split('__')[-1]}={value}" for key, value in params.items())


def report_search(name, grid):
    print(f"=== {name}: CV {CV_SCORING} ===")
    rows = zip(
        grid.cv_results_["mean_test_score"],
        grid.cv_results_["std_test_score"],
        grid.cv_results_["params"],
    )
    for mean, std, params in sorted(rows, key=lambda row: row[0], reverse=True):
        print(f"{format_params(params)}: {mean:.4f} +/- {std:.4f}")
    print(f"best {name}: {format_params(grid.best_params_)} ({grid.best_score_:.4f})")


def evaluate_on_test(name, model, test_df):
    y_true = test_df["label"]
    y_pred = model.predict(test_df["sms"])
    y_proba = spam_probability(model, test_df["sms"])
    print(f"=== {name} test evaluation at the default 0.5 cutoff (spam = 1) ===")
    print(f"precision: {precision_score(y_true, y_pred, pos_label=SPAM_LABEL, zero_division=0):.4f}")
    print(f"recall: {recall_score(y_true, y_pred, pos_label=SPAM_LABEL, zero_division=0):.4f}")
    print(f"F1: {f1_score(y_true, y_pred, pos_label=SPAM_LABEL, zero_division=0):.4f}")
    print(f"PR AUC: {average_precision_score(y_true, y_proba, pos_label=SPAM_LABEL):.4f}")
    print("confusion matrix (rows=actual [0, 1], cols=predicted [0, 1]):")
    print(confusion_matrix(y_true, y_pred, labels=[0, SPAM_LABEL]))
    print()


def choose_precision_threshold(y_true, y_proba, min_precision=MIN_SPAM_PRECISION):
    """Highest recall among cutoffs whose spam precision is at least min_precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba, pos_label=SPAM_LABEL)
    best = None
    for p, r, threshold in zip(precision[:-1], recall[:-1], thresholds):
        if p < min_precision:
            continue
        candidate = (r, p, float(threshold))
        if best is None or candidate > best:
            best = candidate
    return best


def report_operating_point(name, y_true, y_pred):
    print(f"precision: {precision_score(y_true, y_pred, pos_label=SPAM_LABEL, zero_division=0):.4f}")
    print(f"recall: {recall_score(y_true, y_pred, pos_label=SPAM_LABEL, zero_division=0):.4f}")
    print(f"F1: {f1_score(y_true, y_pred, pos_label=SPAM_LABEL, zero_division=0):.4f}")
    print("confusion matrix (rows=actual [0, 1], cols=predicted [0, 1]):")
    print(confusion_matrix(y_true, y_pred, labels=[0, SPAM_LABEL]))


def choose_and_report_threshold(name, model, train_df, test_df):
    print(
        "A wrong spam flag hides a real message. A missed spam message is only an extra ad. "
        "Hiding mail is the costly mistake, so the cutoff has to keep spam precision at "
        f"{MIN_SPAM_PRECISION:.0%} or higher, and recall is whatever that cutoff still allows."
    )
    print(f"Choosing the cutoff from out-of-fold scores on the training set, then applying it once to test.")
    oof_proba = cross_val_predict(
        model,
        train_df["sms"],
        train_df["label"],
        cv=make_cv(),
        method="predict_proba",
        n_jobs=-1,
    )
    oof_proba = oof_proba[:, list(model.classes_).index(SPAM_LABEL)]
    chosen = choose_precision_threshold(train_df["label"], oof_proba)
    if chosen is None:
        print(f"no training cutoff reached {MIN_SPAM_PRECISION:.0%} spam precision")
        return None

    _, _, threshold = chosen
    print(f"=== {name} cutoff {threshold:.4f} (spam precision >= {MIN_SPAM_PRECISION:.0%}) ===")
    oof_pred = (oof_proba >= threshold).astype(int)
    print("out-of-fold training scores:")
    report_operating_point(name, train_df["label"], oof_pred)

    test_proba = spam_probability(model, test_df["sms"])
    test_pred = (test_proba >= threshold).astype(int)
    print("test set at the same cutoff:")
    report_operating_point(name, test_df["label"], test_pred)
    print()
    return threshold


def print_top_spam_tokens(model, n=12):
    words = model.named_steps["vectorizer"].get_feature_names_out()
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        scores = clf.coef_[0]
        title = "logistic coefficients"
    else:
        spam_index = list(clf.classes_).index(SPAM_LABEL)
        ham_index = list(clf.classes_).index(0)
        scores = clf.feature_log_prob_[spam_index] - clf.feature_log_prob_[ham_index]
        title = "naive Bayes log-probability gap, spam minus ham"
    order = scores.argsort()
    print(f"=== {n} tokens most associated with spam ({title}) ===")
    for index in order[-n:][::-1]:
        print(f"{scores[index]: .3f}  {words[index]}")
    print()


def score_new_messages(name, model, threshold):
    texts = [text for _, text in NEW_MESSAGES]
    probabilities = spam_probability(model, texts)
    cutoff = 0.5 if threshold is None else threshold
    print(f"=== new messages ({name}; spam if probability >= {cutoff:.4f}) ===")
    for (tag, text), probability in zip(NEW_MESSAGES, probabilities):
        at_half = "spam" if probability >= 0.5 else "ham"
        at_cutoff = "spam" if probability >= cutoff else "ham"
        print(f"{probability:.4f}  at 0.5: {at_half:4}  at cutoff: {at_cutoff:4}  [{tag}] {text}")


def main():
    df = load_data()
    df = preprocess_data(df)
    print_class_balance(df, "all")
    train_df, test_df = split_data(df)
    print(f"train size: {len(train_df)}, test size: {len(test_df)}")
    print_class_balance(train_df, "train")
    print_class_balance(test_df, "test")
    ham_share = 1 - train_df["label"].mean()
    print(f"calling every training message ham would score {ham_share:.1%} accuracy")
    print()

    nb_grid = search_models(make_naive_bayes_pipeline(), naive_bayes_param_grid(), train_df)
    report_search("Naive Bayes", nb_grid)
    print()
    lr_grid = search_models(make_logistic_pipeline(), logistic_param_grid(), train_df)
    report_search("Logistic regression", lr_grid)
    print()

    evaluate_on_test("Naive Bayes", nb_grid.best_estimator_, test_df)
    evaluate_on_test("Logistic regression", lr_grid.best_estimator_, test_df)

    if lr_grid.best_score_ > nb_grid.best_score_:
        winner_name = "Logistic regression"
        winner = lr_grid.best_estimator_
    else:
        winner_name = "Naive Bayes"
        winner = nb_grid.best_estimator_
    print(
        f"winner by CV average precision: {winner_name} "
        f"({max(nb_grid.best_score_, lr_grid.best_score_):.4f})"
    )
    print()
    print_top_spam_tokens(winner)
    threshold = choose_and_report_threshold(winner_name, winner, train_df, test_df)
    score_new_messages(winner_name, winner, threshold)


if __name__ == "__main__":
    main()

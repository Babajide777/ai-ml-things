import kagglehub
import numpy as np
from kagglehub import KaggleDatasetAdapter
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

file_path = "creditcard.csv"
FEATURES = [
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount", "Time",
]
TARGET = "Class"
TEST_SIZE = 0.2
VAL_SIZE = 0.2  # fraction of the full dataset held out as validation
RANDOM_STATE = 42
TARGET_PRECISION = 0.90
# Candidate PCA ranks to search on validation (features are 30-D)
K_CANDIDATES = list(range(2, 30))


def load_data():
    return kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "mlg-ulb/creditcardfraud",
        file_path,
        pandas_kwargs={"compression": "zip"},
    )


def split_data(df):
    X = df[FEATURES]
    y = df[TARGET]

    # Hold out test, then split remaining into train / validation.
    # Val_size / (1 - Test_size) keeps overall validation ≈ Val_size of all data.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def fit_scaler_pca(X_legit, n_components):
    """Fit StandardScaler + PCA on legitimate rows only."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_legit)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_scaled)
    return scaler, pca


def squared_reconstruction_error(scaler, pca, X):
    """Score = ||x_scaled - PCA_reconstruct(x_scaled)||^2 (higher ⇒ more anomalous)."""
    X_scaled = scaler.transform(X)
    X_recon = pca.inverse_transform(pca.transform(X_scaled))
    return np.sum((X_scaled - X_recon) ** 2, axis=1)


def threshold_for_target_precision(y_true, scores, target_precision):
    """
    Among thresholds with precision >= target_precision, pick the one with
    highest recall. Returns (threshold, precision, recall) or None if unmet.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # precision/recall length = len(thresholds) + 1; last point has no threshold
    precision = precision[:-1]
    recall = recall[:-1]
    if len(thresholds) == 0:
        return None

    ok = precision >= target_precision
    if not np.any(ok):
        return None

    # Prefer higher recall; break ties with higher precision, then lower threshold
    idx = np.where(ok)[0]
    best = idx[np.lexsort((-precision[idx], -recall[idx]))][0]
    return float(thresholds[best]), float(precision[best]), float(recall[best])


def choose_k_and_threshold(X_train_legit, X_val, y_val, k_candidates, target_precision):
    best = None
    for k in k_candidates:
        scaler, pca = fit_scaler_pca(X_train_legit, n_components=k)
        scores = squared_reconstruction_error(scaler, pca, X_val)
        chosen = threshold_for_target_precision(y_val, scores, target_precision)
        if chosen is None:
            print(f"  k={k:2d}: no threshold reaches precision >= {target_precision:.2f}")
            continue

        threshold, precision, recall = chosen
        print(
            f"  k={k:2d}: threshold={threshold:.4f}, "
            f"val precision={precision:.4f}, val recall={recall:.4f}"
        )
        candidate = {
            "k": k,
            "scaler": scaler,
            "pca": pca,
            "threshold": threshold,
            "val_precision": precision,
            "val_recall": recall,
        }
        if best is None or recall > best["val_recall"] or (
            recall == best["val_recall"] and precision > best["val_precision"]
        ):
            best = candidate
    return best


def fit_random_forest(X_train, y_train):
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate_binary(name, y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_true, scores)
    print(f"{name}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  PR AUC:    {pr_auc:.4f}")
    return {"name": name, "precision": precision, "recall": recall, "pr_auc": pr_auc}


def main():
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    X_train_legit = X_train[y_train == 0]
    print(
        f"Splits - train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}; "
        f"legit train rows for PCA: {len(X_train_legit)}"
    )
    print(f"Selecting k and threshold for target precision >= {TARGET_PRECISION:.2f}")
    print()

    best = choose_k_and_threshold(
        X_train_legit, X_val, y_val, K_CANDIDATES, TARGET_PRECISION
    )
    if best is None:
        raise RuntimeError(
            f"No (k, threshold) pair reached precision >= {TARGET_PRECISION} on validation."
        )

    print()
    print(
        f"Chosen PCA: k={best['k']}, threshold={best['threshold']:.4f} "
        f"(val precision={best['val_precision']:.4f}, "
        f"val recall={best['val_recall']:.4f})"
    )
    print()

    # Chapter 3 supervised baseline: random forest, same target-precision rule on val
    rf = fit_random_forest(X_train, y_train)
    rf_val_scores = rf.predict_proba(X_val)[:, 1]
    rf_chosen = threshold_for_target_precision(y_val, rf_val_scores, TARGET_PRECISION)
    if rf_chosen is None:
        raise RuntimeError(
            f"Random forest could not reach precision >= {TARGET_PRECISION} on validation."
        )
    rf_threshold, rf_val_p, rf_val_r = rf_chosen
    print(
        f"Chosen RF threshold={rf_threshold:.4f} "
        f"(val precision={rf_val_p:.4f}, val recall={rf_val_r:.4f})"
    )
    print()

    # Single test evaluation (no further tuning)
    pca_test_scores = squared_reconstruction_error(best["scaler"], best["pca"], X_test)
    rf_test_scores = rf.predict_proba(X_test)[:, 1]

    print(f"Test set (target precision {TARGET_PRECISION:.2f} tuned on validation only)")
    print("-" * 60)
    pca_row = evaluate_binary("PCA reconstruction", y_test, pca_test_scores, best["threshold"])
    rf_row = evaluate_binary("Chapter 3 Random Forest", y_test, rf_test_scores, rf_threshold)
    print()
    print(f"{'Model':<28} {'Precision':>10} {'Recall':>10} {'PR AUC':>10}")
    print("-" * 60)
    for row in (pca_row, rf_row):
        print(
            f"{row['name']:<28} {row['precision']:10.4f} "
            f"{row['recall']:10.4f} {row['pr_auc']:10.4f}"
        )


if __name__ == "__main__":
    main()

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import confusion_matrix, precision_score, recall_score

TEST_SIZE = 0.2
RANDOM_STATE = 42
# In sklearn's dataset, 0 = malignant and 1 = benign.
# We flip the labels so malignant (cancer) is the positive class, 1,
# so recall, precision and the confusion matrix all measure cancers caught.
POSITIVE_LABEL = "malignant"
LOGISTIC_REGRESSION_C_VALUES = [0.01, 0.1, 1, 10]
SVM_C_VALUES = [0.1, 1, 10, 100]
SVM_GAMMA_VALUES = ["scale", 0.001, 0.01, 0.1]


def load_data():
    data = load_breast_cancer()
    X = data.data
    y = 1 - data.target  # flip: malignant -> 1, benign -> 0
    return X, y


def split_data(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def make_scaled_logistic_regression_pipeline():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(random_state=RANDOM_STATE),
    )   

    
def make_scaled_svm_pipeline():
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf"),
    )


def grid_search_cv(pipeline, X_train, y_train, param_grid):
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv_splitter,
        scoring="recall",  # Measures malignant (1) recall because y was flipped
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    return grid


def report_results(model_name, grid, X_test, y_test):
    best_idx = grid.best_index_
    mean_cv_recall = grid.cv_results_["mean_test_score"][best_idx]
    std_cv_recall = grid.cv_results_["std_test_score"][best_idx]

    print(f"=== {model_name} ===")
    print(f"Best Parameters: {grid.best_params_}")
    print(f"CV Malignant Recall: {mean_cv_recall:.4f} ± {std_cv_recall:.4f}")

    # Evaluate once on the held-out test set
    y_pred = grid.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    test_precision = precision_score(y_test, y_pred)
    test_recall = recall_score(y_test, y_pred)

    print("Test Confusion Matrix (rows=actual [0, 1], cols=pred [0, 1]):")
    print(cm)
    print(f"Test Precision (malignant): {test_precision:.4f}")
    print(f"Test Recall (malignant):    {test_recall:.4f}\n")


def main():
    X, y = load_data()
    counts = np.bincount(y)
    print(f"benign (0): {counts[0]}, {POSITIVE_LABEL} (1): {counts[1]}")
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # 1. Tune Logistic Regression
    lr_pipeline = make_scaled_logistic_regression_pipeline()
    lr_param_grid = {
        "logisticregression__C": LOGISTIC_REGRESSION_C_VALUES
    }
    lr_grid = grid_search_cv(lr_pipeline, X_train, y_train, lr_param_grid)
    
    
    # 2. Tune SVC (RBF)
    svm_pipeline = make_scaled_svm_pipeline()
    svm_param_grid = {
        "svc__C": SVM_C_VALUES,
        "svc__gamma": SVM_GAMMA_VALUES,
    }
    svm_grid = grid_search_cv(svm_pipeline, X_train, y_train, svm_param_grid)
    
    
    # 3. Report CV metrics and final test set evaluation
    report_results("Logistic Regression", lr_grid, X_test, y_test)
    report_results("SVC (RBF)", svm_grid, X_test, y_test)


if __name__ == "__main__":
    main()
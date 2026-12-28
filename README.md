# AI / ML Things

A growing collection of small, self-contained machine learning experiments. Each mini-project lives in its own file and has its own run command.

The projects move from classical models (clustering, regression, classification) through text classification and anomaly detection to semantic search and retrieval-augmented generation (RAG).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Some projects pull data from [Kaggle](https://www.kaggle.com/) via `kagglehub`. Authenticate once if prompted when you first run them.

The text classification projects download their datasets from [Hugging Face](https://huggingface.co/) on first run, and the search and RAG projects download the `all-MiniLM-L6-v2` embedding model.

The RAG assistant also needs [Ollama](https://ollama.com/), which runs the language model on your own computer. See [RAG Assistant](#rag-assistant) for its extra setup.

Run every script from the repo root, because some of them read files by relative path.

## Mini-projects

| Project                                                                    | File                            | Topics                                            |
| -------------------------------------------------------------------------- | ------------------------------- | ------------------------------------------------- |
| [Mall Customer Segmentation](#mall-customer-segmentation)                  | `mall_customer_segmentation.py` | K-Means, elbow method, feature scaling            |
| [Iris KNN](#iris-knn)                                                      | `iris_knn.py`                   | KNN, train/test split, StandardScaler             |
| [Iris Pipeline + CV](#iris-pipeline--cv)                                   | `iris_pipeline.py`              | Pipeline, cross-validation, KNN                   |
| [Log Loss](#log-loss)                                                      | `log_loss.py`                   | log loss, accuracy, probability                   |
| [California Housing: Linear vs Dummy](#california-housing-linear-vs-dummy) | `linear_reg_v_dum_baseline.py`  | LinearRegression, DummyRegressor, R²              |
| [California Housing Decision Tree](#california-housing-decision-tree)      | `caliornia_decision_tree.py`    | DecisionTree, depth sweep, cross-validation       |
| [NYC Taxi Fare](#nyc-taxi-fare)                                            | `nyc_taxi_fare_prediction.py`   | pipelines, trees, forests, gradient boosting      |
| [Credit Card Fraud](#credit-card-fraud)                                    | `credit_fraud_fraud.py`         | logistic regression, class weight, threshold cost |
| [SVM vs Logistic Regression](#svm-vs-logistic-regression)                  | `svm_vslogistic_regression.py`  | SVM, logistic regression, GridSearchCV, recall    |
| [IMDB Sentiment Analysis](#imdb-sentiment-analysis)                        | `imdb_sentiment_analysis.py`    | CountVectorizer, TF-IDF, logistic regression      |
| [SMS Spam Filter](#sms-spam-filter)                                        | `spam_filter.py`                | Naive Bayes, TF-IDF, precision threshold          |
| [Movie Recommender](#movie-recommender)                                    | `movie_recommender.py`          | content-based filtering, cosine similarity        |
| [PCA Fraud Detector](#pca-fraud-detector)                                  | `pca_fraud_detector.py`         | PCA, anomaly detection, random forest             |
| [Semantic Search](#semantic-search)                                        | `semantic_search.py`            | embeddings, TF-IDF, hybrid search (RRF)           |
| [Chunk Search](#chunk-search)                                              | `chunk_search.py`               | chunking, embeddings, retrieval evaluation        |
| [RAG Assistant](#rag-assistant)                                            | `rag_assistant.py`              | RAG, prompt building, local LLM (Ollama)          |

---

### Mall Customer Segmentation

Clusters mall shoppers by **annual income** and **spending score** using K-Means.

**What it does**

1. Loads the [Mall Customers](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) dataset
2. Standardizes the two features
3. Plots an elbow curve to help choose `k`
4. Fits K-Means (`k=5` by default), plots segments + centroids
5. Labels each cluster with low / average / high income and spending bands

**Run**

```bash
python mall_customer_segmentation.py
```

---

### Iris KNN

Classifies Iris flowers with K-Nearest Neighbors, comparing odd values of `k`.

**What it does**

1. Loads the built-in Iris dataset
2. Stratified train/test split
3. Standardizes features (fit on train, transform test)
4. Trains KNN for `k = 1, 3, 5, 7, 9` and prints test accuracy

**Run**

```bash
python iris_knn.py
```

---

### Iris Pipeline + CV

Same Iris + KNN setup, but scaling and the classifier are wrapped in a `Pipeline`, evaluated with 5-fold cross-validation.

**What it does**

1. Loads the Iris dataset
2. Builds a `Pipeline(StandardScaler → KNeighborsClassifier)` for each odd `k`
3. Runs `cross_val_score(..., cv=5)` so the scaler is fit only on each fold’s training data
4. Prints mean and standard deviation of the five fold scores

**Run**

```bash
python iris_pipeline.py
```

---

### Log Loss

Works through log loss by hand, then checks the result against scikit-learn.

**What it does**

1. Computes `-log(p)` for a few probabilities placed on the true class
2. Scores two models when the true label is “no” (`p(yes)` of 0.6 and 0.99)
3. Averages those losses and compares them to `sklearn.metrics.log_loss`
4. Thresholds those probabilities at 0.5 and prints accuracy (both put more than half their probability on “yes”, so accuracy is 0)

**Run**

```bash
python log_loss.py
```

---

### California Housing: Linear vs Dummy

Predicts California median house value and checks whether linear regression beats predicting the training mean.

**What it does**

1. Loads `fetch_california_housing` (target is in units of $100,000)
2. Holds out 20% as a test set
3. Fits a `DummyRegressor` (mean) and a scaled `LinearRegression`
4. Prints test MAE and RMSE in dollars, plus R²
5. Prints train vs test R² for the linear model (gap hints at over/underfitting)

**Run**

```bash
python linear_reg_v_dum_baseline.py
```

---

### California Housing Decision Tree

Same housing data, with a decision-tree depth sweep before a test-set comparison.

**What it does**

1. Loads California housing and holds out 20% as a test set
2. Sweeps `max_depth` in `{1, 2, 3, 5, 8, 12, 20, None}` on the training set
3. Records train R² and 5-fold CV R² (mean ± std) and plots both curves
4. Picks the depth with the best CV mean, preferring a shallower tree when it is within one standard deviation
5. Compares that tree to a mean dummy and a scaled linear regression on the test set (MAE, RMSE in dollars, R²)

**Run**

```bash
python caliornia_decision_tree.py
```

---

### NYC Taxi Fare

Predicts yellow-taxi fare from trip features known at pickup, and compares several regressors on cross-validated MAE.

Shared metric helpers live in `ml_utils.py` (`regression_metrics`, `format_results`).

**What it does**

1. Loads seaborn’s `taxis` dataset
2. Drops `tip`, `tolls`, and `total` (known only after the ride), builds pickup hour and day-of-week, and drops rows missing a borough
3. Uses distance, passengers, pickup time, and pickup/dropoff borough
4. Sweeps decision-tree depth by 5-fold CV MAE and keeps the simpler tree when it is within one standard deviation of the best
5. Compares a mean dummy, scaled linear regression, the chosen tree, a random forest, and histogram gradient boosting
6. Fits every model once on the full training set, prints test MAE / RMSE / R², and lists the 10 largest absolute errors for linear regression and gradient boosting

**Run**

```bash
python nyc_taxi_fare_prediction.py
```

---

### Credit Card Fraud

Trains logistic regression on the [credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset and picks a decision threshold by cost, not by the default 0.5 cutoff.

False positives cost £5 and false negatives cost £500.

**What it does**

1. Loads `creditcard.csv` from Kaggle (`V1`–`V28`, `Amount`, `Time` → `Class`)
2. Stratified split into train / validation / test (about 60% / 20% / 20%)
3. Fits two scaled logistic regressions: a plain baseline and one with `class_weight="balanced"`
4. On validation, prints the confusion matrix, precision and recall at 0.5, ROC-AUC, and average precision
5. Sweeps thresholds from 0.01 to 0.99 and keeps the one with the lowest validation cost
6. Scores only the cheaper model once on the test set (cost, precision, recall)

**Run**

```bash
python credit_fraud_fraud.py
```

---

### SVM vs Logistic Regression

Compares scaled logistic regression and an RBF support vector classifier on the Wisconsin breast cancer dataset, tuning both for malignant recall.

**What it does**

1. Loads `load_breast_cancer` and flips the labels so malignant is the positive class (`1`)
2. Prints the benign and malignant counts, then makes a stratified 80/20 train/test split
3. Tunes logistic regression over `C` in `{0.01, 0.1, 1, 10}` with 5-fold stratified `GridSearchCV`, scoring malignant recall
4. Tunes an RBF `SVC` over `C` in `{0.1, 1, 10, 100}` and `gamma` in `{scale, 0.001, 0.01, 0.1}` the same way
5. For each model, prints the best parameters, cross-validated recall (mean ± std), and a single test-set confusion matrix, precision, and recall

**Run**

```bash
python svm_vslogistic_regression.py
```

---

### IMDB Sentiment Analysis

Classifies [IMDB movie reviews](https://huggingface.co/datasets/stanfordnlp/imdb) as positive or negative with bag-of-words features and logistic regression.

**What it does**

1. Loads the train and test sets, removes duplicates, and drops test reviews that also appear in the training set
2. Scores a `CountVectorizer` + logistic regression baseline with 5-fold cross-validation
3. Uses `GridSearchCV` to compare `CountVectorizer` with `TfidfVectorizer`, English stop words with none, and six values of `C`
4. Evaluates the best model once on the test set (accuracy, ROC AUC, confusion matrix)
5. Scores three new sentences and prints the 15 most positive and most negative words and phrases

**Result:** TF-IDF with stop words kept and `C=10` won, with 90.0% test accuracy and a ROC AUC of 0.964. It still scores "not bad at all" as negative. The full output is in `run.txt`.

**Run**

```bash
python imdb_sentiment_analysis.py
```

---

### SMS Spam Filter

Compares Naive Bayes with logistic regression on the [SMS Spam Collection](https://huggingface.co/datasets/ucirvine/sms_spam), then picks a cutoff that rarely hides a real message.

**What it does**

1. Strips whitespace, removes duplicate messages, and makes a stratified 80/20 train/test split
2. Tunes `CountVectorizer` + `MultinomialNB` and `TfidfVectorizer` + `LogisticRegression` with 5-fold `GridSearchCV`, scoring average precision because about 88% of messages are not spam
3. Evaluates both on the test set at the default 0.5 cutoff
4. For the winner, uses out-of-fold training scores to find the cutoff with the highest recall at 99% spam precision or better, then applies it once to the test set
5. Prints the tokens most associated with spam and scores three new messages

**Result:** logistic regression won, with a test PR AUC of 0.981 against 0.967 for Naive Bayes. At the chosen cutoff of 0.784 it flagged no real messages in the test set and caught 84% of the spam.

**Run**

```bash
python spam_filter.py
```

---

### Movie Recommender

Recommends films similar to a given title, using only each film's own details from the [TMDB 5000](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) dataset.

**What it does**

1. Merges the movies and credits files on the film ID
2. Extracts genres, keywords, the top five cast members, and directors from their JSON columns
3. Joins each multi-word name into one token (`SamWorthington`), so a film matches on the whole name and not on every "Sam"
4. Builds one text string per film and measures cosine similarity with both `CountVectorizer` and `TfidfVectorizer`
5. Prints 10 recommendations from each version for Skyfall, Mulan, The Dark Knight, and Spirited Away

**Result:** neither version won outright. Counts kept Skyfall closer to other Bond films, while TF-IDF found more Miyazaki films for Spirited Away.

**Run**

```bash
python movie_recommender.py
```

---

### PCA Fraud Detector

Detects [credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) as an anomaly, without training on fraud labels, and compares it with a supervised random forest.

**What it does**

1. Stratified split into train / validation / test (60% / 20% / 20%)
2. Fits `StandardScaler` and `PCA` on legitimate training rows only
3. Scores each transaction by squared reconstruction error, where a higher score is more unusual
4. Uses validation data to choose the number of components (2 to 29) and the threshold with the highest recall at 90% precision or better
5. Trains a class-weighted random forest and picks its threshold by the same rule
6. Evaluates both once on the test set

**Result** (test set)

| Model                       | Precision | Recall | PR AUC |
| --------------------------- | --------- | ------ | ------ |
| PCA reconstruction (`k=27`) | 1.000     | 0.153  | 0.670  |
| Random forest               | 0.891     | 0.837  | 0.862  |

The random forest is much stronger when labels exist. PCA is an option when they don't, although fraud labels were still used here to choose `k` and the threshold.

**Run**

```bash
python pca_fraud_detector.py
```

---

### Semantic Search

Searches a 97-entry machine learning glossary (`glossary.json`) by meaning, and compares that with keyword search and a hybrid of the two.

**What it does**

1. Embeds each term and its meaning with `all-MiniLM-L6-v2` (384 numbers per entry) and builds a TF-IDF matrix from the same text
2. Combines the semantic and TF-IDF rankings with Reciprocal Rank Fusion (RRF)
3. Tests all three methods on 8 metaphor-style questions and 8 new, naturally worded ones, reporting how often the right term came first or in the top 3
4. Runs four off-topic questions and suggests a similarity cutoff for rejecting them

**Result** (8 new questions)

| Method       | Right term first | In top 3 |
| ------------ | ---------------- | -------- |
| Semantic     | 8/8              | 8/8      |
| TF-IDF       | 6/8              | 6/8      |
| Hybrid (RRF) | 6/8              | 7/8      |

Hybrid did best on the metaphor-style questions. Eight questions per set is too few to settle a winner.

**Run**

```bash
python semantic_search.py
```

---

### Chunk Search

Compares two ways of splitting a book chapter on PCA into chunks for semantic search.

**What it does**

1. Loads `06-principal-component-analysis.txt`, removes page headers and footers, and rejoins words split across lines
2. Version A cuts the whole chapter into 200-token chunks that overlap by 50 tokens
3. Version B splits by section first, then chunks each section and puts its heading at the start of every chunk
4. Checks that no chunk exceeds the embedding model's 256-token limit
5. Runs six questions and reports where the chunk containing the answer ranks

**Result**

| Version                     | Chunks | Right chunk first | In top 3 |
| --------------------------- | ------ | ----------------- | -------- |
| A: whole chapter            | 65     | 2/6               | 2/6      |
| B: by section, with heading | 66     | 3/6               | 5/6      |

**Extra setup**

The chapter text is not in this repo because it is copyrighted. To run this script, save your own plain-text copy of Chapter 6 of *Applied Machine Learning and AI for Engineers* (Prosise, 2022) as `06-principal-component-analysis.txt` in the repo root. The first line is skipped as a label, and each section heading must be on its own line.

**Run**

```bash
python chunk_search.py
```

---

### RAG Assistant

Answers questions about the same PCA chapter with a local language model, citing the passages it was given.

**What it does**

1. Builds and embeds the version B chunks from `chunk_search.py`
2. Retrieves the four chunks closest to the question
3. Sends them to `llama3.2` through Ollama, with instructions to use only those sources, cite them by number, and say "I don't know" when the answer isn't there
4. Runs five test questions, two of them outside the chapter, and prints each answer with its sources and token counts

**Result:** retrieval found the right chunk for all three questions the chapter covers, and the model declined both of the others. Its answers are not always faithful to the sources: on one question it gave a wrong figure and cited the wrong source.

**Extra setup**

1. Add the chapter text file described in [Chunk Search](#chunk-search)
2. Install [Ollama](https://ollama.com/download), then download the model:

```bash
ollama pull llama3.2
```

**Run**

With Ollama running:

```bash
python rag_assistant.py
```

---

<!--
Template for the next mini-project — copy under Mini-projects table + a section below:

| [Project Name](#project-name) | `your_file.py` | topic1, topic2 |

### Project Name

Short description of what the script explores.

**What it does**
1. Step one
2. Step two

**Run**

```bash
python your_file.py
```
-->

## License

Personal repo — use and adapt freely.

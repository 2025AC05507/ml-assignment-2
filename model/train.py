"""
train.py
--------
Trains the five required classification models on the chosen dataset, evaluates
them with six metrics, and saves everything the Streamlit app needs.

Models (as listed in the assignment comparison table):
    1. Logistic Regression
    2. Decision Tree Classifier
    3. K-Nearest Neighbour Classifier
    4. Naive Bayes (Gaussian)
    5. Random Forest (Ensemble)

Outputs (written into model/ and project root):
    model/<model>.joblib     one saved sklearn Pipeline per model
    model/metadata.json      feature names, target name, class labels
    model/metrics.csv        comparison table of all six metrics per model
    test_data.csv            hold-out test split (features + target) for the app

Usage:
    python download_data.py      # once, to create data/dataset.csv
    python train.py
"""

from __future__ import annotations

import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend so plots render on the BITS VM / CI
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from metrics_utils import evaluate_model

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_CSV = os.path.join(ROOT, "data", "dataset.csv")
TEST_CSV = os.path.join(ROOT, "test_data.csv")
METADATA_JSON = os.path.join(HERE, "metadata.json")
METRICS_CSV = os.path.join(HERE, "metrics.csv")
RESULTS_DIR = os.path.join(ROOT, "results")

TARGET_COLUMN = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_models():
    """Return {display_name: (filename, estimator)}."""
    return {
        "Logistic Regression": (
            "logistic_regression.joblib",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "Decision Tree": (
            "decision_tree.joblib",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
        ),
        "kNN": (
            "knn.joblib",
            KNeighborsClassifier(n_neighbors=7),
        ),
        "Naive Bayes": (
            "naive_bayes.joblib",
            GaussianNB(),
        ),
        "Random Forest (Ensemble)": (
            "random_forest.joblib",
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        ),
    }


def run_eda(df: pd.DataFrame, target: str) -> None:
    """Quick exploratory data analysis: prints a summary and saves plots to results/."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    numeric_cols = df.drop(columns=[target]).select_dtypes(include=["number"]).columns

    print("\n=== EDA summary ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns (incl. target)")
    print(f"Missing values (total): {int(df.isna().sum().sum())}")
    print("Class distribution:")
    print(df[target].value_counts())

    # 1) Class balance
    fig, ax = plt.subplots(figsize=(5, 4))
    df[target].value_counts().plot(kind="bar", color="#4c72b0", ax=ax)
    ax.set_title("Class Distribution")
    ax.set_xlabel(target)
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=120)
    plt.close(fig)

    # 2) Correlation heatmap (numeric features only)
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "correlation_heatmap.png"), dpi=120)
        plt.close(fig)

    # 3) Distributions of the highest-variance features
    if len(numeric_cols) >= 1:
        top = df[numeric_cols].var().sort_values(ascending=False).head(6).index
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for ax, col in zip(axes.ravel(), top):
            sns.histplot(df[col], kde=True, ax=ax, color="#55a868")
            ax.set_title(col)
        fig.suptitle("Distributions of Top-Variance Features")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "feature_distributions.png"), dpi=120)
        plt.close(fig)

    print(f"Saved EDA plots -> {RESULTS_DIR}")


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """StandardScaler for numeric columns, OneHotEncoder for categoricals."""
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if numeric:
        transformers.append(("num", StandardScaler(), numeric))
    if categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def main() -> None:
    if not os.path.exists(DATA_CSV):
        raise SystemExit(
            f"Dataset not found at {DATA_CSV}. Run `python download_data.py` first."
        )

    df = pd.read_csv(DATA_CSV)
    if TARGET_COLUMN not in df.columns:
        raise SystemExit(
            f"Target column '{TARGET_COLUMN}' not found. Columns: {list(df.columns)}"
        )

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(str)
    classes = sorted(y.unique().tolist())

    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features, classes={classes}")

    run_eda(df, TARGET_COLUMN)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Persist the hold-out test split for the Streamlit app / submission.
    test_out = X_test.copy()
    test_out[TARGET_COLUMN] = y_test.values
    test_out.to_csv(TEST_CSV, index=False)
    print(f"Saved test data -> {TEST_CSV} ({test_out.shape[0]} rows)")

    preprocessor = build_preprocessor(X)
    rows = []

    for name, (filename, estimator) in build_models().items():
        pipe = Pipeline(
            steps=[("preprocess", preprocessor), ("classifier", estimator)]
        )
        pipe.fit(X_train, y_train)

        # Save in both formats: joblib (recommended for sklearn) and pickle.
        joblib.dump(pipe, os.path.join(HERE, filename))
        with open(os.path.join(HERE, filename.replace(".joblib", ".pkl")), "wb") as f:
            pickle.dump(pipe, f)

        metrics = evaluate_model(pipe, X_test, y_test, classes)
        metrics["ML Model Name"] = name
        rows.append(metrics)

        print(
            f"{name:28s} "
            + "  ".join(f"{k}={metrics[k]:.3f}" for k in
                        ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"])
        )

    metrics_df = pd.DataFrame(rows)[
        ["ML Model Name", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    ]
    metrics_df.to_csv(METRICS_CSV, index=False)
    print(f"Saved metrics table -> {METRICS_CSV}")

    metadata = {
        "target_column": TARGET_COLUMN,
        "feature_columns": X.columns.tolist(),
        "classes": classes,
        "is_binary": len(classes) == 2,
        "models": {name: fname for name, (fname, _) in build_models().items()},
    }
    with open(METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata -> {METADATA_JSON}")


if __name__ == "__main__":
    main()

"""
app.py
------
Interactive Streamlit front-end for Machine Learning Assignment - 2.

Features (all required by the assignment):
  a. Dataset upload option (CSV)            -> sidebar file uploader
  b. Model selection dropdown               -> choose one model or compare all
  c. Display of evaluation metrics          -> six-metric table
  d. Confusion matrix / classification report

The app loads the pre-trained sklearn pipelines saved by model/train.py. It does
NOT retrain on the cloud; it only scores the uploaded (or bundled) test data.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
sys.path.append(MODEL_DIR)  # so metrics_utils can be imported

from metrics_utils import evaluate_model  # noqa: E402

st.set_page_config(page_title="ML Assignment 2 – Classifier Explorer", layout="wide")


# --------------------------------------------------------------------------- #
# Loaders (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    with open(os.path.join(MODEL_DIR, "metadata.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_models(model_files: dict) -> dict:
    models = {}
    for name, filename in model_files.items():
        path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


@st.cache_data(show_spinner=False)
def load_default_test_data() -> pd.DataFrame | None:
    path = os.path.join(HERE, "test_data.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def get_metrics_frame(models, X, y, classes) -> pd.DataFrame:
    rows = []
    for name, pipe in models.items():
        m = evaluate_model(pipe, X, y, classes)
        m["ML Model Name"] = name
        rows.append(m)
    cols = ["ML Model Name", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    return pd.DataFrame(rows)[cols]


def plot_confusion(pipe, X, y, classes):
    y_pred = pipe.predict(X)
    cm = confusion_matrix(y, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    return fig, y_pred


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
st.title("Machine Learning Assignment 2 — Classification Model Explorer")
st.caption(
    "Upload test data, pick a model, and view Accuracy, AUC, Precision, Recall, "
    "F1 and MCC along with the confusion matrix and classification report."
)

try:
    meta = load_metadata()
except FileNotFoundError:
    st.error(
        "model/metadata.json not found. Run `python model/train.py` before "
        "launching the app."
    )
    st.stop()

target_col = meta["target_column"]
classes = meta["classes"]
models = load_models(meta["models"])

if not models:
    st.error("No trained models found in model/. Run `python model/train.py` first.")
    st.stop()

# ---- Sidebar controls ----
st.sidebar.header("Controls")
uploaded = st.sidebar.file_uploader("Upload test data (CSV)", type=["csv"])

model_choice = st.sidebar.selectbox(
    "Select model", ["All models (comparison)"] + list(models.keys())
)

# ---- Load data ----
if uploaded is not None:
    data = pd.read_csv(uploaded)
    st.success(f"Loaded uploaded file: {data.shape[0]} rows x {data.shape[1]} cols")
else:
    data = load_default_test_data()
    if data is None:
        st.warning("Upload a CSV to begin (no bundled test_data.csv found).")
        st.stop()
    st.info("Using bundled test_data.csv. Upload your own CSV from the sidebar to override.")

if target_col not in data.columns:
    st.error(
        f"Uploaded CSV must contain the target column '{target_col}'. "
        f"Found columns: {list(data.columns)}"
    )
    st.stop()

with st.expander("Preview data", expanded=False):
    st.dataframe(data.head(20), use_container_width=True)

X = data.drop(columns=[target_col])
y = data[target_col].astype(str)

st.divider()

# ---- Results ----
if model_choice == "All models (comparison)":
    st.subheader("Evaluation metrics — all models")
    metrics_df = get_metrics_frame(models, X, y, classes)
    st.dataframe(
        metrics_df.style.format(
            {c: "{:.3f}" for c in ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]}
        ).highlight_max(
            subset=["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"], color="#b7e4c7"
        ),
        use_container_width=True,
    )

    best = metrics_df.loc[metrics_df["F1"].idxmax(), "ML Model Name"]
    st.success(f"Best model by F1 on this data: **{best}**")

    st.subheader("Confusion matrix per model")
    cols = st.columns(min(3, len(models)))
    for i, (name, pipe) in enumerate(models.items()):
        with cols[i % len(cols)]:
            st.markdown(f"**{name}**")
            fig, _ = plot_confusion(pipe, X, y, classes)
            st.pyplot(fig)
            plt.close(fig)
else:
    pipe = models[model_choice]
    st.subheader(f"Evaluation metrics — {model_choice}")

    metrics = evaluate_model(pipe, X, y, classes)
    mcols = st.columns(6)
    for col, key in zip(mcols, ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]):
        value = metrics[key]
        col.metric(key, "n/a" if value != value else f"{value:.3f}")  # NaN check

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion Matrix**")
        fig, y_pred = plot_confusion(pipe, X, y, classes)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Classification Report**")
        report = classification_report(
            y, y_pred, labels=classes, zero_division=0, output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.divider()
st.caption(
    f"Target column: `{target_col}`  |  Classes: {', '.join(classes)}  |  "
    f"Models loaded: {len(models)}"
)

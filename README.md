# Machine Learning Assignment 2 — Multi-Model Classification with Streamlit

> BITS Pilani WILP · M.Tech (AIML/DSE) · Machine Learning · Assignment 2 (15 Marks)

An end-to-end classification project that trains **five** machine-learning models
on a public dataset, evaluates each with **six** metrics, and serves an
**interactive Streamlit web app** for exploring the results. The app is deployed
free on **Streamlit Community Cloud**.

---

## a. Problem Statement

Given a set of numerical molecular descriptors for chemical compounds, predict
whether a compound is **ready biodegradable (RB)** or **not ready biodegradable
(NRB)**. This is a **binary classification** problem. Accurate biodegradability
prediction helps chemists and environmental scientists screen compounds early,
reducing the need for expensive and time-consuming laboratory tests.

The goal of this assignment is to implement and compare multiple classification
algorithms on the same dataset, quantify their performance with standard metrics,
and expose the trained models through a usable web interface.

## b. Dataset Description  *(1 mark)*

| Property | Value |
|---|---|
| Name | **QSAR Biodegradation** |
| Source | UCI Machine Learning Repository / OpenML (`data_id = 1494`) |
| URL | https://archive.ics.uci.edu/dataset/254/qsar+biodegradation |
| Task | Binary classification |
| Instances | **1055**  *(≥ 500 required)* |
| Features | **41** numeric molecular descriptors  *(≥ 12 required)* |
| Target | `target` → `RB` (ready biodegradable) / `NRB` (not ready biodegradable) |
| Class balance | ≈ 356 RB / 699 NRB |

The 41 features are QSAR (Quantitative Structure–Activity Relationship)
descriptors such as `SpMax_L`, `NssssC`, `nHM`, `F01[N-N]`, `nCb-`, `C%`, etc.
All features are numeric, so preprocessing is limited to standardisation
(`StandardScaler`); the pipeline also supports one-hot encoding if categorical
columns are present in a different dataset.

> The full dataset is created by `python download_data.py` (writes
> `data/dataset.csv`). The hold-out test split used for evaluation and shipped
> with the app is `test_data.csv`.

### Exploratory Data Analysis (EDA)

`model/train.py` (and `model/train.ipynb`) run a short EDA pass and save the
following plots into `results/`:

| Plot | What it shows |
|---|---|
| `class_distribution.png` | Balance of `RB` vs `NRB` (mild imbalance, ~34% / 66%). |
| `correlation_heatmap.png` | Correlation among the 41 numeric descriptors — several descriptor groups are correlated, which is why tree ensembles do well and Naive Bayes (independence assumption) struggles. |
| `feature_distributions.png` | Distributions of the highest-variance descriptors (many are right-skewed), motivating standardisation. |

There are **no missing values**, so no imputation is required.

## c. GitHub Repository Link  *(1 mark)*

> **Repository:** `https://github.com/<your-username>/ml-assignment-2`
> *(replace with your actual public repository URL)*

Repository structure:

```
ml-assignment-2/
├── app.py                 # Streamlit front-end (dataset upload, model dropdown, metrics, confusion matrix)
├── requirements.txt       # Pinned dependencies for reproducible deployment
├── README.md              # This file
├── test_data.csv          # Hold-out test data used by the app
├── download_data.py       # Fetches the dataset from OpenML -> data/dataset.csv
├── data/
│   └── dataset.csv        # Full dataset (created by download_data.py)
├── results/               # EDA plots (created by model/train.py or the notebook)
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   └── feature_distributions.png
└── model/
    ├── train.py           # Trains all 5 models, runs EDA, evaluates, saves artifacts
    ├── train.ipynb        # Notebook version (Colab / BITS VM friendly)
    ├── metrics_utils.py    # Shared metric computation (used by train.py and app.py)
    ├── metadata.json      # Feature names, target, class labels, model file map
    ├── metrics.csv        # Comparison table of all six metrics per model
    ├── logistic_regression.joblib / .pkl
    ├── decision_tree.joblib / .pkl
    ├── knn.joblib / .pkl
    ├── naive_bayes.joblib / .pkl
    └── random_forest.joblib / .pkl
```

## d. Models Used  *(5 marks)*

Five classification models are trained on the **same** dataset using identical
train/test splits (`test_size=0.2`, `stratify=y`, `random_state=42`). Each model
is wrapped in an sklearn `Pipeline` with preprocessing so that scoring on new
uploads is consistent.

1. **Logistic Regression**
2. **Decision Tree Classifier**
3. **K-Nearest Neighbour Classifier** (`k = 7`)
4. **Naive Bayes** (GaussianNB)
5. **Random Forest** (Ensemble, 300 trees)

For every model the following six metrics are computed on the test split:
**Accuracy, AUC, Precision, Recall, F1, MCC**.

### Comparison Table

> These are the **actual measured values** from `model/metrics.csv`
> (80/20 stratified split, `random_state=42`). Re-run `python model/train.py`
> to reproduce them.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.853 | 0.905 | 0.876 | **0.907** | 0.891 | 0.666 |
| Decision Tree | 0.796 | 0.787 | 0.870 | 0.814 | 0.841 | 0.560 |
| kNN | 0.829 | 0.883 | 0.871 | 0.871 | 0.871 | 0.618 |
| Naive Bayes | 0.635 | 0.861 | **0.920** | 0.493 | 0.642 | 0.403 |
| Random Forest (Ensemble) | **0.858** | **0.910** | 0.882 | **0.907** | **0.894** | **0.678** |

### Observations  *(3 marks)*

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong, well-balanced baseline. Benefits from feature scaling; high AUC shows good class separability on these linearly-informative descriptors. |
| Decision Tree | Lowest AUC and F1 of the strong models — a single tree overfits the training data and generalises less well without pruning/ensembling. |
| kNN | Competitive after scaling; distance-based decisions work reasonably on 41 numeric descriptors but are sensitive to `k` and dimensionality. |
| Naive Bayes | Highest precision but very low recall (misses many positives) — its feature-independence assumption is violated by the correlated QSAR descriptors, so it is conservative and under-predicts the positive class, giving the weakest F1 and MCC. |
| Random Forest (Ensemble) | **Best overall** — highest Accuracy, AUC, F1 and MCC. Bagging many de-correlated trees reduces variance and handles non-linear feature interactions well. |
| **Overall Winner** | **Random Forest (Ensemble)** — best F1 and MCC, making it the most reliable choice for this dataset. |

---

## How to Run Locally

```bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset (creates data/dataset.csv)
python download_data.py

# 4. Train all models + run EDA
#    (creates model/*.joblib + *.pkl, metadata.json, metrics.csv,
#     test_data.csv, and results/*.png)
python model/train.py
#    ...or run the notebook instead: model/train.ipynb

# 5. Launch the app
streamlit run app.py
```

## Streamlit App Features

The deployed app (`app.py`) implements every required feature:

- **a. Dataset upload (CSV)** — upload your `test_data.csv` from the sidebar; the
  bundled test data is used by default.
- **b. Model selection dropdown** — choose a single model or *All models
  (comparison)*.
- **c. Evaluation metrics** — Accuracy, AUC, Precision, Recall, F1 and MCC shown
  as metric cards and a comparison table.
- **d. Confusion matrix / classification report** — rendered per selected model
  (and per model in comparison mode).

## Live Streamlit App Link

> **Live app:** `https://<your-app-name>.streamlit.app`
> *(replace with your actual deployed Streamlit Community Cloud URL)*

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. Go to <https://streamlit.io/cloud> and sign in with GitHub.
3. Click **New App** → select this repository → branch `main` → main file `app.py`.
4. Click **Deploy**. Streamlit installs from `requirements.txt` automatically.

## Notes

- **Reproducibility:** all splits use `random_state=42`.
- **Model serialisation:** each pipeline is saved as both `.joblib` (recommended
  for sklearn objects, per the assignment) and `.pkl`. The app loads the
  `.joblib` files.
- **Model/version match:** the saved model files must be trained with the same
  library versions listed in `requirements.txt` (Streamlit Cloud installs
  exactly these), otherwise unpickling may warn or fail. Re-run
  `python model/train.py` inside a fresh venv created from `requirements.txt`.
- **Number of models:** the assignment text says "6 ML models" but lists **five**
  (Logistic Regression, Decision Tree, kNN, Naive Bayes, Random Forest). This has
  been confirmed as a typo — **five models** are implemented as listed.

## Running / capturing on the BITS Virtual Lab (1 mark)

The BITS VM is **Rocky Linux 9.5 (AWS)**. Some ML libraries are not preinstalled.

```bash
# In the VM terminal
sudo dnf install -y git            # if git is missing
git clone https://github.com/<your-username>/ml-assignment-2.git
cd ml-assignment-2
pip install -r requirements.txt
python download_data.py
python model/train.py              # shows live training logs + metrics table
streamlit run app.py              # opens the interactive app
hostname                          # prints Cloud@<your-BITS-ID> — keep this visible
```

For the screenshot: split the screen with the **terminal (showing `hostname` /
training logs)** on one side and the **running Streamlit app** on the other, so
your BITS ID is visible as proof of execution.

## Final Submission Checklist (single PDF, e.g. `BITSID_ML_Assignment2.pdf`)

1. ☐ GitHub repository link (public; real commit history)
2. ☐ Live Streamlit Community Cloud app link (opens interactive frontend)
3. ☐ BITS Virtual Lab execution screenshot (BITS ID visible)
4. ☐ This README content (problem, dataset, models, comparison table + observations)
5. ☐ Comparison table filled with actual numbers from `model/metrics.csv`

"""
download_data.py
-----------------
Fetches the classification dataset used for this assignment from OpenML and
writes it to data/dataset.csv.

Dataset: QSAR biodegradation (UCI / OpenML id 1494)
  - 1055 instances  (>= 500 required)
  - 41 numeric molecular-descriptor features  (>= 12 required)
  - Binary target: RB (ready biodegradable) vs NRB (not ready biodegradable)

Run this ONCE before training:
    python download_data.py

If you prefer a different dataset, just drop your own data/dataset.csv with a
column named `target` (or edit TARGET_COLUMN in train.py) and skip this script.
"""

import os

import pandas as pd
from sklearn.datasets import fetch_openml

DATA_DIR = "data"
OUT_CSV = os.path.join(DATA_DIR, "dataset.csv")

# OpenML data_id keeps the download deterministic (no version ambiguity).
OPENML_DATA_ID = 1494  # qsar-biodeg


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Downloading OpenML dataset id={OPENML_DATA_ID} ...")
    bunch = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True)

    X = bunch.data.copy()
    y_raw = bunch.target.astype(str)

    # Give the target readable class labels (fall back to the raw value if a
    # code is unexpected). The raw OpenML codes are "1" (RB) and "2" (NRB).
    mapping = {"1": "RB", "2": "NRB"}
    y = y_raw.map(lambda v: mapping.get(v, v))

    df = X.copy()
    df["target"] = y.values

    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {df.shape[0]} rows x {df.shape[1] - 1} features -> {OUT_CSV}")
    print("Class distribution:")
    print(df["target"].value_counts())


if __name__ == "__main__":
    main()

"""Data loading and preprocessing for NASA MDP (PROMISE) software-defect datasets."""
import base64
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from scipy.io import arff

DATASETS = ["CM1", "JM1", "KC1", "PC1"]
# GitHub raw CDN is often blocked in China, so fetch via the GitHub contents API (base64).
API_URL = "https://api.github.com/repos/klainfo/NASADefectDataset/contents/OriginalData/MDP"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def download_dataset(name, data_dir=DATA_DIR):
    """Download an ARFF dataset if not already present; return the local path."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{name}.arff")
    if not os.path.exists(path):
        url = f"{API_URL}/{name}.arff"
        print(f"  downloading {name} (via GitHub API) ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        with open(path, "wb") as f:
            f.write(base64.b64decode(meta["content"]))
    return path


def load_arff(path):
    """Load an ARFF file into a pandas DataFrame (decoding byte strings)."""
    data, _meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.decode("utf-8")
    return df


def _target_column(df):
    for c in df.columns:
        if str(c).lower().strip() in {"defects", "defective", "bug", "label", "class"}:
            return c
    return df.columns[-1]


def _to_binary(series):
    pos = {"true", "yes", "y", "1", "t", "1.0", "defective", "buggy", "positive"}
    neg = {"false", "no", "n", "0", "f", "0.0", "non-defective", "clean", "negative"}

    def map_val(v):
        s = str(v).strip().lower()
        return 1 if s in pos else (0 if s in neg else np.nan)

    return series.map(map_val)


def load_dataset(name, data_dir=DATA_DIR):
    """Download + load one dataset; return (X, y) with numeric features."""
    path = download_dataset(name, data_dir)
    df = load_arff(path)
    target = _target_column(df)
    y = _to_binary(df[target])
    X = df.drop(columns=[target])
    X = X.apply(pd.to_numeric, errors="coerce")
    mask = y.notna()
    X, y = X[mask], y[mask].astype(int)
    X = X.loc[:, X.nunique() > 1]          # drop constant columns
    X = X.fillna(X.median())               # median-impute any remaining NaNs
    return X, y

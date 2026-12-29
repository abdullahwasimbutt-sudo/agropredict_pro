"""Load the data, split it, and hide values to imitate an incomplete soil test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FEATURES, RAW_CSV, RENAME, SEED, TARGET, TEST_SIZE


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV).rename(columns=RENAME)
    df[TARGET] = df[TARGET].str.strip().str.lower()
    return df[FEATURES + [TARGET]].dropna().drop_duplicates().reset_index(drop=True)


def split(df: pd.DataFrame):
    """Stratified split: every crop keeps exactly 80 training and 20 test rows."""
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)


def hide_values(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Return a copy of X where every row has k randomly chosen values replaced by NaN."""
    X = X.copy()
    if k:
        rng = np.random.default_rng(seed)
        order = rng.random(X.shape).argsort(axis=1)     # a random column order for each row
        np.put_along_axis(X, order[:, :k], np.nan, axis=1)
    return X

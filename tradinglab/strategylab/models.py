"""Small data-trained models (numpy only): one-hot context encoding, ridge regression, L2 logistic regression.
These are the 'AI filter' of account C and the context model of account D in back-tests. They are trained only on
trades that closed before the test period starts (walk-forward)."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


class OneHot:
    def __init__(self, cols: Sequence[str]):
        self.cols = list(cols)
        self.levels: Dict[str, List] = {}

    def fit(self, df):
        for c in self.cols:
            self.levels[c] = sorted(df[c].astype(str).unique().tolist())
        return self

    def transform(self, df) -> np.ndarray:
        parts = [np.ones((len(df), 1))]
        for c in self.cols:
            import pandas as pd  # research jobs only
            lv = self.levels[c]
            codes = pd.Categorical(df[c].astype(str), categories=lv).codes
            m = np.zeros((len(df), len(lv)))
            ok = codes >= 0
            m[np.where(ok)[0], codes[ok]] = 1.0
            parts.append(m)
        return np.hstack(parts)


def ridge(X: np.ndarray, y: np.ndarray, lam: float = 50.0) -> np.ndarray:
    k = X.shape[1]
    reg = lam * np.eye(k)
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def logistic(X: np.ndarray, y: np.ndarray, lam: float = 10.0, iters: int = 25) -> np.ndarray:
    w = np.zeros(X.shape[1])
    reg = lam * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + reg @ w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + reg
        w -= np.linalg.solve(Hm, g)
    return w


def auc(score: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))

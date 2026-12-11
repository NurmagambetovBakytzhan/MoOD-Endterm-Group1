"""Simulated data degradation of the feature values (labels are never touched).

missing: each cell becomes NaN with probability `rate` (the models later fill NaN with the
         TRAINING mean of that feature, so nothing is learned from val/test).
noise:   each cell, with probability `rate`, gets Gaussian noise with std = NOISE_SCALE x the
         training std of that feature.

Every call takes an explicit seed, so the same batch gets the same damage for every policy
(static model, new model alone, controller): the comparison is on identical batches.
"""
import numpy as np

from config import NOISE_SCALE


def degrade(X: np.ndarray, kind: str, rate: float, seed: int, train_std: np.ndarray) -> np.ndarray:
    """Return a damaged copy of X. kind in {'clean', 'missing', 'noise'}."""
    X = X.astype(np.float32, copy=True)
    if kind == "clean" or rate == 0:
        return X
    rng = np.random.default_rng(seed)
    mask = rng.random(X.shape) < rate
    if kind == "missing":
        X[mask] = np.nan
    elif kind == "noise":
        noise = rng.standard_normal(X.shape).astype(np.float32) * (NOISE_SCALE * train_std)
        X[mask] += noise[mask]
    else:
        raise ValueError(kind)
    return X


def seed_for(tag: str, kind: str, rate: float, batch: int = 0, base: int = 42) -> int:
    """Deterministic seed per (data part, kind, rate, batch) - documented, reproducible."""
    parts = {"valA": 1, "valB": 2, "test": 3, "replay": 4}
    kinds = {"clean": 0, "missing": 1, "noise": 2}
    return base * 1_000_000 + parts[tag] * 100_000 + kinds[kind] * 10_000 + \
        int(round(rate * 100)) * 100 + batch

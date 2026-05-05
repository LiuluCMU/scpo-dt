from __future__ import annotations

import numpy as np


def cohens_d(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    s_a = a.std(ddof=1)
    s_b = b.std(ddof=1)
    pooled = np.sqrt(((len(a) - 1) * s_a ** 2 + (len(b) - 1) * s_b ** 2) / max(len(a) + len(b) - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def cohens_d_paired(diff: np.ndarray | list[float]) -> float:
    diff = np.asarray(diff, dtype=np.float64)
    sd = diff.std(ddof=1)
    if sd < 1e-12:
        return 0.0
    return float(diff.mean() / sd)


def label(d: float) -> str:
    a = abs(d)
    if a >= 0.8:
        return "large"
    if a >= 0.5:
        return "medium"
    if a >= 0.2:
        return "small"
    return "negligible"

from __future__ import annotations

import numpy as np


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(arr)
    sorted_p = arr[order]
    m = len(sorted_p)
    decisions = np.zeros(m, dtype=bool)
    for rank, p in enumerate(sorted_p):
        threshold = alpha / (m - rank)
        if p < threshold:
            decisions[rank] = True
        else:
            break
    out = np.zeros(m, dtype=bool)
    out[order] = decisions
    return out.tolist()


def benjamini_hochberg(p_values: list[float], q: float = 0.05) -> list[bool]:
    arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(arr)
    sorted_p = arr[order]
    m = len(sorted_p)
    crit = (np.arange(1, m + 1) / m) * q
    leq = sorted_p <= crit
    if not leq.any():
        return [False] * m
    k = np.where(leq)[0].max()
    decisions = np.zeros(m, dtype=bool)
    decisions[: k + 1] = True
    out = np.zeros(m, dtype=bool)
    out[order] = decisions
    return out.tolist()

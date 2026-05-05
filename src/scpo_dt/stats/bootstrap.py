from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm


def _resample(data: np.ndarray, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    n = len(data)
    indices = rng.integers(0, n, size=(n_resamples, n))
    return data[indices]


def bca_bootstrap_ci(
    data: np.ndarray | list[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float]:
    arr = np.asarray(data, dtype=np.float64)
    if arr.size < 2:
        raise ValueError("bca_bootstrap_ci requires at least 2 samples")
    rng = np.random.default_rng(seed)
    boot_samples = _resample(arr, n_resamples, rng)
    boot_stats = np.apply_along_axis(statistic, 1, boot_samples)
    point = float(statistic(arr))

    proportion = float(np.mean(boot_stats < point))
    proportion = float(np.clip(proportion, 1e-9, 1.0 - 1e-9))
    z0 = float(norm.ppf(proportion))
    jacks = np.array([statistic(np.delete(arr, i)) for i in range(arr.shape[0])])
    jack_mean = jacks.mean()
    num = ((jack_mean - jacks) ** 3).sum()
    den = 6.0 * (((jack_mean - jacks) ** 2).sum()) ** 1.5
    accel = num / den if den > 1e-12 else 0.0

    alpha = (1.0 - confidence) / 2.0
    z_lo = float(norm.ppf(alpha))
    z_hi = float(norm.ppf(1.0 - alpha))
    p_lo = float(norm.cdf(z0 + (z0 + z_lo) / max(1.0 - accel * (z0 + z_lo), 1e-9)))
    p_hi = float(norm.cdf(z0 + (z0 + z_hi) / max(1.0 - accel * (z0 + z_hi), 1e-9)))

    lo = float(np.quantile(boot_stats, p_lo))
    hi = float(np.quantile(boot_stats, p_hi))
    return lo, point, hi


def bootstrap_difference(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    n_resamples: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    diffs = np.zeros(n_resamples)
    for i in range(n_resamples):
        ai = rng.integers(0, len(a), size=len(a))
        bi = rng.integers(0, len(b), size=len(b))
        diffs[i] = a[ai].mean() - b[bi].mean()
    point = float(a.mean() - b.mean())
    lo = float(np.quantile(diffs, 0.025))
    hi = float(np.quantile(diffs, 0.975))
    p = float(np.mean(diffs <= 0.0)) * 2.0
    return point, lo, hi, p

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor


@dataclass
class BaselineSpec:
    name: str
    family: str
    extra: dict = field(default_factory=dict)


@dataclass
class BaselineFit:
    predictions: Tensor
    intervals_lower: Tensor
    intervals_upper: Tensor
    metrics: dict
    seed: int


@runtime_checkable
class BaselineProtocol(Protocol):
    spec: BaselineSpec
    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit: ...


def baseline_metric_block(predictions: Tensor, targets: Tensor, intervals_lower: Tensor, intervals_upper: Tensor, runtime_s: float) -> dict:
    err = predictions - targets
    rmse = float(torch.sqrt((err ** 2).mean()))
    mae = float(err.abs().mean())
    var_targets = float(((targets - targets.mean()) ** 2).mean()) + 1e-8
    r2 = 1.0 - float((err ** 2).mean()) / var_targets
    inside = ((targets >= intervals_lower) & (targets <= intervals_upper)).float().mean()
    width = (intervals_upper - intervals_lower).abs().mean()
    return {
        "rmse_pct": rmse,
        "mae_pct": mae,
        "r2": float(r2),
        "coverage_pct": float(inside) * 100.0,
        "width_pct": float(width),
        "time_s": float(runtime_s),
    }


def conformal_split(train_features: Tensor, train_targets: Tensor, fraction: float = 0.3, seed: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n = train_features.shape[0]
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=rng)
    cal_size = max(int(n * fraction), max(2, n // 5))
    cal_size = min(cal_size, n - 2)
    cal_idx = perm[:cal_size]
    fit_idx = perm[cal_size:]
    return train_features[fit_idx], train_targets[fit_idx], train_features[cal_idx], train_targets[cal_idx]


def conformal_radius(cal_predictions: Tensor, cal_targets: Tensor, alpha: float = 0.1) -> Tensor:
    residuals = (cal_predictions - cal_targets).abs().flatten()
    if residuals.numel() == 0:
        return torch.tensor(0.0)
    return torch.quantile(residuals, min(1.0 - alpha, 1.0 - 1.0 / max(residuals.numel(), 1)))


def fit_and_predict(name: str, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
    from scpo_dt.baselines import get_baseline

    baseline = get_baseline(name)
    return baseline.fit_and_predict(train_features, train_targets, test_features, test_targets, seed)


@dataclass
class TargetScaler:
    mean: Tensor
    std: Tensor

    def encode(self, y: Tensor) -> Tensor:
        return (y - self.mean) / self.std

    def decode(self, y: Tensor) -> Tensor:
        return y * self.std + self.mean


def fit_target_scaler(targets: Tensor) -> TargetScaler:
    mean = targets.mean(dim=0, keepdim=True)
    std = targets.std(dim=0, keepdim=True).clamp(min=1e-3)
    return TargetScaler(mean=mean, std=std)

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from scpo_dt import load_config


@dataclass
class ConformalIntervals:
    lower: Tensor
    upper: Tensor
    width: Tensor


class PhysicsRegimeConformal:
    def __init__(self, alpha: float | None = None, weight_data: float | None = None, weight_physics: float | None = None, gamma_physics_gain: float | None = None) -> None:
        cfg = load_config("inference")["conformal"]
        self.alpha = float(alpha if alpha is not None else cfg["alpha"])
        self.weight_data = float(weight_data if weight_data is not None else cfg["weight_data"])
        self.weight_physics = float(weight_physics if weight_physics is not None else cfg["weight_physics"])
        self.gamma_physics_gain = float(gamma_physics_gain if gamma_physics_gain is not None else cfg["gamma_physics_gain"])
        self.threshold_: Tensor | None = None

    def _physics_weight(self, beta: Tensor) -> Tensor:
        return self.weight_physics * (1.0 + self.gamma_physics_gain * beta)

    def fit(self, predictions: Tensor, targets: Tensor, physics_residual: Tensor, beta: Tensor) -> None:
        nonconformity = self.weight_data * (predictions - targets).abs() + self._physics_weight(beta) * physics_residual.abs()
        flat = nonconformity.flatten()
        n = flat.numel()
        q_level = min(1.0 - self.alpha + 1.0 / max(n, 1), 1.0)
        self.threshold_ = torch.quantile(flat, q_level)

    def predict(self, predictions: Tensor, physics_residual: Tensor, beta: Tensor) -> ConformalIntervals:
        if self.threshold_ is None:
            raise RuntimeError("Conformal predictor not fit; call .fit(...) first")
        radius = self.threshold_ + self._physics_weight(beta) * physics_residual.abs()
        radius = radius.expand_as(predictions) if radius.dim() < predictions.dim() else radius
        lower = predictions - radius
        upper = predictions + radius
        width = upper - lower
        return ConformalIntervals(lower=lower, upper=upper, width=width)


def empirical_coverage(intervals: ConformalIntervals, targets: Tensor) -> float:
    inside = ((targets >= intervals.lower) & (targets <= intervals.upper)).float()
    return float(inside.mean())

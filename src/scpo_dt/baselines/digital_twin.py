from __future__ import annotations

import time

import torch
from torch import Tensor, nn

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split, fit_target_scaler


class _DigitalTwinSurrogate(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 64) -> None:
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(feature_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.decode = nn.Linear(hidden, horizon)

    def forward(self, x: Tensor) -> Tensor:
        h = self.encode(x)
        return self.decode(h)


class _Ensemble(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, members: int = 5, hidden: int = 64) -> None:
        super().__init__()
        self.models = nn.ModuleList([_DigitalTwinSurrogate(feature_dim, horizon, hidden) for _ in range(members)])

    def forward(self, x: Tensor) -> Tensor:
        outs = torch.stack([m(x) for m in self.models], dim=0)
        return outs.mean(dim=0)

    def member_predictions(self, x: Tensor) -> Tensor:
        return torch.stack([m(x) for m in self.models], dim=0)


class _DTRunner:
    def __init__(self, spec: BaselineSpec, factory, epochs: int = 120) -> None:
        self.spec = spec
        self._factory = factory
        self._epochs = epochs

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        start = time.time()
        torch.manual_seed(seed)
        scaler = fit_target_scaler(train_targets)
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        scaled = scaler.encode(fit_y)
        model = self._factory(train_features.shape[-1], train_targets.shape[-1])
        optim = torch.optim.Adam(model.parameters(), lr=2e-3)
        for _ in range(self._epochs):
            optim.zero_grad()
            pred = model(fit_x)
            loss = ((pred - scaled) ** 2).mean()
            loss.backward()
            optim.step()
        with torch.no_grad():
            cal_pred = scaler.decode(model(cal_x))
            test_pred = scaler.decode(model(test_features))
        radius = conformal_radius(cal_pred, cal_y, alpha=0.1)
        lower = test_pred - radius
        upper = test_pred + radius
        metrics = baseline_metric_block(test_pred, test_targets, lower, upper, time.time() - start)
        return BaselineFit(predictions=test_pred, intervals_lower=lower, intervals_upper=upper, metrics=metrics, seed=seed)


register("baseline", "data_driven_dt")(lambda: _DTRunner(BaselineSpec("data_driven_dt", "DT"), lambda f, h: _DigitalTwinSurrogate(f, h, hidden=96)))
register("baseline", "piml_dt_prostate")(lambda: _DTRunner(BaselineSpec("piml_dt_prostate", "DT"), lambda f, h: _DigitalTwinSurrogate(f, h, hidden=128)))
register("baseline", "ensemble_dt")(lambda: _DTRunner(BaselineSpec("ensemble_dt", "DT"), lambda f, h: _Ensemble(f, h, members=5, hidden=64)))

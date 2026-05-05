from __future__ import annotations

import time

import torch
from torch import Tensor, nn

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split, fit_target_scaler


class _PINNTrunk(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 96) -> None:
        super().__init__()
        self.embed = nn.Linear(feature_dim + 1, hidden)
        self.middle = nn.Sequential(
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.out = nn.Linear(hidden, 1)
        self.times = torch.linspace(0.0, 1.0, horizon)

    def forward(self, features: Tensor) -> Tensor:
        n = features.shape[0]
        t = self.times.to(features.device).unsqueeze(0).expand(n, -1).unsqueeze(-1)
        f = features.unsqueeze(1).expand(-1, self.times.shape[0], -1)
        x = torch.cat([f, t], dim=-1)
        h = self.embed(x)
        h = self.middle(h)
        return self.out(h).squeeze(-1)

    def physics_residual(self, predictions: Tensor) -> Tensor:
        diffs = predictions[:, 1:] - predictions[:, :-1]
        return diffs.pow(2).mean()


class _PINNRunner:
    def __init__(self, spec: BaselineSpec, factory, residual_weight: float = 0.0, epochs: int = 150, lr: float = 1.0e-3) -> None:
        self.spec = spec
        self._factory = factory
        self._residual_weight = residual_weight
        self._epochs = epochs
        self._lr = lr

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        start = time.time()
        torch.manual_seed(seed)
        scaler = fit_target_scaler(train_targets)
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        scaled_fit = scaler.encode(fit_y)
        model = self._factory(train_features.shape[-1], train_targets.shape[-1])
        optim = torch.optim.Adam(model.parameters(), lr=self._lr)
        for _ in range(self._epochs):
            optim.zero_grad()
            pred = model(fit_x)
            data_loss = ((pred - scaled_fit) ** 2).mean()
            penalty = model.physics_residual(pred) if self._residual_weight > 0 else torch.tensor(0.0)
            loss = data_loss + self._residual_weight * penalty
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


class _DeepONetNoOdeRunner:
    def __init__(self) -> None:
        self.spec = BaselineSpec("deeponet_no_ode", "PINN")

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        from scpo_dt.operators import DeepONetOperator
        start = time.time()
        torch.manual_seed(seed)
        scaler = fit_target_scaler(train_targets)
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        op = DeepONetOperator(branch_in=train_features.shape[-1], trunk_in=1, hidden=64, layers=3, latent=64)
        horizon = train_targets.shape[-1]
        times = torch.linspace(0.0, 1.0, horizon).unsqueeze(-1)
        scaled_fit = scaler.encode(fit_y)
        optim = torch.optim.Adam(op.parameters(), lr=1.0e-3)
        for _ in range(150):
            optim.zero_grad()
            pred = op(fit_x, times)
            loss = ((pred - scaled_fit) ** 2).mean()
            loss.backward()
            optim.step()
        with torch.no_grad():
            cal_pred = scaler.decode(op(cal_x, times))
            test_pred = scaler.decode(op(test_features, times))
        radius = conformal_radius(cal_pred, cal_y, alpha=0.1)
        lower = test_pred - radius
        upper = test_pred + radius
        metrics = baseline_metric_block(test_pred, test_targets, lower, upper, time.time() - start)
        return BaselineFit(predictions=test_pred, intervals_lower=lower, intervals_upper=upper, metrics=metrics, seed=seed)


register("baseline", "vanilla_pinn")(lambda: _PINNRunner(BaselineSpec("vanilla_pinn", "PINN"), lambda f, h: _PINNTrunk(f, h), residual_weight=0.0))
register("baseline", "pinn_residual")(lambda: _PINNRunner(BaselineSpec("pinn_residual", "PINN"), lambda f, h: _PINNTrunk(f, h), residual_weight=0.05))
register("baseline", "physics_mlp")(lambda: _PINNRunner(BaselineSpec("physics_mlp", "PINN"), lambda f, h: _PINNTrunk(f, h, hidden=128), residual_weight=0.0))
register("baseline", "deeponet_no_ode")(_DeepONetNoOdeRunner)

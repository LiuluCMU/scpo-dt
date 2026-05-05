from __future__ import annotations

import time

import torch
from torch import Tensor, nn

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split, fit_target_scaler
from scpo_dt.kinetics import integrate_states


class _PINNDataModel(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 96) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, horizon),
        )
        self.physics_strength = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(x)


class _NodePhysics(nn.Module):
    def __init__(self, feature_dim: int, horizon: int) -> None:
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(feature_dim, 32), nn.SiLU(), nn.Linear(32, 4))
        self.field = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 4))
        self.decode = nn.Linear(4, 1)
        self.horizon = horizon

    def forward(self, x: Tensor) -> Tensor:
        h0 = self.encode(x)
        times = torch.linspace(0.0, 1.0, self.horizon).to(x.device)
        traj = integrate_states(lambda _t, h: self.field(h), h0, times, method="rk4")
        return self.decode(traj.transpose(0, 1)).squeeze(-1)


class _Uncoupled(nn.Module):
    def __init__(self, feature_dim: int, horizon: int) -> None:
        super().__init__()
        self.left = nn.Sequential(nn.Linear(feature_dim, 64), nn.GELU(), nn.Linear(64, horizon))
        self.right = nn.Sequential(nn.Linear(feature_dim, 64), nn.GELU(), nn.Linear(64, horizon))

    def forward(self, x: Tensor) -> Tensor:
        return 0.5 * (self.left(x) + self.right(x))


class _Monolithic(nn.Module):
    def __init__(self, feature_dim: int, horizon: int) -> None:
        super().__init__()
        body: list[nn.Module] = []
        sizes = [feature_dim, 96, 96, 96, 96, horizon]
        for a, b in zip(sizes[:-1], sizes[1:]):
            body.append(nn.Linear(a, b))
            body.append(nn.GELU())
        body.pop()
        self.net = nn.Sequential(*body)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class _HybridRunner:
    def __init__(self, spec: BaselineSpec, factory, epochs: int = 150) -> None:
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
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)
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


register("baseline", "pinn_data")(lambda: _HybridRunner(BaselineSpec("pinn_data", "Hybrid"), lambda f, h: _PINNDataModel(f, h)))
register("baseline", "node_physics_loss")(lambda: _HybridRunner(BaselineSpec("node_physics_loss", "Hybrid"), lambda f, h: _NodePhysics(f, h)))
register("baseline", "deeponet_lemaire_uncoupled")(lambda: _HybridRunner(BaselineSpec("deeponet_lemaire_uncoupled", "Hybrid"), lambda f, h: _Uncoupled(f, h)))
register("baseline", "pinn_node_monolithic")(lambda: _HybridRunner(BaselineSpec("pinn_node_monolithic", "Hybrid"), lambda f, h: _Monolithic(f, h)))

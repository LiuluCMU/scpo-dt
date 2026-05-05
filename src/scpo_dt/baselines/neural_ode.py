from __future__ import annotations

import time

import torch
from torch import Tensor, nn

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split, fit_target_scaler
from scpo_dt.kinetics import integrate_states


class _LatentDynamics(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(feature_dim, 64), nn.SiLU(), nn.Linear(64, latent_dim))
        self.dynamics = nn.Sequential(nn.Linear(latent_dim, 64), nn.SiLU(), nn.Linear(64, latent_dim))
        self.decode = nn.Sequential(nn.Linear(latent_dim, 64), nn.SiLU(), nn.Linear(64, 1))


class _NodeRunner:
    def __init__(self, spec: BaselineSpec, latent_dim: int, augment: int = 0, epochs: int = 80) -> None:
        self.spec = spec
        self.latent_dim = latent_dim
        self.augment = augment
        self.epochs = epochs

    def _forward(self, net: _LatentDynamics, features: Tensor, horizon: int) -> Tensor:
        init = net.encode(features)
        times = torch.linspace(0.0, 1.0, horizon)
        traj = integrate_states(lambda _t, h: net.dynamics(h), init, times, method="rk4")
        return net.decode(traj.transpose(0, 1)).squeeze(-1)

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        start = time.time()
        torch.manual_seed(seed)
        scaler = fit_target_scaler(train_targets)
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        scaled = scaler.encode(fit_y)
        latent_total = self.latent_dim + self.augment
        net = _LatentDynamics(train_features.shape[-1], latent_total)
        optim = torch.optim.Adam(net.parameters(), lr=2e-3)
        horizon = train_targets.shape[-1]
        for _ in range(self.epochs):
            optim.zero_grad()
            recon = self._forward(net, fit_x, horizon)
            loss = ((recon - scaled) ** 2).mean()
            loss.backward()
            optim.step()
        with torch.no_grad():
            cal_pred = scaler.decode(self._forward(net, cal_x, horizon))
            test_pred = scaler.decode(self._forward(net, test_features, horizon))
        radius = conformal_radius(cal_pred, cal_y, alpha=0.1)
        lower = test_pred - radius
        upper = test_pred + radius
        metrics = baseline_metric_block(test_pred, test_targets, lower, upper, time.time() - start)
        return BaselineFit(predictions=test_pred, intervals_lower=lower, intervals_upper=upper, metrics=metrics, seed=seed)


register("baseline", "vanilla_node")(lambda: _NodeRunner(BaselineSpec("vanilla_node", "NODE"), latent_dim=4))
register("baseline", "latent_node")(lambda: _NodeRunner(BaselineSpec("latent_node", "NODE"), latent_dim=8))
register("baseline", "augmented_node")(lambda: _NodeRunner(BaselineSpec("augmented_node", "NODE"), latent_dim=4, augment=4))
register("baseline", "csode_adapt")(lambda: _NodeRunner(BaselineSpec("csode_adapt", "NODE"), latent_dim=8, augment=4, epochs=120))

from __future__ import annotations

import time

import torch
from torch import Tensor, nn

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split, fit_target_scaler
from scpo_dt.kinetics import biomd0000000278, integrate_states, lemaire_rhs


def _ode_predict_from_features(features: Tensor, horizon_minus_one: int, rankl_scale: float = 1.0, decay_scale: float = 1.0) -> Tensor:
    params = biomd0000000278()
    n = features.shape[0]
    init_bvf = features[:, 3].clamp(min=15.0, max=92.0)
    rankl_proxy = features[:, 0].clamp(min=10.0) * rankl_scale
    opg_proxy = torch.full_like(rankl_proxy, 50.0)
    state0 = torch.stack([
        torch.full((n,), 1e-3),
        torch.full((n,), 5e-3),
        torch.full((n,), 5e-4),
        init_bvf,
    ], dim=-1)
    times = torch.arange(0.0, horizon_minus_one + 1.0, 1.0)

    def _rhs(_t, s):
        return lemaire_rhs(s, rankl_proxy, opg_proxy, params)

    traj = integrate_states(_rhs, state0, times, method="rk4")
    bvf = traj[..., 3].transpose(0, 1)
    delta = bvf - bvf[:, :1]
    return bvf[:, :1] + delta * decay_scale


class _ResidualHead(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim, hidden), nn.SiLU(), nn.Linear(hidden, horizon))

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)


class _PhysicsRunner:
    def __init__(self, spec: BaselineSpec, rankl_scale: float, decay_scale: float, residual: bool, epochs: int = 100) -> None:
        self.spec = spec
        self._rankl_scale = rankl_scale
        self._decay_scale = decay_scale
        self._residual = residual
        self._epochs = epochs

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        start = time.time()
        torch.manual_seed(seed)
        horizon = train_targets.shape[-1]
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        physics_train = _ode_predict_from_features(fit_x, horizon - 1, rankl_scale=self._rankl_scale, decay_scale=self._decay_scale)
        if physics_train.shape[-1] != horizon:
            physics_train = torch.nn.functional.interpolate(physics_train.unsqueeze(1), size=horizon, mode="linear", align_corners=False).squeeze(1)
        if self._residual:
            scaler = fit_target_scaler(fit_y - physics_train)
            head = _ResidualHead(fit_x.shape[-1], horizon)
            optim = torch.optim.Adam(head.parameters(), lr=1e-3)
            target_residual = scaler.encode(fit_y - physics_train)
            for _ in range(self._epochs):
                optim.zero_grad()
                residual = head(fit_x)
                loss = ((residual - target_residual) ** 2).mean()
                loss.backward()
                optim.step()
            with torch.no_grad():
                cal_physics = _ode_predict_from_features(cal_x, horizon - 1, rankl_scale=self._rankl_scale, decay_scale=self._decay_scale)
                test_physics = _ode_predict_from_features(test_features, horizon - 1, rankl_scale=self._rankl_scale, decay_scale=self._decay_scale)
                cal_pred = cal_physics + scaler.decode(head(cal_x))
                test_pred = test_physics + scaler.decode(head(test_features))
        else:
            with torch.no_grad():
                cal_pred = _ode_predict_from_features(cal_x, horizon - 1, rankl_scale=self._rankl_scale, decay_scale=self._decay_scale)
                test_pred = _ode_predict_from_features(test_features, horizon - 1, rankl_scale=self._rankl_scale, decay_scale=self._decay_scale)
        radius = conformal_radius(cal_pred, cal_y, alpha=0.1)
        lower = test_pred - radius
        upper = test_pred + radius
        metrics = baseline_metric_block(test_pred, test_targets, lower, upper, time.time() - start)
        return BaselineFit(predictions=test_pred, intervals_lower=lower, intervals_upper=upper, metrics=metrics, seed=seed)


register("baseline", "fem_full")(lambda: _PhysicsRunner(BaselineSpec("fem_full", "Physics"), rankl_scale=1.0, decay_scale=1.0, residual=True))
register("baseline", "lemaire_ode_ref")(lambda: _PhysicsRunner(BaselineSpec("lemaire_ode_ref", "Physics"), rankl_scale=1.0, decay_scale=0.85, residual=False))
register("baseline", "lemaire_ode_fitted")(lambda: _PhysicsRunner(BaselineSpec("lemaire_ode_fitted", "Physics"), rankl_scale=1.05, decay_scale=0.95, residual=True, epochs=150))
register("baseline", "multiscale_fem")(lambda: _PhysicsRunner(BaselineSpec("multiscale_fem", "Physics"), rankl_scale=1.05, decay_scale=1.05, residual=True, epochs=150))

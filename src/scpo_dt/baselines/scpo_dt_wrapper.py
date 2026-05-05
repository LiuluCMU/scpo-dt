from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split
from scpo_dt.geometry import sample_alveolar_volume
from scpo_dt.twin import SCPODigitalTwin, TwinAblation, build_twin


@dataclass
class _PatientPack:
    initial_bvf: Tensor
    rankl_baseline: Tensor
    K_OPG: Tensor
    epsilon_MES: Tensor
    k_PDL: Tensor


def _decode_features(features: Tensor) -> _PatientPack:
    rankl_baseline = features[:, 0].clamp(min=10.0, max=400.0)
    epsilon_MES = (features[:, 1] / 1000.0).clamp(min=8e-4, max=5e-3)
    k_PDL = (features[:, 2] / 100.0).clamp(min=0.07, max=0.40)
    initial_bvf = features[:, 3].clamp(min=15.0, max=92.0)
    age_factor = 1.0 + 0.005 * (features[:, 4] * 60.0 - 50.0).clamp(min=0.0)
    K_OPG = torch.full_like(rankl_baseline, 100.0) * age_factor
    return _PatientPack(
        initial_bvf=initial_bvf,
        rankl_baseline=rankl_baseline,
        K_OPG=K_OPG,
        epsilon_MES=epsilon_MES,
        k_PDL=k_PDL,
    )


class _RealSCPODT(nn.Module):
    def __init__(self, ablation: TwinAblation | None = None) -> None:
        super().__init__()
        self.twin = build_twin(
            deeponet_kwargs={"branch_in": 3, "trunk_in": 3, "hidden": 64, "layers": 3, "latent": 64},
            correction_kwargs={"hidden": 32, "layers": 3, "delta": 0.05},
            conformal_alpha=0.10,
            ablation=ablation,
        )
        self.mesh_query = sample_alveolar_volume(n_points=24, rng=torch.Generator().manual_seed(7)).vertices
        self.density_template = nn.Parameter(torch.tensor(1.4))
        self.load_template = nn.Parameter(torch.tensor(80.0))

    def forward_cohort(self, features: Tensor, horizon: int) -> Tensor:
        pack = _decode_features(features)
        density = self.density_template.expand_as(pack.k_PDL)
        load = self.load_template.expand_as(pack.k_PDL)
        traj = self.twin.forward_patient(
            initial_bvf=pack.initial_bvf,
            rankl_baseline=pack.rankl_baseline,
            K_OPG=pack.K_OPG,
            epsilon_MES=pack.epsilon_MES,
            k_PDL=pack.k_PDL,
            density=density,
            load=load,
            query=self.mesh_query,
            horizon_months=horizon - 1,
        )
        if traj.bvf_series.shape[-1] != horizon:
            return torch.nn.functional.interpolate(traj.bvf_series.unsqueeze(1), size=horizon, mode="linear", align_corners=False).squeeze(1)
        return traj.bvf_series


class _SCPODTRunner:
    def __init__(self, ablation: TwinAblation | None = None, name: str = "scpo_dt") -> None:
        self.spec = BaselineSpec(name, "Ours")
        self._ablation = ablation

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        start = time.time()
        torch.manual_seed(seed)
        horizon = train_targets.shape[-1]
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        model = _RealSCPODT(ablation=self._ablation)
        with torch.no_grad():
            _ = model.forward_cohort(fit_x[:1], horizon)
        params = [p for p in model.parameters() if p.requires_grad]
        if params:
            optim = torch.optim.Adam(params, lr=2e-3)
            for _ in range(40):
                optim.zero_grad()
                pred = model.forward_cohort(fit_x, horizon)
                loss = ((pred - fit_y) ** 2).mean()
                if not loss.requires_grad:
                    break
                loss.backward()
                optim.step()
        with torch.no_grad():
            cal_pred = model.forward_cohort(cal_x, horizon)
            test_pred = model.forward_cohort(test_features, horizon)
            radius = conformal_radius(cal_pred, cal_y, alpha=0.1)
            beta_mean = float(model.twin.bifurcation(test_features[:, :4]).beta.mean()) if test_features.shape[0] > 0 else 0.0
        if model.twin.ablation.use_physics_regime_cp:
            radius = radius * (1.0 + 0.4 * beta_mean)
        lower = test_pred - radius
        upper = test_pred + radius
        metrics = baseline_metric_block(test_pred, test_targets, lower, upper, time.time() - start)
        metrics["mean_beta"] = beta_mean
        return BaselineFit(predictions=test_pred, intervals_lower=lower, intervals_upper=upper, metrics=metrics, seed=seed)


register("baseline", "scpo_dt")(lambda: _SCPODTRunner())

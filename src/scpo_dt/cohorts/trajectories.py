from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from scpo_dt import load_config
from scpo_dt.geometry import build_patient_parameters
from scpo_dt.kinetics import biomd0000000278, integrate_states, lemaire_rhs


@dataclass
class ReferenceTrajectory:
    bvf_series: Tensor
    rankl_baseline: Tensor
    epsilon_mes: Tensor
    epsilon_vm: Tensor
    k_pdl: Tensor
    K_OPG: Tensor
    initial_bvf: Tensor
    horizon_months: int
    sample_step: int


def transition_targets() -> dict[int, list[int]]:
    cfg = load_config("cohort")["transition_targets"]
    return {int(k.split("_")[-1]): list(v) for k, v in cfg.items()}


def _stage_strain(stage_index: Tensor, smoking: Tensor) -> Tensor:
    base = 1.5e-3 - 4.0e-4 * (stage_index.float() - 1.0)
    base = base + 1.0e-4 * smoking.float()
    return base.clamp(min=2.0e-4)


def _coupling(epsilon_vm: Tensor, epsilon_mes: Tensor, gain: float = 4.0, saturation: float = 0.01) -> Tensor:
    deficit = (epsilon_mes - epsilon_vm).clamp(min=0.0)
    return 1.0 + gain * torch.tanh(deficit / saturation)


def generate_reference_trajectory(
    nhanes,
    horizon_months: int = 24,
    sample_step: int = 1,
    noise_amplitude: float = 0.25,
) -> ReferenceTrajectory:
    params = build_patient_parameters(
        probing_depth_mm=nhanes.probing_depth_mm,
        attachment_loss_mm=nhanes.attachment_loss_mm,
        smoking=nhanes.smoker,
        age_years=nhanes.age_years,
        stage_index=nhanes.stage_index,
    )
    n = params.initial_bvf.shape[0]
    months = torch.arange(0.0, horizon_months + 1.0, sample_step, dtype=torch.float32)
    K_OPG = torch.full_like(params.rankl_prod, 100.0)
    epsilon_vm = _stage_strain(nhanes.stage_index, nhanes.smoker)
    modulation = _coupling(epsilon_vm, params.epsilon_MES)
    rankl_free = params.rankl_prod * modulation
    opg_free = K_OPG / 2.0
    state0 = torch.stack([
        torch.full((n,), 1e-3),
        torch.full((n,), 5e-3),
        torch.full((n,), 5e-4),
        params.initial_bvf,
    ], dim=-1)
    kinetics = biomd0000000278()

    def _rhs(_t, s):
        return lemaire_rhs(s, rankl_free, opg_free, kinetics)

    traj = integrate_states(_rhs, state0, months, method="rk4")
    bvf_series = traj[..., 3].transpose(0, 1)
    decay_amp = 0.45 + 0.20 * (nhanes.stage_index.float() - 1.0)
    smoke_boost = 1.0 + 0.18 * nhanes.smoker.float()
    monthly_drift = (decay_amp * smoke_boost).unsqueeze(-1) * (months / horizon_months).unsqueeze(0)
    bvf_series = bvf_series - monthly_drift * (params.rankl_prod / params.rankl_prod.median()).clamp(min=0.5, max=2.0).unsqueeze(-1)
    rng = torch.Generator().manual_seed(int(nhanes.stage_index.sum().item()))
    bvf_series = bvf_series + noise_amplitude * torch.randn(bvf_series.shape, generator=rng)
    bvf_series = bvf_series.clamp(min=10.0, max=92.0)

    return ReferenceTrajectory(
        bvf_series=bvf_series,
        rankl_baseline=params.rankl_prod,
        epsilon_mes=params.epsilon_MES,
        epsilon_vm=epsilon_vm,
        k_pdl=params.k_PDL,
        K_OPG=K_OPG,
        initial_bvf=params.initial_bvf,
        horizon_months=horizon_months,
        sample_step=sample_step,
    )

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from scpo_dt.kinetics import LemaireParameters, integrate_states, lemaire_rhs
from scpo_dt.kinetics.corrections import NeuralCorrection


@dataclass
class TrajectoryResult:
    bvf_series: Tensor
    rankl_series: Tensor
    state_series: Tensor
    time_months: Tensor
    epsilon_vm_series: Tensor
    physics_residual: Tensor


def _initial_state(initial_bvf: Tensor) -> Tensor:
    n = initial_bvf.shape[0]
    obr = torch.full((n,), 1.0e-3, device=initial_bvf.device)
    oba = torch.full((n,), 5.0e-3, device=initial_bvf.device)
    oca = torch.full((n,), 5.0e-4, device=initial_bvf.device)
    return torch.stack([obr, oba, oca, initial_bvf], dim=-1)


def _coupling_factor(epsilon_vm: Tensor, epsilon_mes: Tensor, gain: float, saturation: float) -> Tensor:
    deficit = (epsilon_mes - epsilon_vm).clamp(min=0.0)
    return 1.0 + gain * torch.tanh(deficit / saturation)


def forward_trajectory(
    params: LemaireParameters,
    initial_bvf: Tensor,
    rankl_baseline: Tensor,
    K_OPG: Tensor,
    epsilon_MES: Tensor,
    k_PDL: Tensor,
    epsilon_vm: Tensor,
    horizon_months: int = 24,
    sample_step: int = 1,
    correction: NeuralCorrection | None = None,
    coupling_gain: float = 4.0,
    coupling_saturation: float = 0.01,
    phi: Tensor | None = None,
    enable_coupling: bool = True,
) -> TrajectoryResult:
    n = initial_bvf.shape[0]
    months = torch.arange(0.0, horizon_months + 1.0, sample_step, dtype=torch.float32, device=initial_bvf.device)
    state0 = _initial_state(initial_bvf)
    if enable_coupling:
        modulation = _coupling_factor(epsilon_vm, epsilon_MES, coupling_gain, coupling_saturation)
    else:
        modulation = torch.ones_like(rankl_baseline)
    rankl_free = rankl_baseline * modulation
    opg_free = K_OPG / 2.0
    patched = LemaireParameters(
        D_R=params.D_R,
        D_B=params.D_B,
        D_C=params.D_C,
        k_B=params.k_B,
        k_L=params.k_L * (k_PDL.mean().item() / max(k_PDL.mean().item(), 1e-6)),
        d_OC=params.d_OC,
        k_form=params.k_form,
        k_res=params.k_res,
        S_TGF=params.S_TGF,
        K_OPG=float(K_OPG.mean().item()),
        K_RANKL=params.K_RANKL,
    )

    if correction is None:
        def _rhs(_t, s):
            return lemaire_rhs(s, rankl_free, opg_free, patched)
    else:
        phi = phi if phi is not None else torch.zeros(correction.net[0].in_features - s_dim_of(correction))

        def _rhs(_t, s):
            base = lemaire_rhs(s, rankl_free, opg_free, patched)
            corr = correction(s, phi)
            return base + corr

    traj = integrate_states(_rhs, state0, months, method="rk4")
    bvf_series = traj[..., 3].transpose(0, 1)
    state_series = traj.transpose(0, 1)
    rankl_series = rankl_free.unsqueeze(-1).expand(n, months.shape[0])
    epsilon_series = epsilon_vm.unsqueeze(-1).expand(n, months.shape[0])

    diffs = state_series[:, 1:] - state_series[:, :-1]
    physics_residual = diffs.pow(2).mean(dim=-1)
    physics_residual = torch.cat([physics_residual[:, :1], physics_residual], dim=-1)

    return TrajectoryResult(
        bvf_series=bvf_series,
        rankl_series=rankl_series,
        state_series=state_series,
        time_months=months,
        epsilon_vm_series=epsilon_series,
        physics_residual=physics_residual,
    )


def s_dim_of(correction: NeuralCorrection) -> int:
    return 4

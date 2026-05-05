from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LemaireParameters:
    D_R: float
    D_B: float
    D_C: float
    k_B: float
    k_L: float
    d_OC: float
    k_form: float
    k_res: float
    S_TGF: float
    K_OPG: float
    K_RANKL: float


def hill_activator(x: Tensor, k: float) -> Tensor:
    return x / (k + x)


def hill_repressor(x: Tensor, k: float) -> Tensor:
    return k / (k + x)


def rankl_effective(rankl_free: Tensor, opg_free: Tensor, params: LemaireParameters) -> Tensor:
    return rankl_free / (1.0 + params.K_OPG * opg_free)


def lemaire_rhs(
    state: Tensor,
    rankl_free: Tensor,
    opg_free: Tensor,
    params: LemaireParameters,
) -> Tensor:
    if state.shape[-1] != 4:
        raise ValueError("Lemaire state vector must have last dimension 4 (OBr, OBa, OCa, BV)")
    obr = state[..., 0]
    oba = state[..., 1]
    oca = state[..., 2]

    rankl_eff = rankl_effective(rankl_free, opg_free, params)
    pi_l = hill_activator(rankl_eff, params.K_RANKL)
    pi_c = hill_repressor(oca, params.S_TGF)

    d_obr = params.D_R * pi_c - params.D_B * pi_l * obr
    d_oba = params.D_B * pi_l * obr - params.k_B * oba
    d_oca = params.D_C * pi_l * (rankl_eff / (params.k_L + rankl_eff)) - params.d_OC * oca
    d_bv = params.k_form * oba - params.k_res * oca

    return torch.stack([d_obr, d_oba, d_oca, d_bv], dim=-1)


def steady_state_bvf_from_ratio(rankl_over_opg: Tensor, baseline_bvf: float = 80.0) -> Tensor:
    return baseline_bvf - 18.0 * torch.log(1.0 + rankl_over_opg.clamp(min=1e-3))

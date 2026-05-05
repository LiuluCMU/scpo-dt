from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from scpo_dt import load_config


@dataclass
class PatientParameters:
    rankl_prod: Tensor
    K_OPG: Tensor
    epsilon_MES: Tensor
    k_PDL: Tensor
    initial_bvf: Tensor
    stage_index: Tensor


def nhanes_to_rankl_prod(probing_depth_mm: Tensor, smoking: Tensor | None = None) -> Tensor:
    cfg = load_config("cohort")
    base = float(cfg["nhanes_mapping"]["rankl_baseline_pmol_per_pmol_per_day"])
    kappa = float(cfg["nhanes_mapping"]["kappa_pd_per_mm"])
    threshold = float(cfg["nhanes_mapping"]["pd_threshold_mm"])
    multiplier = float(cfg["nhanes_mapping"]["smoking_inflammation_multiplier"])
    pd = probing_depth_mm.clamp(min=0.0)
    boost = 1.0 + kappa * (pd - threshold).clamp(min=0.0)
    rankl = base * boost
    if smoking is not None:
        rankl = rankl * (1.0 + (multiplier - 1.0) * smoking.float())
    return rankl


def attachment_loss_to_bvf(attachment_loss_mm: Tensor) -> Tensor:
    cfg = load_config("cohort")
    intercept = float(cfg["nhanes_mapping"]["attachment_to_bvf_intercept"])
    slope = float(cfg["nhanes_mapping"]["attachment_to_bvf_slope"])
    bvf = intercept + slope * attachment_loss_mm
    return bvf.clamp(min=15.0, max=92.0)


def build_patient_parameters(
    probing_depth_mm: Tensor,
    attachment_loss_mm: Tensor,
    smoking: Tensor,
    age_years: Tensor,
    stage_index: Tensor,
) -> PatientParameters:
    rankl_prod = nhanes_to_rankl_prod(probing_depth_mm, smoking)
    age_factor = 1.0 + 0.005 * (age_years - 50.0).clamp(min=0.0)
    K_OPG = torch.full_like(rankl_prod, 100.0) * age_factor
    epsilon_MES = torch.full_like(rankl_prod, 0.0017) - 0.0001 * (stage_index.float())
    k_PDL = torch.full_like(rankl_prod, 0.21) + 0.02 * (stage_index.float() - 1.0)
    initial_bvf = attachment_loss_to_bvf(attachment_loss_mm)
    return PatientParameters(
        rankl_prod=rankl_prod,
        K_OPG=K_OPG,
        epsilon_MES=epsilon_MES.clamp(min=0.0008),
        k_PDL=k_PDL.clamp(min=0.07, max=0.40),
        initial_bvf=initial_bvf,
        stage_index=stage_index,
    )

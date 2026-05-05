from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from scpo_dt import load_config


@dataclass
class NhanesSample:
    probing_depth_mm: Tensor
    attachment_loss_mm: Tensor
    age_years: Tensor
    male: Tensor
    smoker: Tensor
    stage_index: Tensor


def _gaussian_copula(n: int, dim: int, correlation: Tensor, generator: torch.Generator) -> Tensor:
    L = torch.linalg.cholesky(correlation)
    z = torch.randn(n, dim, generator=generator)
    return z @ L.T


def _stage_indices(counts: list[int]) -> Tensor:
    parts = [torch.full((c,), idx, dtype=torch.long) for idx, c in enumerate(counts)]
    return torch.cat(parts, dim=0)


def _correlation_matrix(rho_pd_age: float, rho_pd_smoke: float, rho_age_smoke: float) -> Tensor:
    return torch.tensor(
        [
            [1.0, rho_pd_age, rho_pd_smoke],
            [rho_pd_age, 1.0, rho_age_smoke],
            [rho_pd_smoke, rho_age_smoke, 1.0],
        ]
    )


def sample_nhanes_proxy(seed: int = 0, total: int | None = None) -> NhanesSample:
    cfg = load_config("cohort")
    sizes = [int(cfg["stratification"][f"stage_{r}"]) for r in ["I", "II", "III", "IV"]]
    if total is not None:
        scale = total / float(sum(sizes))
        sizes = [max(1, int(round(s * scale))) for s in sizes]
        delta = total - sum(sizes)
        sizes[0] += delta
    n = sum(sizes)
    generator = torch.Generator().manual_seed(seed)
    margin = cfg["nhanes_marginals"]
    pd_means = torch.tensor(margin["mean_probing_depth_mm"])
    pd_sd = torch.tensor(margin["sd_probing_depth_mm"])
    al_means = torch.tensor(margin["mean_attachment_loss_mm"])
    al_sd = torch.tensor(margin["sd_attachment_loss_mm"])
    age_means = torch.tensor(margin["mean_age_years"])
    age_sd = torch.tensor(margin["sd_age_years"])
    p_male = torch.tensor(margin["prob_male"])
    p_smoker = torch.tensor(margin["prob_smoker"])

    cop_cfg = cfg["copula"]
    R = _correlation_matrix(float(cop_cfg["correlation_pd_age"]), float(cop_cfg["correlation_pd_smoke"]), float(cop_cfg["correlation_age_smoke"]))

    stage_idx = _stage_indices(sizes)
    z = _gaussian_copula(n, 3, R, generator)
    z_pd = z[:, 0]
    z_age = z[:, 1]
    z_smoke = z[:, 2]

    pd = pd_means[stage_idx] + pd_sd[stage_idx] * z_pd
    age = age_means[stage_idx] + age_sd[stage_idx] * z_age
    al = al_means[stage_idx] + al_sd[stage_idx] * (0.6 * z_pd + 0.4 * torch.randn(n, generator=generator))
    male = (torch.rand(n, generator=generator) < p_male[stage_idx]).long()
    smoker_threshold = torch.normal(p_smoker[stage_idx], torch.full_like(p_smoker[stage_idx], 0.05), generator=generator)
    smoker_prob = torch.sigmoid(2.0 * (z_smoke + (smoker_threshold - 0.5)))
    smoker = (torch.rand(n, generator=generator) < smoker_prob).long()

    return NhanesSample(
        probing_depth_mm=pd.clamp(min=1.0, max=12.0),
        attachment_loss_mm=al.clamp(min=0.5, max=14.0),
        age_years=age.clamp(min=18.0, max=85.0),
        male=male,
        smoker=smoker,
        stage_index=stage_idx + 1,
    )


def load_real_nhanes_if_present(directory: str | Path) -> NhanesSample | None:
    base = Path(directory)
    if not base.is_dir():
        return None
    target = base / "nhanes_proxy_extract.pt"
    if not target.is_file():
        return None
    payload = torch.load(target)
    return NhanesSample(**payload)

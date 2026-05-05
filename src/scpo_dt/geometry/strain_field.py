from __future__ import annotations

import torch
from torch import Tensor


def analytic_strain_field(
    coords: Tensor,
    density: Tensor,
    pdl_stiffness: Tensor,
    load_magnitude: Tensor,
    elastic_E: float = 13700.0,
    elastic_nu: float = 0.30,
) -> Tensor:
    coords_n = coords - coords.mean(dim=0, keepdim=True)
    radial = torch.sqrt((coords_n[..., 0] ** 2 + coords_n[..., 1] ** 2).clamp(min=1e-6))
    height = coords_n[..., 2] - coords_n[..., 2].min()
    extent = radial.max().clamp(min=1e-6)
    normalized_radial = radial / extent
    normalized_height = height / height.max().clamp(min=1e-6)

    stiffness_factor = (density * elastic_E / (density.mean() + 1e-6)) ** 0.5
    pdl_term = 1.0 / (pdl_stiffness.unsqueeze(-1) + 0.05)
    load_term = load_magnitude.unsqueeze(-1) / 100.0

    strain = (
        load_term
        * pdl_term
        * (1.0 - normalized_radial.unsqueeze(0)) ** 2
        * (1.0 + 0.4 * normalized_height.unsqueeze(0))
        / (stiffness_factor.unsqueeze(0) + 1e-3)
    )
    return strain * (1.0 - elastic_nu) / 1000.0


def von_mises_from_strain(strain: Tensor) -> Tensor:
    return strain.abs().mean(dim=-1)

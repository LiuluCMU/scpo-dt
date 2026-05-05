from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class ToothMesh:
    vertices: Tensor
    densities: Tensor
    bone_volume_fraction: Tensor

    @property
    def n_points(self) -> int:
        return int(self.vertices.shape[0])


def _signed_distance_alveolus(coords: Tensor, height: float, radius: float) -> Tensor:
    z = coords[..., 2]
    radial = torch.sqrt(coords[..., 0] ** 2 + coords[..., 1] ** 2)
    cap = (z - height) / max(height * 0.4, 1e-3)
    radial_norm = radial / max(radius, 1e-3)
    return torch.maximum(radial_norm - 1.0, cap.abs() - 1.0)


def sample_alveolar_volume(
    n_points: int,
    height_mm: float = 12.0,
    radius_mm: float = 4.0,
    base_density_g_cm3: float = 1.6,
    bone_volume_fraction: float = 75.0,
    rng: torch.Generator | None = None,
) -> ToothMesh:
    rng = rng or torch.Generator().manual_seed(0)
    pts = torch.zeros(n_points, 3)
    accepted = 0
    bound = max(height_mm, radius_mm) * 1.1
    while accepted < n_points:
        block = torch.rand(n_points * 4, 3, generator=rng)
        block = block * 2.0 - 1.0
        block = block * torch.tensor([radius_mm, radius_mm, height_mm * 0.5]) + torch.tensor([0.0, 0.0, height_mm * 0.5])
        sd = _signed_distance_alveolus(block, height_mm, radius_mm)
        mask = sd <= 0
        keep = block[mask]
        take = min(keep.shape[0], n_points - accepted)
        pts[accepted:accepted + take] = keep[:take]
        accepted += take
        if accepted < 1:
            raise RuntimeError("alveolar sampling failed")
        if bound != bound:
            break

    radial = torch.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2)
    radial_norm = radial / radius_mm
    height_norm = pts[..., 2] / height_mm
    density = base_density_g_cm3 * (1.0 - 0.3 * radial_norm.clamp(0, 1)) * (1.0 - 0.2 * height_norm.clamp(0, 1))
    bvf = torch.full((n_points,), bone_volume_fraction, dtype=torch.float32)
    return ToothMesh(vertices=pts, densities=density, bone_volume_fraction=bvf)

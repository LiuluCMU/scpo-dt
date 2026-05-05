from __future__ import annotations

import torch
from torch import Tensor, nn


class NeuralCorrection(nn.Module):
    def __init__(
        self,
        state_dim: int = 4,
        phi_dim: int = 8,
        hidden: int = 64,
        layers: int = 3,
        delta: float = 0.05,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("NeuralCorrection requires at least 2 layers")
        sizes = [state_dim + phi_dim] + [hidden] * (layers - 1) + [state_dim]
        modules: list[nn.Module] = []
        for in_dim, out_dim in zip(sizes[:-1], sizes[1:]):
            modules.append(nn.Linear(in_dim, out_dim))
            if out_dim != state_dim:
                modules.append(nn.SiLU())
        self.net = nn.Sequential(*modules)
        self.scale = nn.Parameter(torch.full((state_dim,), 0.1))
        self.delta = float(delta)

    def forward(self, state: Tensor, phi: Tensor) -> Tensor:
        if state.dim() != phi.dim():
            phi = phi.expand(*state.shape[:-1], phi.shape[-1])
        x = torch.cat([state, phi], dim=-1)
        raw = self.net(x)
        bounded = torch.tanh(raw) * self.delta
        return self.scale * bounded


def project_correction_norm(g: Tensor, delta: float) -> Tensor:
    norm_inf = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    rescale = torch.minimum(torch.ones_like(norm_inf), torch.tensor(delta, device=g.device) / norm_inf)
    return g * rescale

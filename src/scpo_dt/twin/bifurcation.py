from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn

from scpo_dt import load_config


@dataclass
class BifurcationOutput:
    beta: Tensor
    regime_probabilities: Tensor
    lyapunov_max: Tensor


class BifurcationDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = load_config("operators")["bifurcation_mlp"]
        in_dim = int(cfg["input_dim"])
        hidden = int(cfg["hidden"])
        layers = int(cfg["layers"])
        out_dim = int(cfg["output_dim"])
        sizes = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        modules: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            modules.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                modules.append(nn.GELU())
        self.head = nn.Sequential(*modules)

    def forward(self, summary: Tensor, rhs_factory: Callable[[int], Callable] | None = None) -> BifurcationOutput:
        logits = self.head(summary)
        beta = torch.sigmoid(logits[..., 0])
        regimes = torch.softmax(logits[..., 1:4], dim=-1)
        if rhs_factory is None:
            lyapunov = torch.zeros_like(beta)
        else:
            lyapunov = torch.stack([
                max_lyapunov_exponent(rhs_factory(i), summary[i].detach(), horizon=48, dt=0.5, reorth_interval=8)
                for i in range(summary.shape[0])
            ])
        return BifurcationOutput(beta=beta, regime_probabilities=regimes, lyapunov_max=lyapunov)


def _jacobian_finite_difference(rhs: Callable[[Tensor], Tensor], state: Tensor, eps: float = 1e-4) -> Tensor:
    n = state.shape[-1]
    jac = torch.zeros(n, n)
    base = rhs(state)
    for i in range(n):
        bumped = state.clone()
        bumped[..., i] = bumped[..., i] + eps
        diff = (rhs(bumped) - base) / eps
        jac[:, i] = diff
    return jac


def max_lyapunov_exponent(
    rhs_fn: Callable[[Tensor], Tensor],
    state: Tensor,
    horizon: int = 240,
    dt: float = 0.1,
    reorth_interval: int = 32,
) -> Tensor:
    state_now = state.clone()
    perturb = torch.eye(state.shape[-1])
    log_growth = torch.zeros(())
    n_steps = 0
    for step in range(horizon):
        jac = _jacobian_finite_difference(rhs_fn, state_now)
        perturb = perturb + dt * jac @ perturb
        if (step + 1) % reorth_interval == 0:
            q, r = torch.linalg.qr(perturb)
            log_growth = log_growth + torch.log(r.diagonal().abs().clamp(min=1e-12)).sum()
            perturb = q
        state_now = state_now + dt * rhs_fn(state_now)
        n_steps += 1
    return log_growth / max(n_steps * dt, 1e-6)

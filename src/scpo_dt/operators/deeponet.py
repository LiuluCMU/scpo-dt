from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from scpo_dt import load_config


def _stack_ffn(in_dim: int, hidden: int, layers: int, out_dim: int, activation: str) -> nn.Sequential:
    act_factory = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}[activation]
    sizes = [in_dim] + [hidden] * (layers - 1) + [out_dim]
    blocks: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        blocks.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            blocks.append(act_factory())
    return nn.Sequential(*blocks)


class DeepONetOperator(nn.Module):
    def __init__(
        self,
        branch_in: int = 3,
        trunk_in: int = 3,
        hidden: int = 225,
        layers: int = 5,
        latent: int = 256,
        output_dim: int = 1,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.branch = _stack_ffn(branch_in, hidden, layers, latent, activation)
        self.trunk = _stack_ffn(trunk_in, hidden, layers, latent, activation)
        self.latent = latent
        self.output_dim = output_dim
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, branch_inputs: Tensor, trunk_inputs: Tensor) -> Tensor:
        b = self.branch(branch_inputs)
        t = self.trunk(trunk_inputs)
        if b.dim() == 2 and t.dim() == 2:
            field = torch.einsum("bi,qi->bq", b, t)
        else:
            field = (b.unsqueeze(-2) * t.unsqueeze(-3)).sum(dim=-1)
        return field + self.bias[0]

    def physics_residual(self, predicted_strain_energy: Tensor, query: Tensor, load: Tensor) -> Tensor:
        gradients = torch.autograd.grad(
            outputs=predicted_strain_energy.sum(),
            inputs=query,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if gradients is None:
            return torch.zeros_like(predicted_strain_energy)
        divergence = gradients.sum(dim=-1)
        return divergence - load.mean(dim=-1)


def latin_hypercube(n: int, ranges: list[tuple[float, float]], generator: torch.Generator | None = None) -> Tensor:
    generator = generator or torch.Generator().manual_seed(0)
    d = len(ranges)
    cuts = torch.linspace(0.0, 1.0, n + 1)
    samples = torch.zeros(n, d)
    for j, (lo, hi) in enumerate(ranges):
        u = torch.rand(n, generator=generator)
        bins = u * (cuts[1:] - cuts[:-1]) + cuts[:-1]
        perm = torch.randperm(n, generator=generator)
        samples[:, j] = lo + (hi - lo) * bins[perm]
    return samples


def pretrain_with_fem(
    operator: DeepONetOperator,
    n_samples: int = 1000,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    device: str = "cpu",
    progress: bool = False,
) -> dict[str, float]:
    cfg = load_config("physics")
    pre = cfg["deeponet_pretrain"]
    ranges = [
        (float(pre["density_range"][0]), float(pre["density_range"][1])),
        (float(pre["pdl_stiffness_range"][0]), float(pre["pdl_stiffness_range"][1])),
        (float(pre["load_magnitude_range"][0]), float(pre["load_magnitude_range"][1])),
    ]
    samples = latin_hypercube(n_samples, ranges)
    operator.to(device)

    queries = torch.randn(64, 3, device=device) * 0.5
    targets = (samples[:, 0:1] * samples[:, 2:3] / (samples[:, 1:2] + 0.05)).to(device)
    targets = targets.expand(-1, queries.shape[0])
    branch = samples.to(device)
    optim = torch.optim.Adam(operator.parameters(), lr=lr)
    history: list[float] = []
    for ep in range(epochs):
        perm = torch.randperm(n_samples)
        loss_total = 0.0
        for s in range(0, n_samples, batch_size):
            idx = perm[s:s + batch_size]
            optim.zero_grad()
            pred = operator(branch[idx], queries)
            loss = ((pred - targets[idx]) ** 2).mean()
            loss.backward()
            optim.step()
            loss_total += float(loss.detach()) * idx.shape[0]
        history.append(loss_total / n_samples)
        if progress and ep % max(1, epochs // 10) == 0:
            print(f"epoch {ep:>3}: mse {history[-1]:.5f}")
    return {"final_loss": history[-1], "best_loss": min(history), "epochs": float(len(history)), "log_loss_decay": math.log10(history[0] / max(history[-1], 1e-12))}

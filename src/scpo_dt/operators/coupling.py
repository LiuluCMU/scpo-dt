from __future__ import annotations

import torch
from torch import Tensor, nn

from scpo_dt import load_config


def rankl_modulation_factor(epsilon_vm: Tensor, epsilon_mes: Tensor, gain: float, saturation: float) -> Tensor:
    deficit = (epsilon_mes - epsilon_vm).clamp(min=0.0)
    saturated = torch.tanh(deficit / saturation)
    return 1.0 + gain * saturated


class MechanostatCoupling(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = load_config("physics")["mechanostat"]
        self.gain = float(cfg["upregulation_gain"])
        self.saturation = float(cfg["saturation_strain"])

    def epsilon_to_rankl(self, epsilon_vm: Tensor, rankl_baseline: Tensor, epsilon_mes: Tensor | None = None) -> Tensor:
        if epsilon_mes is None:
            mes_cfg = load_config("physics")["mechanostat"]
            epsilon_mes = torch.full_like(epsilon_vm, float(mes_cfg["epsilon_MES"]))
        factor = rankl_modulation_factor(epsilon_vm, epsilon_mes, self.gain, self.saturation)
        return rankl_baseline * factor

    def density_to_state(self, density_change: Tensor) -> Tensor:
        return torch.cat(
            [
                torch.zeros_like(density_change),
                torch.zeros_like(density_change),
                torch.zeros_like(density_change),
                density_change,
            ],
            dim=-1,
        )

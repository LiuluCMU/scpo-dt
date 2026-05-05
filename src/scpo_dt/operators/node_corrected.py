from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor, nn

from scpo_dt.kinetics import LemaireParameters, NeuralCorrection, integrate_states, lemaire_rhs


class LemaireNodeCorrected(nn.Module):
    def __init__(self, params: LemaireParameters, phi_dim: int = 8, delta: float = 0.05) -> None:
        super().__init__()
        self.params = params
        self.correction = NeuralCorrection(state_dim=4, phi_dim=phi_dim, delta=delta)
        self.phi = nn.Parameter(torch.zeros(phi_dim))

    def make_rhs(self, rankl_free: Tensor, opg_free: Tensor) -> Callable[[Tensor, Tensor], Tensor]:
        params = self.params

        def _rhs(_t: Tensor, state: Tensor) -> Tensor:
            base = lemaire_rhs(state, rankl_free, opg_free, params)
            corr = self.correction(state, self.phi)
            return base + corr

        return _rhs

    def forward_state(self, state0: Tensor, t_span: Tensor, params: dict) -> Tensor:
        rankl_free = params["rankl_free"]
        opg_free = params["opg_free"]
        rhs = self.make_rhs(rankl_free, opg_free)
        return integrate_states(rhs, state0, t_span, method=params.get("method", "dopri5"), rtol=params.get("rtol", 1e-6), atol=params.get("atol", 1e-8))

from __future__ import annotations

from typing import Protocol, runtime_checkable

from torch import Tensor


@runtime_checkable
class SlowOperator(Protocol):
    def forward_strain(self, density: Tensor, k_pdl: Tensor, load: Tensor, query: Tensor) -> Tensor: ...
    def forward_density(self, current_density: Tensor, dt_months: float, von_mises: Tensor) -> Tensor: ...


@runtime_checkable
class FastOperator(Protocol):
    def forward_state(self, state: Tensor, t_span: Tensor, params: dict) -> Tensor: ...


@runtime_checkable
class CouplingProtocol(Protocol):
    def epsilon_to_rankl(self, epsilon_vm: Tensor, rankl_baseline: Tensor) -> Tensor: ...
    def density_to_state(self, density_change: Tensor) -> Tensor: ...

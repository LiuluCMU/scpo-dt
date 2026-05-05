from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from scpo_dt.kinetics import biomd0000000278
from scpo_dt.kinetics.corrections import NeuralCorrection
from scpo_dt.operators import DeepONetOperator, MechanostatCoupling
from scpo_dt.twin.bifurcation import BifurcationDetector
from scpo_dt.twin.conformal import PhysicsRegimeConformal
from scpo_dt.twin.forward import TrajectoryResult, forward_trajectory


@dataclass
class TwinAblation:
    use_deeponet: bool = True
    use_node_corrections: bool = True
    use_coupling: bool = True
    use_bifurcation: bool = True
    use_physics_regime_cp: bool = True


@dataclass
class TwinComponents:
    deeponet: DeepONetOperator
    correction: NeuralCorrection
    coupling: MechanostatCoupling
    bifurcation: BifurcationDetector
    conformal: PhysicsRegimeConformal
    ablation: TwinAblation = field(default_factory=TwinAblation)
    options: dict = field(default_factory=dict)


class SCPODigitalTwin(nn.Module):
    def __init__(self, components: TwinComponents) -> None:
        super().__init__()
        self.deeponet = components.deeponet
        self.correction = components.correction
        self.coupling = components.coupling
        self.bifurcation = components.bifurcation
        self.conformal = components.conformal
        self.ablation = components.ablation
        self.options = dict(components.options)
        self.params = biomd0000000728_safe()
        self.phi = nn.Parameter(torch.zeros(self.correction.net[0].in_features - 4))

    def predict_strain(self, density: Tensor, k_pdl: Tensor, load: Tensor, query: Tensor) -> Tensor:
        if not self.ablation.use_deeponet:
            return self._mlp_strain(density, k_pdl, load)
        branch = torch.stack([density, k_pdl, load], dim=-1)
        field = self.deeponet(branch, query)
        return field.abs().mean(dim=-1)

    def _mlp_strain(self, density: Tensor, k_pdl: Tensor, load: Tensor) -> Tensor:
        if not hasattr(self, "_strain_surrogate"):
            self._strain_surrogate = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
            self.add_module("_strain_surrogate", self._strain_surrogate)
        x = torch.stack([density, k_pdl, load], dim=-1)
        return torch.sigmoid(self._strain_surrogate(x).squeeze(-1)) * 5e-3

    def forward_patient(
        self,
        initial_bvf: Tensor,
        rankl_baseline: Tensor,
        K_OPG: Tensor,
        epsilon_MES: Tensor,
        k_PDL: Tensor,
        density: Tensor,
        load: Tensor,
        query: Tensor,
        horizon_months: int = 24,
    ) -> TrajectoryResult:
        epsilon_vm = self.predict_strain(density, k_PDL, load, query)
        correction = self.correction if self.ablation.use_node_corrections else None
        return forward_trajectory(
            params=self.params,
            initial_bvf=initial_bvf,
            rankl_baseline=rankl_baseline,
            K_OPG=K_OPG,
            epsilon_MES=epsilon_MES,
            k_PDL=k_PDL,
            epsilon_vm=epsilon_vm,
            horizon_months=horizon_months,
            sample_step=1,
            correction=correction,
            phi=self.phi if correction is not None else None,
            enable_coupling=self.ablation.use_coupling,
        )


def biomd0000000728_safe():
    return biomd0000000278()


def build_twin(deeponet_kwargs: dict | None = None, correction_kwargs: dict | None = None, conformal_alpha: float = 0.10, ablation: TwinAblation | None = None) -> SCPODigitalTwin:
    deeponet = DeepONetOperator(**(deeponet_kwargs or {}))
    correction = NeuralCorrection(state_dim=4, phi_dim=8, **(correction_kwargs or {}))
    coupling = MechanostatCoupling()
    bifurcation = BifurcationDetector()
    conformal = PhysicsRegimeConformal(alpha=conformal_alpha)
    components = TwinComponents(
        deeponet=deeponet,
        correction=correction,
        coupling=coupling,
        bifurcation=bifurcation,
        conformal=conformal,
        ablation=ablation or TwinAblation(),
    )
    return SCPODigitalTwin(components)

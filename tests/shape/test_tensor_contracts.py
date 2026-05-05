import pytest
import torch

from scpo_dt.kinetics import biomd0000000278, lemaire_rhs, NeuralCorrection
from scpo_dt.operators import DeepONetOperator, MechanostatCoupling
from scpo_dt.twin import BifurcationDetector


@pytest.mark.parametrize("batch", [1, 4, 16])
def test_lemaire_state_shape(batch: int) -> None:
    state = torch.randn(batch, 4).abs() + 0.01
    rankl = torch.full((batch,), 50.0)
    opg = torch.full((batch,), 100.0)
    rhs = lemaire_rhs(state, rankl, opg, biomd0000000278())
    assert rhs.shape == (batch, 4)


def test_neural_correction_clipping() -> None:
    correction = NeuralCorrection(state_dim=4, phi_dim=8, delta=0.05)
    state = torch.randn(7, 4)
    phi = torch.randn(8)
    g = correction(state, phi)
    assert g.shape == (7, 4)
    assert g.abs().max().item() <= correction.delta + 1e-5


def test_deeponet_field_shape() -> None:
    op = DeepONetOperator(branch_in=3, trunk_in=3, hidden=64, layers=3, latent=64)
    branch = torch.randn(5, 3)
    trunk = torch.randn(8, 3)
    field = op(branch, trunk)
    assert field.shape == (5, 8)


def test_coupling_modulation_shape() -> None:
    coupling = MechanostatCoupling()
    epsilon = torch.full((10,), 1e-3)
    rankl_baseline = torch.full((10,), 50.0)
    out = coupling.epsilon_to_rankl(epsilon, rankl_baseline)
    assert out.shape == (10,)
    assert (out >= rankl_baseline).all()


def test_bifurcation_detector_outputs() -> None:
    detector = BifurcationDetector()
    summary = torch.randn(12, 4)
    bif = detector(summary)
    assert bif.beta.shape == (12,)
    assert bif.regime_probabilities.shape == (12, 3)
    assert torch.allclose(bif.regime_probabilities.sum(dim=-1), torch.ones(12), atol=1e-5)

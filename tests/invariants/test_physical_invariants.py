import torch

from scpo_dt.kinetics.corrections import project_correction_norm
from scpo_dt.kinetics.lemaire import hill_activator, hill_repressor
from scpo_dt.operators.coupling import rankl_modulation_factor
from scpo_dt.twin.conformal import ConformalIntervals, PhysicsRegimeConformal, empirical_coverage


def test_hill_activator_bounds() -> None:
    x = torch.linspace(0.0, 100.0, 256)
    out = hill_activator(x, k=10.0)
    assert (out >= 0.0).all() and (out <= 1.0).all()
    assert torch.isclose(out[0], torch.tensor(0.0))
    assert out[-1].item() > 0.9


def test_hill_repressor_bounds() -> None:
    x = torch.linspace(0.0, 100.0, 256)
    out = hill_repressor(x, k=10.0)
    assert (out >= 0.0).all() and (out <= 1.0).all()
    assert torch.isclose(out[0], torch.tensor(1.0))
    assert out[-1].item() < 0.2


def test_rankl_modulation_monotonic() -> None:
    epsilons = torch.linspace(0.0, 0.005, 64)
    epsilon_mes = torch.full_like(epsilons, 0.0017)
    factors = rankl_modulation_factor(epsilons, epsilon_mes, gain=4.0, saturation=0.01)
    assert factors[0] > factors[-1]
    assert (factors >= 1.0).all()


def test_correction_projection_norm() -> None:
    g = torch.randn(32, 4) * 0.5
    projected = project_correction_norm(g, delta=0.05)
    assert projected.abs().amax(dim=-1).max().item() <= 0.05 + 1e-6


def test_conformal_coverage_floor() -> None:
    cp = PhysicsRegimeConformal(alpha=0.1)
    n = 256
    h = 25
    truth = torch.randn(n, h)
    pred = truth + 0.1 * torch.randn(n, h)
    residual = torch.zeros_like(pred)
    beta = torch.zeros(n, h)
    cp.fit(pred, truth, residual, beta)
    intervals = cp.predict(pred, residual, beta)
    coverage = empirical_coverage(intervals, truth)
    assert coverage >= 0.85


def test_conformal_intervals_dataclass_widths() -> None:
    intervals = ConformalIntervals(lower=torch.zeros(4), upper=torch.ones(4) * 2.0, width=torch.ones(4) * 2.0)
    assert intervals.width.mean().item() == 2.0


def test_conformal_coverage_drops_when_off_target() -> None:
    cp = PhysicsRegimeConformal(alpha=0.1)
    n, h = 200, 12
    truth = torch.randn(n, h)
    pred = truth + 0.05 * torch.randn(n, h)
    residual = torch.zeros_like(pred)
    beta = torch.zeros(n, h)
    cp.fit(pred, truth, residual, beta)
    intervals = cp.predict(pred, residual, beta)
    coverage_aligned = empirical_coverage(intervals, truth)
    coverage_misaligned = empirical_coverage(intervals, truth + 1.5)
    assert coverage_aligned > coverage_misaligned + 0.4

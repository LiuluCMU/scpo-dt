import pytest
import torch

from scpo_dt.geometry.parameterization import nhanes_to_rankl_prod
from scpo_dt.operators.coupling import rankl_modulation_factor
from scpo_dt.stats.corrections import benjamini_hochberg, holm_bonferroni

try:
    from hypothesis import given, settings, strategies as st
    HAVE_HYPOTHESIS = True
except Exception:
    HAVE_HYPOTHESIS = False


@pytest.mark.skipif(not HAVE_HYPOTHESIS, reason="hypothesis not installed")
@settings(deadline=None, max_examples=40)
@given(pd=st.floats(min_value=1.0, max_value=10.0))
def test_rankl_increases_with_probing_depth(pd: float) -> None:
    pd_low = torch.tensor([max(pd - 1.0, 0.5)])
    pd_high = torch.tensor([pd + 0.5])
    smoking = torch.tensor([0])
    rankl_low = nhanes_to_rankl_prod(pd_low, smoking)
    rankl_high = nhanes_to_rankl_prod(pd_high, smoking)
    assert rankl_high.item() >= rankl_low.item() - 1e-6


@pytest.mark.skipif(not HAVE_HYPOTHESIS, reason="hypothesis not installed")
@settings(deadline=None, max_examples=40)
@given(strain_a=st.floats(min_value=0.0, max_value=0.005), strain_b=st.floats(min_value=0.0, max_value=0.005))
def test_modulation_decreases_with_strain(strain_a: float, strain_b: float) -> None:
    high, low = (strain_a, strain_b) if strain_a > strain_b else (strain_b, strain_a)
    epsilon_low = torch.tensor([low])
    epsilon_high = torch.tensor([high])
    epsilon_mes = torch.tensor([0.0017])
    factor_low = rankl_modulation_factor(epsilon_low, epsilon_mes, gain=4.0, saturation=0.01)
    factor_high = rankl_modulation_factor(epsilon_high, epsilon_mes, gain=4.0, saturation=0.01)
    assert factor_low.item() >= factor_high.item() - 1e-6


def test_holm_bonferroni_ordering_invariant() -> None:
    p = [0.001, 0.04, 0.6, 0.02, 0.07, 0.0001]
    decisions = holm_bonferroni(p, alpha=0.05)
    assert decisions[5] is True
    assert decisions[2] is False


def test_benjamini_hochberg_q_threshold() -> None:
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.5]
    decisions = benjamini_hochberg(p, q=0.05)
    assert decisions[0] is True
    assert decisions[-1] is False

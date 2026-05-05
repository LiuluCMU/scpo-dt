from scpo_dt.baselines import classical, deep, physics, pinn, neural_ode, digital_twin, hybrid, scpo_dt_wrapper
from scpo_dt._registry import available, lookup
from scpo_dt.baselines._base import BaselineFit, BaselineProtocol, BaselineSpec, fit_and_predict

__all__ = [
    "BaselineFit",
    "BaselineProtocol",
    "BaselineSpec",
    "fit_and_predict",
    "all_baselines",
]


def all_baselines() -> list[str]:
    return available("baseline")


def get_baseline(name: str) -> BaselineProtocol:
    return lookup("baseline", name)

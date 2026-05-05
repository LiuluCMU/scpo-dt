from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor


def _maybe_torchdiffeq() -> Callable | None:
    try:
        from torchdiffeq import odeint
        return odeint
    except Exception:
        return None


def integrate_states(
    rhs: Callable[[Tensor, Tensor], Tensor],
    y0: Tensor,
    t: Tensor,
    method: str = "dopri5",
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
) -> Tensor:
    odeint = _maybe_torchdiffeq()
    if odeint is not None:
        return odeint(rhs, y0, t, method=method, rtol=rtol, atol=atol)

    if method != "dopri5" and method != "rk4":
        method = "rk4"
    return _rk4_fallback(rhs, y0, t)


def _rk4_fallback(rhs: Callable[[Tensor, Tensor], Tensor], y0: Tensor, t: Tensor) -> Tensor:
    out = [y0]
    y = y0
    for i in range(1, len(t)):
        h = t[i] - t[i - 1]
        k1 = rhs(t[i - 1], y)
        k2 = rhs(t[i - 1] + h / 2, y + h * k1 / 2)
        k3 = rhs(t[i - 1] + h / 2, y + h * k2 / 2)
        k4 = rhs(t[i - 1] + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y)
    return torch.stack(out, dim=0)

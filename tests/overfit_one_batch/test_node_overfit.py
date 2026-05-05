import torch

from scpo_dt.kinetics import biomd0000000278, integrate_states, lemaire_rhs
from scpo_dt.operators import LemaireNodeCorrected


def test_node_overfit_single_trajectory() -> None:
    torch.manual_seed(0)
    params = biomd0000000278()
    rankl = torch.tensor([60.0])
    opg = torch.tensor([90.0])
    state0 = torch.tensor([[1e-3, 5e-3, 5e-4, 80.0]])
    times = torch.linspace(0.0, 1.0, 12)
    target = integrate_states(lambda _t, s: lemaire_rhs(s, rankl, opg, params), state0, times, method="rk4")

    model = LemaireNodeCorrected(params=params, phi_dim=4, delta=0.5)
    optim = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses: list[float] = []
    for _ in range(200):
        optim.zero_grad()
        traj = model.forward_state(state0, times, {"rankl_free": rankl, "opg_free": opg, "method": "rk4"})
        loss = ((traj - target) ** 2).mean()
        loss.backward()
        optim.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < losses[0] * 0.25
    assert losses[-1] < 1.0e-1

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from scpo_dt import load_config
from scpo_dt.kinetics import LemaireParameters, biomd0000000278
from scpo_dt.twin.forward import TrajectoryResult, forward_trajectory


@dataclass
class CalibrationResult:
    rankl_baseline: Tensor
    K_OPG: Tensor
    epsilon_MES: Tensor
    k_PDL: Tensor
    final_loss: float
    history: list[float]
    trajectory: TrajectoryResult


def _bound(raw: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
    return lower + (upper - lower) * torch.sigmoid(raw)


def _normalize(values: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
    return torch.logit(((values - lower) / (upper - lower)).clamp(0.05, 0.95))


def calibrate_patient(
    initial_bvf: Tensor,
    epsilon_vm: Tensor,
    observations_times: Tensor,
    observations_bvf: Tensor,
    horizon_months: int = 24,
    max_iter: int | None = None,
    params: LemaireParameters | None = None,
) -> CalibrationResult:
    cfg = load_config("inference")["calibration"]
    iters = max_iter or int(cfg["max_iter"])
    lambda_data = float(cfg["lambda_data"])
    lambda_ode = float(cfg["lambda_ode"])
    lambda_coupling = float(cfg["lambda_coupling"])
    lower = torch.tensor(cfg["parameter_lower"], dtype=torch.float32)
    upper = torch.tensor(cfg["parameter_upper"], dtype=torch.float32)
    init = torch.tensor(cfg["parameter_initial"], dtype=torch.float32)
    init_logit = _normalize(init, lower, upper)

    n = initial_bvf.shape[0]
    raw = init_logit.detach().clone().unsqueeze(0).expand(n, -1).contiguous().requires_grad_(True)
    params = params or biomd0000000278()

    optimizer = torch.optim.LBFGS([raw], max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=float(cfg["tolerance"]))
    history: list[float] = []
    last = {}

    def closure():
        optimizer.zero_grad()
        bounded = _bound(raw, lower, upper)
        rankl_baseline = bounded[:, 0]
        K_OPG = bounded[:, 1]
        epsilon_MES = bounded[:, 2]
        k_PDL = bounded[:, 3]
        traj = forward_trajectory(
            params=params,
            initial_bvf=initial_bvf,
            rankl_baseline=rankl_baseline,
            K_OPG=K_OPG,
            epsilon_MES=epsilon_MES,
            k_PDL=k_PDL,
            epsilon_vm=epsilon_vm,
            horizon_months=horizon_months,
            sample_step=1,
        )
        gathered = traj.bvf_series[:, observations_times.long()]
        data_term = ((gathered - observations_bvf) ** 2).mean()
        ode_term = traj.physics_residual.mean()
        coupling_term = ((traj.rankl_series.std(dim=-1) / (rankl_baseline + 1e-6)) ** 2).mean()
        loss = lambda_data * data_term + lambda_ode * ode_term + lambda_coupling * coupling_term
        loss.backward()
        history.append(float(loss.detach()))
        last["traj"] = traj
        last["raw"] = raw.detach().clone()
        return loss

    optimizer.step(closure)
    bounded = _bound(raw.detach(), lower, upper)
    return CalibrationResult(
        rankl_baseline=bounded[:, 0],
        K_OPG=bounded[:, 1],
        epsilon_MES=bounded[:, 2],
        k_PDL=bounded[:, 3],
        final_loss=history[-1] if history else float("nan"),
        history=history,
        trajectory=last.get("traj"),
    )

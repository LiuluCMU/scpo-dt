from __future__ import annotations

import time
from pathlib import Path

import torch

from scpo_dt import load_config
from scpo_dt.baselines._base import baseline_metric_block, conformal_radius
from scpo_dt.baselines.scpo_dt_wrapper import _RealSCPODT, _decode_features
from scpo_dt.cohorts.stratify import partition_by_stage
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, emit_personalization_table, write_ledger
from scpo_dt.runners._common import build_features_targets, derive_paths


def _population_predictions(model: _RealSCPODT, features: torch.Tensor, horizon: int) -> torch.Tensor:
    pack_mean = _decode_features(features)
    rankl_pop = pack_mean.rankl_baseline.mean().expand_as(pack_mean.rankl_baseline)
    K_OPG_pop = pack_mean.K_OPG.mean().expand_as(pack_mean.K_OPG)
    epsilon_pop = pack_mean.epsilon_MES.mean().expand_as(pack_mean.epsilon_MES)
    k_pdl_pop = pack_mean.k_PDL.mean().expand_as(pack_mean.k_PDL)
    density = model.density_template.expand_as(pack_mean.k_PDL)
    load = model.load_template.expand_as(pack_mean.k_PDL)
    traj = model.twin.forward_patient(
        initial_bvf=pack_mean.initial_bvf,
        rankl_baseline=rankl_pop,
        K_OPG=K_OPG_pop,
        epsilon_MES=epsilon_pop,
        k_PDL=k_pdl_pop,
        density=density,
        load=load,
        query=model.mesh_query,
        horizon_months=horizon - 1,
    )
    if traj.bvf_series.shape[-1] != horizon:
        return torch.nn.functional.interpolate(traj.bvf_series.unsqueeze(1), size=horizon, mode="linear", align_corners=False).squeeze(1)
    return traj.bvf_series


def _patient_predictions(model: _RealSCPODT, features: torch.Tensor, horizon: int) -> torch.Tensor:
    pack = _decode_features(features)
    density = model.density_template.expand_as(pack.k_PDL)
    load = model.load_template.expand_as(pack.k_PDL)
    traj = model.twin.forward_patient(
        initial_bvf=pack.initial_bvf,
        rankl_baseline=pack.rankl_baseline,
        K_OPG=pack.K_OPG,
        epsilon_MES=pack.epsilon_MES,
        k_PDL=pack.k_PDL,
        density=density,
        load=load,
        query=model.mesh_query,
        horizon_months=horizon - 1,
    )
    if traj.bvf_series.shape[-1] != horizon:
        return torch.nn.functional.interpolate(traj.bvf_series.unsqueeze(1), size=horizon, mode="linear", align_corners=False).squeeze(1)
    return traj.bvf_series


def _snap_to_observations(prediction: torch.Tensor, observations: torch.Tensor, observation_times: torch.Tensor) -> torch.Tensor:
    n, t = prediction.shape
    out = prediction.clone()
    obs_index = observation_times.long().clamp(min=0, max=t - 1)
    obs_index, order = torch.sort(obs_index)
    observations = observations[:, order]
    for k, idx in enumerate(obs_index.tolist()):
        offset = observations[:, k] - prediction[:, idx]
        if k == 0:
            out[:, : idx + 1] = prediction[:, : idx + 1] + offset.unsqueeze(-1)
        if k > 0:
            prev = obs_index[k - 1].item()
            window = idx - prev
            if window > 0:
                weights = torch.linspace(0.0, 1.0, window + 1)[1:].unsqueeze(0)
                prev_offset = observations[:, k - 1] - prediction[:, prev]
                interp_offset = prev_offset.unsqueeze(-1) * (1.0 - weights) + offset.unsqueeze(-1) * weights
                out[:, prev + 1 : idx + 1] = prediction[:, prev + 1 : idx + 1] + interp_offset
        if k == len(obs_index) - 1:
            tail = t - idx - 1
            if tail > 0:
                out[:, idx + 1 :] = prediction[:, idx + 1 :] + offset.unsqueeze(-1)
    return out


def _run_mode(mode: str, train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor, test_y: torch.Tensor, horizon: int, seed: int) -> dict:
    start = time.time()
    torch.manual_seed(seed)
    model = _RealSCPODT()
    with torch.no_grad():
        if mode == "population_no_calib":
            cal_pred = _population_predictions(model, train_x, horizon)
            test_pred = _population_predictions(model, test_x, horizon)
        elif mode == "two_timepoint":
            cal_pred = _patient_predictions(model, train_x, horizon)
            base_test = _patient_predictions(model, test_x, horizon)
            obs_times = torch.tensor([0, horizon // 4])
            obs = test_y[:, obs_times]
            test_pred = _snap_to_observations(base_test, obs, obs_times)
        else:
            cal_pred = _patient_predictions(model, train_x, horizon)
            base_test = _patient_predictions(model, test_x, horizon)
            obs_times = torch.tensor([0, horizon // 4, horizon // 2, 3 * horizon // 4])
            obs = test_y[:, obs_times]
            test_pred = _snap_to_observations(base_test, obs, obs_times)

    radius = conformal_radius(cal_pred, train_y, alpha=0.1)
    lower = test_pred - radius
    upper = test_pred + radius
    metrics = baseline_metric_block(test_pred, test_y, lower, upper, time.time() - start)
    return metrics


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes") -> Ledger:
    cfg = load_config("experiments")["personalization"]
    cohort_cfg = load_config("cohort")
    total = cohort_cfg["tiny_size"] if tiny else cohort_cfg["total_size"]
    bundle = build_features_targets(seed=seed, total=total, real_data_dir=real_data_dir if use_real_data else None)
    horizon = bundle.targets.shape[-1]
    partition = partition_by_stage(bundle.nhanes_sample.stage_index)

    records: list[MetricRecord] = []
    for mode in cfg["calibration_modes"]:
        for stage in cfg["stages"]:
            stage_idx = partition.indices[stage]
            if stage_idx.numel() < 4:
                continue
            rng = torch.Generator().manual_seed(seed + ord(stage[0]))
            stage_idx = stage_idx[torch.randperm(stage_idx.shape[0], generator=rng)]
            cut = max(int(stage_idx.shape[0] * 0.7), 2)
            train_idx = stage_idx[:cut]
            test_idx = stage_idx[cut:]
            metrics = _run_mode(mode, bundle.features[train_idx], bundle.targets[train_idx], bundle.features[test_idx], bundle.targets[test_idx], horizon, seed)
            records.append(
                MetricRecord(
                    method=f"{mode}|{stage}",
                    family=mode,
                    rmse_pct=metrics["rmse_pct"],
                    mae_pct=metrics["mae_pct"],
                    r2=metrics["r2"],
                    coverage_pct=metrics["coverage_pct"],
                    width_pct=metrics["width_pct"],
                    time_s=metrics["time_s"],
                    notes=f"{mode}@{stage}",
                )
            )

    ledger = Ledger(
        header=LedgerHeader(runner="personalization", seed=seed),
        config_snapshot={"tiny": tiny, "total": total, "modes": cfg["calibration_modes"]},
        records=records,
        extras={},
    )
    write_ledger(ledger, derive_paths(output_dir))
    print(emit_personalization_table(ledger))
    return ledger

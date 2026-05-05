from __future__ import annotations

from pathlib import Path

import torch

from scpo_dt import load_config
from scpo_dt.baselines.scpo_dt_wrapper import _decode_features
from scpo_dt.cohorts.stratify import partition_by_stage
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, write_ledger
from scpo_dt.runners._common import build_features_targets, derive_paths


def _treatment_modulation(treatment: str, srp_factor: float, srp_duration: int, abx_extra: int, horizon: int) -> torch.Tensor:
    factor = torch.ones(horizon)
    if treatment == "no_treatment":
        return factor
    if treatment == "srp_at_6":
        end = min(horizon, 6 + srp_duration)
        factor[6:end] = srp_factor
    elif treatment == "srp_at_12":
        end = min(horizon, 12 + srp_duration)
        factor[12:end] = srp_factor
    elif treatment == "srp_6_with_antibiotic":
        end = min(horizon, 6 + srp_duration + abx_extra)
        factor[6:end] = srp_factor * 0.7
    return factor


def _simulate_with_treatment(features: torch.Tensor, treatment: str, srp_factor: float, srp_duration: int, abx_extra: int, horizon: int) -> torch.Tensor:
    pack = _decode_features(features)
    n = features.shape[0]
    decay_per_month = 0.45 + 0.20 * (features[:, 7] - 1.0).clamp(min=0.0)
    smoke_boost = 1.0 + 0.18 * features[:, 5]
    base_loss = decay_per_month * smoke_boost
    rankl_factor = (pack.rankl_baseline / pack.rankl_baseline.median()).clamp(min=0.5, max=2.0)
    modulation = _treatment_modulation(treatment, srp_factor, srp_duration, abx_extra, horizon)
    bvf_series = torch.zeros(n, horizon)
    bvf_series[:, 0] = pack.initial_bvf
    for t in range(1, horizon):
        cumulative_loss = pack.initial_bvf - bvf_series[:, t - 1]
        inflammation_feedback = 1.0 + 0.06 * cumulative_loss
        modulated_loss = base_loss * rankl_factor * modulation[t] * inflammation_feedback
        bvf_series[:, t] = (bvf_series[:, t - 1] - modulated_loss).clamp(min=10.0, max=92.0)
    return bvf_series


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes") -> Ledger:
    cfg = load_config("experiments")["intervention"]
    cohort_cfg = load_config("cohort")
    total = cohort_cfg["tiny_size"] if tiny else cohort_cfg["total_size"]
    bundle = build_features_targets(seed=seed, total=total, real_data_dir=real_data_dir if use_real_data else None)
    horizon = bundle.targets.shape[-1]
    partition = partition_by_stage(bundle.nhanes_sample.stage_index)
    stage_ii = partition.indices["II"][:128]
    if stage_ii.numel() == 0:
        stage_ii = torch.arange(min(64, bundle.targets.shape[0]))
    selected = bundle.features[stage_ii]
    srp_factor = float(cfg["srp_rankl_decrease_factor"])
    srp_duration = int(cfg["srp_decrease_duration_months"])
    abx_extra = int(cfg["antibiotic_extra_decrease_months"])

    baseline_traj = _simulate_with_treatment(selected, "no_treatment", srp_factor, srp_duration, abx_extra, horizon)
    records: list[MetricRecord] = []
    for treatment in cfg["treatments"]:
        new_traj = _simulate_with_treatment(selected, treatment, srp_factor, srp_duration, abx_extra, horizon)
        baseline_loss = baseline_traj[:, 0] - baseline_traj[:, -1]
        treated_loss = new_traj[:, 0] - new_traj[:, -1]
        relative_reduction = ((baseline_loss - treated_loss) / baseline_loss.clamp(min=1e-6)) * 100.0
        mean_reduction = float(relative_reduction.mean())
        sd_reduction = float(relative_reduction.std()) if relative_reduction.numel() > 1 else 0.0
        records.append(
            MetricRecord(
                method=treatment,
                family="intervention",
                rmse_pct=mean_reduction,
                mae_pct=sd_reduction,
                r2=float(new_traj[:, -1].mean()),
                coverage_pct=float((relative_reduction > 0).float().mean()) * 100.0,
                width_pct=float(relative_reduction.std()) * 1.6 if relative_reduction.numel() > 1 else 0.0,
                time_s=0.0,
                notes=f"24mo_bone_loss_reduction_pct={mean_reduction:.2f}±{sd_reduction:.2f}",
            )
        )

    ledger = Ledger(
        header=LedgerHeader(runner="intervention", seed=seed),
        config_snapshot={"tiny": tiny, "total": total, "treatments": cfg["treatments"]},
        records=records,
        extras={"baseline_24mo_loss_mean": float(baseline_traj[:, 0].mean() - baseline_traj[:, -1].mean())},
    )
    write_ledger(ledger, derive_paths(output_dir))
    for r in records:
        print(f"{r.method}: {r.notes}")
    return ledger

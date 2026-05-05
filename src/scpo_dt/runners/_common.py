from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from scpo_dt import load_config
from scpo_dt.cohorts import generate_reference_trajectory, sample_nhanes_proxy
from scpo_dt.cohorts.nhanes_proxy import load_real_nhanes_if_present
from scpo_dt.cohorts.stratify import partition_by_stage, stratified_kfold


@dataclass
class CohortBundle:
    nhanes_sample: object
    trajectory: object
    features: Tensor
    targets: Tensor


@dataclass
class FoldMetrics:
    fold: int
    rmse_pct: float
    mae_pct: float
    r2: float
    coverage_pct: float
    width_pct: float
    time_s: float
    extras: dict = field(default_factory=dict)


def build_features_targets(seed: int = 0, total: int | None = None, real_data_dir: str | Path | None = None) -> CohortBundle:
    sample = None
    if real_data_dir is not None:
        sample = load_real_nhanes_if_present(real_data_dir)
    if sample is None:
        sample = sample_nhanes_proxy(seed=seed, total=total)
    trajectory = generate_reference_trajectory(sample, horizon_months=24, sample_step=1)
    features = torch.stack([
        trajectory.rankl_baseline,
        trajectory.epsilon_mes * 1000.0,
        trajectory.k_pdl * 100.0,
        trajectory.initial_bvf,
        sample.age_years / 60.0,
        sample.smoker.float(),
        sample.male.float(),
        sample.stage_index.float(),
        trajectory.epsilon_vm * 1000.0,
        trajectory.K_OPG / 100.0,
    ], dim=-1)
    return CohortBundle(nhanes_sample=sample, trajectory=trajectory, features=features, targets=trajectory.bvf_series)


def build_features_only(sample) -> Tensor:
    base_rankl = sample.probing_depth_mm
    return torch.stack([base_rankl, sample.attachment_loss_mm, sample.age_years / 60.0, sample.smoker.float(), sample.male.float(), sample.stage_index.float()], dim=-1)


def derive_paths(output_dir: str | Path | None) -> Path:
    if output_dir is None:
        cfg = load_config("cohort")
        return Path("artifacts") / f"seed-{cfg.get('random_seed', 0)}"
    return Path(output_dir)


def split_train_test(bundle: CohortBundle, test_fraction: float = 0.2, seed: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n = bundle.features.shape[0]
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=rng)
    cut = int(n * (1.0 - test_fraction))
    train_idx = perm[:cut]
    test_idx = perm[cut:]
    return bundle.features[train_idx], bundle.targets[train_idx], bundle.features[test_idx], bundle.targets[test_idx]


def stratified_train_test(bundle: CohortBundle, test_fraction: float = 0.2, seed: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    rng = torch.Generator().manual_seed(seed)
    train_indices: list[Tensor] = []
    test_indices: list[Tensor] = []
    partition = partition_by_stage(bundle.nhanes_sample.stage_index)
    for _stage, idx in partition.indices.items():
        idx = idx[torch.randperm(idx.shape[0], generator=rng)]
        cut = int(idx.shape[0] * (1.0 - test_fraction))
        train_indices.append(idx[:cut])
        test_indices.append(idx[cut:])
    train_idx = torch.cat(train_indices, dim=0)
    test_idx = torch.cat(test_indices, dim=0)
    return bundle.features[train_idx], bundle.targets[train_idx], bundle.features[test_idx], bundle.targets[test_idx]


def add_gaussian_noise_to_features(features: Tensor, fraction: float, seed: int) -> Tensor:
    if fraction <= 0.0:
        return features
    rng = torch.Generator().manual_seed(seed)
    sigma = features.abs().mean(dim=0, keepdim=True) * fraction
    noise = torch.randn(features.shape, generator=rng) * sigma
    return features + noise


def slice_by_stage(features: Tensor, targets: Tensor, stage_index: Tensor, stages: list[int]) -> tuple[Tensor, Tensor]:
    mask = torch.zeros(features.shape[0], dtype=torch.bool)
    for s in stages:
        mask = mask | (stage_index == s)
    return features[mask], targets[mask]


def cross_validate(
    bundle: CohortBundle,
    fit_fn,
    n_folds: int = 5,
    seed: int = 0,
) -> list[FoldMetrics]:
    folds = stratified_kfold(bundle.nhanes_sample.stage_index, n_folds=n_folds, seed=seed)
    out: list[FoldMetrics] = []
    for k, (train_idx, test_idx) in enumerate(folds):
        if test_idx.numel() < 2 or train_idx.numel() < 2:
            continue
        x_tr = bundle.features[train_idx]
        y_tr = bundle.targets[train_idx]
        x_te = bundle.features[test_idx]
        y_te = bundle.targets[test_idx]
        fit = fit_fn(x_tr, y_tr, x_te, y_te, seed + k)
        out.append(
            FoldMetrics(
                fold=k,
                rmse_pct=fit.metrics["rmse_pct"],
                mae_pct=fit.metrics["mae_pct"],
                r2=fit.metrics["r2"],
                coverage_pct=fit.metrics["coverage_pct"],
                width_pct=fit.metrics["width_pct"],
                time_s=fit.metrics["time_s"],
                extras=fit.metrics,
            )
        )
    return out


def aggregate_folds(folds: list[FoldMetrics]) -> dict:
    if not folds:
        return {"rmse_pct": float("nan"), "rmse_sd": float("nan"), "mae_pct": float("nan"), "r2": float("nan"), "coverage_pct": float("nan"), "width_pct": float("nan"), "time_s": float("nan"), "n_folds": 0}

    def _aggregate(field: str) -> tuple[float, float]:
        values = [getattr(f, field) for f in folds]
        return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)

    rmse_mean, rmse_sd = _aggregate("rmse_pct")
    mae_mean, _ = _aggregate("mae_pct")
    r2_mean, _ = _aggregate("r2")
    coverage_mean, _ = _aggregate("coverage_pct")
    width_mean, _ = _aggregate("width_pct")
    time_mean, _ = _aggregate("time_s")
    return {
        "rmse_pct": rmse_mean,
        "rmse_sd": rmse_sd,
        "mae_pct": mae_mean,
        "r2": r2_mean,
        "coverage_pct": coverage_mean,
        "width_pct": width_mean,
        "time_s": time_mean,
        "n_folds": len(folds),
    }

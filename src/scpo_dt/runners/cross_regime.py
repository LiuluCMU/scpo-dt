from __future__ import annotations

from pathlib import Path

import torch

from scpo_dt import load_config
from scpo_dt.baselines.scpo_dt_wrapper import _SCPODTRunner
from scpo_dt.cohorts.stratify import partition_by_stage
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, write_ledger
from scpo_dt.runners._common import build_features_targets, derive_paths


def _stages_to_indices(partition, stages: list[str]) -> torch.Tensor:
    chunks = [partition.indices[s] for s in stages]
    return torch.cat(chunks, dim=0)


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes") -> Ledger:
    cfg = load_config("experiments")["cross_regime"]
    cohort_cfg = load_config("cohort")
    total = cohort_cfg["tiny_size"] if tiny else cohort_cfg["total_size"]
    bundle = build_features_targets(seed=seed, total=total, real_data_dir=real_data_dir if use_real_data else None)
    partition = partition_by_stage(bundle.nhanes_sample.stage_index)

    runner = _SCPODTRunner()
    records: list[MetricRecord] = []
    for split in cfg["splits"]:
        train_idx = _stages_to_indices(partition, split["train"])
        test_idx = _stages_to_indices(partition, split["test"])
        if train_idx.numel() < 2 or test_idx.numel() < 2:
            continue
        fit = runner.fit_and_predict(bundle.features[train_idx], bundle.targets[train_idx], bundle.features[test_idx], bundle.targets[test_idx], seed=seed)
        train_label = "+".join(split["train"])
        test_label = "+".join(split["test"])
        records.append(
            MetricRecord(
                method=f"train={train_label} test={test_label}",
                family="cross_regime",
                rmse_pct=fit.metrics["rmse_pct"],
                mae_pct=fit.metrics["mae_pct"],
                r2=fit.metrics["r2"],
                coverage_pct=fit.metrics["coverage_pct"],
                width_pct=fit.metrics["width_pct"],
                time_s=fit.metrics["time_s"],
                notes=f"train_n={int(train_idx.numel())};test_n={int(test_idx.numel())}",
            )
        )

    ledger = Ledger(
        header=LedgerHeader(runner="cross_regime", seed=seed),
        config_snapshot={"tiny": tiny, "total": total, "splits": cfg["splits"]},
        records=records,
        extras={},
    )
    write_ledger(ledger, derive_paths(output_dir))
    for r in records:
        print(f"{r.method}: RMSE {r.rmse_pct:.2f} MAE {r.mae_pct:.2f} R^2 {r.r2:.3f} ({r.notes})")
    return ledger

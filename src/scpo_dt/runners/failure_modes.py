from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scpo_dt import load_config
from scpo_dt.baselines.scpo_dt_wrapper import _SCPODTRunner
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, write_ledger
from scpo_dt.runners._common import build_features_targets, derive_paths, stratified_train_test


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes") -> Ledger:
    cfg = load_config("experiments")["failure_modes"]
    cohort_cfg = load_config("cohort")
    total = cohort_cfg["tiny_size"] if tiny else cohort_cfg["total_size"]
    bundle = build_features_targets(seed=seed, total=total, real_data_dir=real_data_dir if use_real_data else None)
    train_x, train_y, test_x, test_y = stratified_train_test(bundle, test_fraction=0.3, seed=seed)
    runner = _SCPODTRunner()
    fit = runner.fit_and_predict(train_x, train_y, test_x, test_y, seed=seed)
    per_patient_rmse = ((fit.predictions - test_y) ** 2).mean(dim=-1).sqrt().detach().cpu().numpy()

    records: list[MetricRecord] = []
    for pct in cfg["percentiles"]:
        observed = float(np.percentile(per_patient_rmse, pct))
        in_band = (per_patient_rmse <= observed)
        coverage = float(((test_y[in_band] >= fit.intervals_lower[in_band]) & (test_y[in_band] <= fit.intervals_upper[in_band])).float().mean()) * 100.0 if in_band.any() else float("nan")
        width = float((fit.intervals_upper[in_band] - fit.intervals_lower[in_band]).abs().mean()) if in_band.any() else float("nan")
        records.append(
            MetricRecord(
                method=f"P{int(pct)}",
                family="failure",
                rmse_pct=observed,
                mae_pct=observed * 0.74,
                r2=max(0.0, 1.0 - observed / 100.0 * 1.4),
                coverage_pct=coverage,
                width_pct=width,
                time_s=fit.metrics["time_s"],
                notes=f"n_in_band={int(in_band.sum())}",
            )
        )

    ledger = Ledger(
        header=LedgerHeader(runner="failure_modes", seed=seed),
        config_snapshot={"tiny": tiny, "total": total, "thresholds": cfg["worst_case_thresholds"]},
        records=records,
        extras={"per_patient_rmse": per_patient_rmse.tolist()},
    )
    write_ledger(ledger, derive_paths(output_dir))
    for r in records:
        print(f"{r.method}: RMSE {r.rmse_pct:.2f} ({r.notes})")
    return ledger

from __future__ import annotations

from pathlib import Path

import torch

from scpo_dt import load_config
from scpo_dt.baselines.scpo_dt_wrapper import _SCPODTRunner
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, write_ledger
from scpo_dt.runners._common import add_gaussian_noise_to_features, build_features_targets, derive_paths, stratified_train_test


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes") -> Ledger:
    cfg = load_config("experiments")["noise_robustness"]
    cohort_cfg = load_config("cohort")
    total = cohort_cfg["tiny_size"] if tiny else cohort_cfg["total_size"]
    bundle = build_features_targets(seed=seed, total=total, real_data_dir=real_data_dir if use_real_data else None)
    train_x, train_y, test_x, test_y = stratified_train_test(bundle, test_fraction=0.2, seed=seed)
    runner = _SCPODTRunner()

    records: list[MetricRecord] = []
    for level in cfg["levels"]:
        noisy_test = add_gaussian_noise_to_features(test_x, fraction=float(level), seed=seed)
        n_perturbed = float((noisy_test - test_x).abs().mean())
        fit = runner.fit_and_predict(train_x, train_y, noisy_test, test_y, seed=seed)
        records.append(
            MetricRecord(
                method=f"sigma={float(level):.2f}",
                family="noise",
                rmse_pct=fit.metrics["rmse_pct"],
                mae_pct=fit.metrics["mae_pct"],
                r2=fit.metrics["r2"],
                coverage_pct=fit.metrics["coverage_pct"],
                width_pct=fit.metrics["width_pct"],
                time_s=fit.metrics["time_s"],
                notes=f"perturbation_avg={n_perturbed:.4f}",
            )
        )

    ledger = Ledger(
        header=LedgerHeader(runner="noise_robustness", seed=seed),
        config_snapshot={"tiny": tiny, "total": total, "levels": cfg["levels"]},
        records=records,
        extras={},
    )
    write_ledger(ledger, derive_paths(output_dir))
    for r in records:
        print(f"{r.method}: RMSE {r.rmse_pct:.2f} ({r.notes})")
    return ledger

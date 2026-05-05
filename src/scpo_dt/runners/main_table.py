from __future__ import annotations

from pathlib import Path

import torch

from scpo_dt import load_config
from scpo_dt.baselines import all_baselines
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, emit_main_table, write_ledger
from scpo_dt.runners._common import aggregate_folds, build_features_targets, cross_validate, derive_paths
from scpo_dt.stats import bootstrap_difference, cohens_d


def _instantiate(name: str):
    from scpo_dt.baselines import get_baseline

    handle = get_baseline(name)
    return handle() if callable(handle) and not hasattr(handle, "spec") else handle()


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes", n_folds: int = 5) -> Ledger:
    cfg = load_config("experiments")["main_table"]
    cohort_cfg = load_config("cohort")
    total = cohort_cfg["tiny_size"] if tiny else cohort_cfg["total_size"]
    bundle = build_features_targets(seed=seed, total=total, real_data_dir=real_data_dir if use_real_data else None)

    methods = list(cfg["methods"])
    available = set(all_baselines())
    methods = [m for m in methods if m in available]

    rmse_per_method: dict[str, list[float]] = {}
    records: list[MetricRecord] = []
    for method in methods:
        instance = _instantiate(method)
        folds = cross_validate(bundle, instance.fit_and_predict, n_folds=n_folds, seed=seed)
        agg = aggregate_folds(folds)
        rmse_per_method[method] = [f.rmse_pct for f in folds]
        records.append(
            MetricRecord(
                method=method,
                family=instance.spec.family,
                rmse_pct=agg["rmse_pct"],
                mae_pct=agg["mae_pct"],
                r2=agg["r2"],
                coverage_pct=agg["coverage_pct"],
                width_pct=agg["width_pct"],
                time_s=agg["time_s"],
                notes=f"sd={agg['rmse_sd']:.3f};folds={agg['n_folds']}",
            )
        )

    extras: dict = {"effect_sizes": {}, "p_values": {}, "rmse_per_method": rmse_per_method}
    if "scpo_dt" in rmse_per_method and len(rmse_per_method["scpo_dt"]) > 1:
        for method, values in rmse_per_method.items():
            if method == "scpo_dt" or len(values) < 2:
                continue
            d = cohens_d(values, rmse_per_method["scpo_dt"])
            point, lo, hi, p = bootstrap_difference(values, rmse_per_method["scpo_dt"], n_resamples=2000, seed=seed)
            extras["effect_sizes"][method] = d
            extras["p_values"][method] = {"point_difference": point, "ci_low": lo, "ci_high": hi, "p": p}

    ledger = Ledger(
        header=LedgerHeader(runner="main_table", seed=seed),
        config_snapshot={"tiny": tiny, "total": total, "methods": methods, "n_folds": n_folds},
        records=records,
        extras=extras,
    )
    target = derive_paths(output_dir)
    write_ledger(ledger, target)
    print(emit_main_table(ledger))
    return ledger

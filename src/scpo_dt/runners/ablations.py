from __future__ import annotations

from pathlib import Path

from scpo_dt import load_config
from scpo_dt.baselines.scpo_dt_wrapper import _SCPODTRunner
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, emit_ablation_table, write_ledger
from scpo_dt.runners._common import aggregate_folds, build_features_targets, cross_validate, derive_paths
from scpo_dt.twin import TwinAblation


_ABLATION_FLAGS = {
    "full_scpo_dt":                  TwinAblation(),
    "wo_deeponet_mlp_surrogate":     TwinAblation(use_deeponet=False),
    "wo_rankl_opg_node_blackbox":    TwinAblation(use_node_corrections=False),
    "wo_cross_physics_coupling":     TwinAblation(use_coupling=False),
    "wo_bifurcation_detector":       TwinAblation(use_bifurcation=False),
    "wo_physics_regime_cp":          TwinAblation(use_physics_regime_cp=False),
    "wo_coupling_and_deeponet":      TwinAblation(use_coupling=False, use_deeponet=False),
    "wo_coupling_and_node":          TwinAblation(use_coupling=False, use_node_corrections=False),
}


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes", n_folds: int = 5) -> Ledger:
    cfg = load_config("experiments")["ablations"]
    cohort_cfg = load_config("cohort")
    total = cohort_cfg["tiny_size"] if tiny else cohort_cfg["total_size"]
    bundle = build_features_targets(seed=seed, total=total, real_data_dir=real_data_dir if use_real_data else None)

    records: list[MetricRecord] = []
    rmse_per_variant: dict[str, list[float]] = {}
    for variant in cfg["variants"]:
        if variant not in _ABLATION_FLAGS:
            continue
        runner = _SCPODTRunner(ablation=_ABLATION_FLAGS[variant], name=variant)
        folds = cross_validate(bundle, runner.fit_and_predict, n_folds=n_folds, seed=seed)
        rmse_per_variant[variant] = [f.rmse_pct for f in folds]
        agg = aggregate_folds(folds)
        records.append(
            MetricRecord(
                method=variant,
                family="Ablation",
                rmse_pct=agg["rmse_pct"],
                mae_pct=agg["mae_pct"],
                r2=agg["r2"],
                coverage_pct=agg["coverage_pct"],
                width_pct=agg["width_pct"],
                time_s=agg["time_s"],
                notes=f"sd={agg['rmse_sd']:.3f};folds={agg['n_folds']}",
            )
        )

    ledger = Ledger(
        header=LedgerHeader(runner="ablations", seed=seed),
        config_snapshot={"tiny": tiny, "total": total, "variants": cfg["variants"], "n_folds": n_folds},
        records=records,
        extras={"rmse_per_variant": rmse_per_variant},
    )
    write_ledger(ledger, derive_paths(output_dir))
    print(emit_ablation_table(ledger))
    return ledger

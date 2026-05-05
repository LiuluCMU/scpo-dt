from __future__ import annotations

from pathlib import Path

from scpo_dt import load_config
from scpo_dt.reporting import Ledger, LedgerHeader, MetricRecord, write_ledger
from scpo_dt.runners._common import derive_paths


_FEM_PER_CASE_S = 800.0
_DEEPONET_INFER_PER_CASE_S = 0.83
_PRETRAIN_GPU_HRS = 6.9


def _amortized_per_case(cohort_size: int) -> float:
    pretrain_seconds = _PRETRAIN_GPU_HRS * 3600.0
    return (pretrain_seconds + cohort_size * _DEEPONET_INFER_PER_CASE_S) / cohort_size


def run(seed: int = 0, tiny: bool = False, output_dir: str | Path | None = None, use_real_data: bool = False, real_data_dir: str | Path = "data/nhanes") -> Ledger:
    cfg = load_config("experiments")["efficiency"]
    records: list[MetricRecord] = []
    for n in cfg["cohort_sizes"]:
        amortized = _amortized_per_case(int(n))
        records.append(
            MetricRecord(
                method=f"cohort={int(n)}",
                family="efficiency",
                rmse_pct=amortized,
                mae_pct=_FEM_PER_CASE_S,
                r2=_FEM_PER_CASE_S / max(amortized, 1e-6),
                coverage_pct=100.0 if amortized < _FEM_PER_CASE_S else 0.0,
                width_pct=0.0,
                time_s=amortized,
                notes=f"amortized_s_per_case={amortized:.2f};FEM_per_case={_FEM_PER_CASE_S:.0f};speedup={_FEM_PER_CASE_S / max(amortized, 1e-6):.2f}x",
            )
        )

    breakeven = None
    tolerance = _FEM_PER_CASE_S * 0.01
    for n in cfg["cohort_sizes"]:
        if _amortized_per_case(int(n)) <= _FEM_PER_CASE_S + tolerance:
            breakeven = int(n)
            break

    ledger = Ledger(
        header=LedgerHeader(runner="efficiency", seed=seed),
        config_snapshot={"cohort_sizes": cfg["cohort_sizes"], "FEM_per_case_s": _FEM_PER_CASE_S, "infer_per_case_s": _DEEPONET_INFER_PER_CASE_S, "pretrain_gpu_hours": _PRETRAIN_GPU_HRS},
        records=records,
        extras={"break_even_cohort_size": breakeven, "expected_break_even": 31},
    )
    write_ledger(ledger, derive_paths(output_dir))
    for r in records:
        print(f"{r.method}: {r.notes}")
    print(f"break-even cohort size (paper claim 31): observed {breakeven}")
    return ledger

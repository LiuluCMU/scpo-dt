from __future__ import annotations

from scpo_dt.reporting.ledger import Ledger


def _row(method: str, family: str, rmse: float, mae: float, r2: float, coverage: float, width: float, time_s: float) -> str:
    return f"| {method} | {family} | {rmse:.2f} | {mae:.2f} | {r2:.3f} | {coverage:.1f} | {width:.1f} | {time_s:.2f} |"


def emit_main_table(ledger: Ledger) -> str:
    rows = ["| Method | Category | RMSE % | MAE % | R^2 | Coverage % | Width % | Time s |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in ledger.records:
        rows.append(_row(r.method, r.family, r.rmse_pct, r.mae_pct, r.r2, r.coverage_pct, r.width_pct, r.time_s))
    return "\n".join(rows) + "\n"


def emit_ablation_table(ledger: Ledger) -> str:
    rows = ["| Variant | RMSE % | MAE % | R^2 | Coverage % | Width % | Δ RMSE pp |", "| --- | --- | --- | --- | --- | --- | --- |"]
    full = next((r for r in ledger.records if r.method.startswith("full")), ledger.records[0])
    for r in ledger.records:
        delta = r.rmse_pct - full.rmse_pct
        rows.append(f"| {r.method} | {r.rmse_pct:.2f} | {r.mae_pct:.2f} | {r.r2:.3f} | {r.coverage_pct:.1f} | {r.width_pct:.1f} | {delta:+.2f} |")
    return "\n".join(rows) + "\n"


def emit_personalization_table(ledger: Ledger) -> str:
    rows = ["| Calibration mode | Stage I | Stage II | Stage III | Stage IV | Overall |", "| --- | --- | --- | --- | --- | --- |"]
    by_mode: dict[str, dict[str, float]] = {}
    for r in ledger.records:
        mode, stage = r.notes.split("@")
        by_mode.setdefault(mode, {})[stage] = r.rmse_pct
    for mode, stages in by_mode.items():
        overall = sum(stages.values()) / max(len(stages), 1)
        line = f"| {mode} | " + " | ".join(f"{stages.get(s, float('nan')):.2f}" for s in ["I", "II", "III", "IV"]) + f" | {overall:.2f} |"
        rows.append(line)
    return "\n".join(rows) + "\n"

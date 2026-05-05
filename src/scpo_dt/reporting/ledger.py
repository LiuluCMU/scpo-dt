from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field


class LedgerHeader(BaseModel):
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    runner: str
    seed: int
    started_unix: float = Field(default_factory=time.time)


class MetricRecord(BaseModel):
    method: str
    family: str
    rmse_pct: float
    mae_pct: float
    r2: float
    coverage_pct: float
    width_pct: float
    time_s: float
    notes: str = ""


class Ledger(BaseModel):
    header: LedgerHeader
    config_snapshot: dict
    records: list[MetricRecord] = Field(default_factory=list)
    extras: dict = Field(default_factory=dict)


def write_ledger(ledger: Ledger, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{ledger.header.runner}-{ledger.header.run_id}.json"
    target.write_text(json.dumps(ledger.model_dump(), indent=2))
    return target

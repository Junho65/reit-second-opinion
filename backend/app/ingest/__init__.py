"""milleans 저장소에 모아 둔 학습 표본과 차입 자료를 DB로 옮긴다. 실행은 `python -m app.ingest`."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.ingest.debts import load_debts
from app.ingest.samples import DEFAULT_COUNTRIES, load_samples

DEFAULT_SOURCE_DIR = Path(os.environ.get("MILLEANS_DATA_DIR") or "C:/pywork/milleans/data")

SAMPLES_PARQUET = Path("datasets/price_pooled_training_dataset.parquet")
DEBT_DIR = Path("reits_info/liabilities/debt")


def load_all(engine: Engine, source_dir: Path = DEFAULT_SOURCE_DIR, *, what: str = "all") -> dict[str, Any]:
    """표본과 차입을 한 트랜잭션으로 적재한다. what은 samples, debts, all 중 하나."""
    loaded: dict[str, Any] = {}
    with Session(engine) as session, session.begin():
        if what in ("samples", "all"):
            loaded["samples"] = len(load_samples(session, source_dir / SAMPLES_PARQUET, DEFAULT_COUNTRIES))
        if what in ("debts", "all"):
            loaded["debts"] = len(load_debts(session, source_dir / DEBT_DIR))
    return loaded

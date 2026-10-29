"""python -m app.ingest [samples|debts|all] [--source-dir 경로]"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_database_url, make_engine
from app.ingest import DEFAULT_SOURCE_DIR, load_all
from app.models import Debt, Reit, Sample


def summarize(engine) -> list[str]:
    lines = []
    with Session(engine) as session:
        lines.append(f"reit: {session.scalar(select(func.count()).select_from(Reit))}곳")
        lines.append("sample (국가, 구분별):")
        for country, kind, n in session.execute(
            select(Sample.country, Sample.deal_type, func.count()).group_by(Sample.country, Sample.deal_type).order_by(Sample.country, Sample.deal_type)
        ):
            lines.append(f"  {country:18s} {kind:12s} {n:4d}")
        total = session.scalar(select(func.count()).select_from(Debt))
        with_rate = session.scalar(select(func.count()).where(Debt.rate_pct.is_not(None)))
        with_maturity = session.scalar(select(func.count()).where(Debt.maturity_date.is_not(None)))
        both = session.scalar(select(func.count()).where(Debt.rate_pct.is_not(None), Debt.maturity_date.is_not(None)))
        drawdown = session.scalar(select(func.count()).where(Debt.drawdown_date.is_not(None)))
        today = dt.date.today()
        due = session.scalar(
            select(func.count()).where(Debt.maturity_date.between(today, today.replace(year=today.year + 1)))
        )
        lines.append(f"debt: {total}건 (금리 {with_rate}, 만기 {with_maturity}, 금리와 만기 모두 {both}, 차입 시점 {drawdown}, 1년 안 만기 {due})")
        for instrument, n in session.execute(select(Debt.instrument, func.count()).group_by(Debt.instrument).order_by(Debt.instrument)):
            lines.append(f"  {instrument:15s} {n:4d}")
        for rate_type, n in session.execute(select(Debt.rate_type, func.count()).group_by(Debt.rate_type).order_by(func.count().desc())):
            lines.append(f"  rate_type={rate_type}: {n}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.ingest")
    parser.add_argument("what", nargs="?", choices=["samples", "debts", "all"], default="all")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR, help="milleans의 data 폴더")
    args = parser.parse_args()

    engine = make_engine()
    print(f"DB: {engine.url.render_as_string(hide_password=True)}")
    print(f"원본: {args.source_dir}")
    loaded = load_all(engine, args.source_dir, what=args.what)
    print("적재:", ", ".join(f"{k} {v}행" for k, v in loaded.items()))
    print("\n".join(summarize(engine)))


if __name__ == "__main__":
    main()

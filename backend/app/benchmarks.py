"""기준금리(ECOS 일별)를 받아 benchmark_rate에 쌓는다. 실행은 `python -m app.benchmarks [--since YYYY-MM-DD]`.

차환 금리의 기준(CD 91일, 국고채 3년과 5년)이고, 차입일 기준금리를 알아야 고정금리 차입의 가산금리를 거꾸로 구할 수 있어
과거 값도 함께 받는다. 같은 날짜는 덮어쓰므로 다시 실행해도 된다.
"""
from __future__ import annotations

import argparse
from datetime import date
from typing import Sequence

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import BenchmarkRate
from app.sources import ecos
from app.sources.http import Fetch, fetch

DEFAULT_SINCE = date(2017, 1, 1)
SOURCE = "ECOS 817Y002"


def collect_benchmarks(
    session: Session, *, since: date, until: date, key: str | None = None, fetcher: Fetch = fetch
) -> dict[str, int]:
    """코드별로 저장한 일수를 돌려준다."""
    saved: dict[str, int] = {}
    for code in ecos.SERIES:
        rows = ecos.daily_rates(code, since, until, key=key, fetcher=fetcher)
        for start in range(0, len(rows), 1000):
            statement = insert(BenchmarkRate).values(
                [{"code": code, "as_of": day, "value_pct": value, "source": SOURCE} for day, value in rows[start : start + 1000]]
            )
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=["code", "as_of"],
                    set_={"value_pct": statement.excluded.value_pct, "source": statement.excluded.source},
                )
            )
        saved[code] = len(rows)
    return saved


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    parser = argparse.ArgumentParser(description="ECOS에서 기준금리(CD, 국고채)를 받아 저장한다")
    parser.add_argument("--since", type=date.fromisoformat, default=DEFAULT_SINCE)
    parser.add_argument("--until", type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)

    with Session(make_engine()) as session, session.begin():
        saved = collect_benchmarks(session, since=args.since, until=args.until)
    for code, count in saved.items():
        print(f"{code}: {count}일 저장")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

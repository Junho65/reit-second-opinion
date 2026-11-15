"""기준금리와 환율을 받아 benchmark_rate, fx_rate에 쌓는다. 실행은 `python -m app.benchmarks [--since YYYY-MM-DD]`.

- 원화 기준금리(ECOS 일별): CD 91일, 국고채 3년과 5년. 차환 금리의 기준이다.
- 외화 기준금리: SOFR(뉴욕 연준 일별), EURIBOR 3개월(유럽중앙은행 월평균), SONIA(영란은행 일별). 외화 차입의 차환 금리 기준이다.
- 환율(ECOS 일별 매매기준율): 달러, 유로, 파운드. 외화 차입 원금을 지금 환율로 원화로 바꿀 때 쓴다.
차입일 기준금리를 알아야 고정금리 차입의 가산금리를 거꾸로 구할 수 있어 과거 값도 함께 받는다. 같은 날짜는 덮어쓰므로 다시 실행해도 된다.
원화 기준금리를 읽지 못하면 오류로 멈추고, 외화 기준금리와 환율은 한 곳이 안 돼도 나머지를 저장한 뒤 문제로 알린다.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Sequence

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import BenchmarkRate, FxRate
from app.sources import ecos, overseas
from app.sources.http import Fetch, SourceError, fetch

DEFAULT_SINCE = date(2017, 1, 1)
SOURCE = "ECOS 817Y002"
FX_SOURCE = "ECOS 731Y001"
# 외화 기준금리: 코드 -> (읽는 함수, 출처 표시). 읽는 함수는 (시작일, 끝일, fetcher=)를 받아 (날짜, %) 목록을 돌려준다.
OVERSEAS: dict[str, tuple[Callable[..., list[tuple[date, float]]], str]] = {
    "SOFR": (overseas.sofr, "NY Fed SOFR"),
    "EURIBOR_3M": (overseas.euribor_3m, "ECB FM EURIBOR3M 월평균"),
    "SONIA": (overseas.sonia, "BoE IUDSOIA"),
}


@dataclass
class Collected:
    saved: dict[str, int] = field(default_factory=dict)  # 코드(환율은 FX_통화) -> 저장한 행 수
    problems: dict[str, str] = field(default_factory=dict)  # 코드 -> 읽지 못한 이유


def _store(session: Session, model, name_column: str, name: str, value_column: str, rows: list[tuple[date, float]], source: str) -> None:
    """(이름, 날짜)가 같은 행은 덮어쓴다."""
    for start in range(0, len(rows), 1000):
        statement = insert(model).values(
            [{name_column: name, "as_of": day, value_column: value, "source": source} for day, value in rows[start : start + 1000]]
        )
        session.execute(
            statement.on_conflict_do_update(
                index_elements=[name_column, "as_of"],
                set_={value_column: statement.excluded[value_column], "source": statement.excluded.source},
            )
        )


def collect_benchmarks(
    session: Session, *, since: date, until: date, key: str | None = None, fetcher: Fetch = fetch
) -> Collected:
    run = Collected()
    for code in ecos.SERIES:  # 원화 기준금리는 읽지 못하면 차환 계산이 안 되므로 오류를 그대로 낸다
        rows = ecos.daily_rates(code, since, until, key=key, fetcher=fetcher)
        _store(session, BenchmarkRate, "code", code, "value_pct", rows, SOURCE)
        run.saved[code] = len(rows)
    for code, (read, source) in OVERSEAS.items():
        try:
            rows = read(since, until, fetcher=fetcher)
        except SourceError as exc:
            run.problems[code] = str(exc)
            continue
        _store(session, BenchmarkRate, "code", code, "value_pct", rows, source)
        run.saved[code] = len(rows)
    for currency in ecos.FX_ITEMS:
        try:
            rows = ecos.daily_fx(currency, since, until, key=key, fetcher=fetcher)
        except SourceError as exc:
            run.problems[f"FX_{currency}"] = str(exc)
            continue
        _store(session, FxRate, "currency", currency, "krw_per_unit", rows, FX_SOURCE)
        run.saved[f"FX_{currency}"] = len(rows)
    return run


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    parser = argparse.ArgumentParser(description="기준금리(원화: ECOS, 외화: SOFR, EURIBOR, SONIA)와 환율을 받아 저장한다")
    parser.add_argument("--since", type=date.fromisoformat, default=DEFAULT_SINCE)
    parser.add_argument("--until", type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)

    with Session(make_engine()) as session, session.begin():
        run = collect_benchmarks(session, since=args.since, until=args.until)
    for code, count in run.saved.items():
        print(f"{code}: {count}일 저장" if code != "EURIBOR_3M" else f"{code}: {count}개월 저장")
    for code, why in run.problems.items():
        print(f"{code}: 읽지 못함 - {why}")
    return 1 if run.problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

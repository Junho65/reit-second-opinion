"""리츠별 시장 입력(종가, 상장주식수, 최근 1회 주당 배당)을 받아 reit_market에 넣는다. 실행은 `python -m app.market`.

- 종목코드: 저장소에 둔 reit_tickers.json(이름 -> 코드). OpenDART 상장사 목록에서 고유번호를 찾는다.
- 종가와 상장주식수: 공공데이터포털 주식시세정보(가장 최근 거래일).
- 주당 배당: OpenDART 사업보고서의 "주당 현금배당금" 중 가장 최근 결산 기. 결산일 간격으로 연간 배당 횟수를 추정한다.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import Reit, ReitMarket
from app.sources import datago, opendart
from app.sources.http import Fetch, SourceError, fetch

TICKERS = Path(__file__).with_name("sources") / "reit_tickers.json"


def load_tickers() -> dict[str, str]:
    return json.loads(TICKERS.read_text(encoding="utf-8"))


@dataclass
class Report:
    saved: list[str] = field(default_factory=list)
    problems: dict[str, str] = field(default_factory=dict)  # 리츠 이름 -> 이유


def collect_market(
    session: Session,
    *,
    today: date,
    fetcher: Fetch = fetch,
    dart_key: str | None = None,
    datago_key: str | None = None,
    names: Sequence[str] | None = None,
) -> Report:
    report = Report()
    tickers = load_tickers()
    corp_by_stock = opendart.corp_codes(key=dart_key, fetcher=fetcher)

    query = select(Reit).order_by(Reit.name)
    if names:
        query = query.where(Reit.name.in_(names))
    for reit in session.scalars(query):
        stock = tickers.get(reit.name)
        if stock is None:
            report.problems[reit.name] = "종목코드를 모른다(reit_tickers.json에 없다)"
            continue
        reit.stock_code = stock
        corp = corp_by_stock.get(stock)
        if corp:
            reit.corp_code = corp

        try:
            quote = datago.latest_quote(stock, today, key=datago_key, fetcher=fetcher)
            dividend = opendart.latest_dividend(corp, today.year, key=dart_key, fetcher=fetcher) if corp else None
        except SourceError as exc:
            report.problems[reit.name] = str(exc)
            continue
        if quote is None:
            report.problems[reit.name] = "최근 2주 안에 거래 자료가 없다"
            continue

        reit.shares_outstanding = quote.listed_shares
        values = {
            "reit_id": reit.id,
            "as_of": quote.as_of,
            "price": quote.close,
            "shares": quote.listed_shares,
            "dps": dividend.dps if dividend else None,
            "dps_period_end": dividend.period_end if dividend else None,
            "periods_per_year": dividend.periods_per_year if dividend else None,
            "sources": {
                "price": "공공데이터포털 주식시세정보(getStockPriceInfo_V2)",
                "dps": "OpenDART 사업보고서 주당 현금배당금(alotMatter)" if dividend else None,
                # 결산일 -> 주당 배당. 최근 배당이 일회성인지 가리는 데 쓴다.
                "dps_history": {day.isoformat(): value for day, value in sorted(dividend.history.items())} if dividend else {},
            },
        }
        statement = insert(ReitMarket).values(**values)
        update = {key: statement.excluded[key] for key in values if key not in ("reit_id", "as_of")}
        session.execute(statement.on_conflict_do_update(index_elements=["reit_id", "as_of"], set_=update))
        report.saved.append(reit.name)
        if dividend is None:
            report.problems[reit.name] = "주당 배당 공시를 찾지 못했다(주가와 주식 수만 저장)"
    return report


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    parser = argparse.ArgumentParser(description="리츠별 종가, 상장주식수, 최근 주당 배당을 받아 저장한다")
    parser.add_argument("--reit", nargs="*", help="이 리츠만(이름)")
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)

    with Session(make_engine()) as session, session.begin():
        report = collect_market(session, today=args.today, names=args.reit)
    print(f"저장 {len(report.saved)}곳")
    for name, why in report.problems.items():
        print(f"  {name}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

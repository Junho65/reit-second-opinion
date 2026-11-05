"""OpenDART 공시를 받아 disclosure에 쌓고, 표준 서식 공시에서 편입 자산과 최신 배당을 뽑는다. 실행은 `python -m app.filings`.

순서: 고유번호 채우기 -> 공시 목록 저장(리츠에 쓸모 있는 종류만) -> 표준 서식 원문을 읽어 disclosure.parsed에 저장 ->
부동산 취득 공시로 asset 채우기 -> 금전배당 결정 공시로 reit_market의 최근 배당 갱신. 같은 명령을 다시 실행해도 된다
(이미 읽은 공시는 다시 받지 않고, 네트워크가 끊겨 못 읽은 것만 다음에 다시 시도한다).

읽는 것은 구조화된 서식 항목뿐이다. 자금차입 공시의 금리와 차입기관은 자유 문장이라 읽지 않고(원문 구절만 힌트로 남김),
debt 표는 이 모듈이 바꾸지 않는다. 차입 목록의 공시 기준일 이후에 나온 자금차입 공시는 refi_batch가 "목록이 최신이 아닐 수 있다"로 알린다.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Sequence

from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app import filing_parsers
from app.market import load_tickers
from app.models import Asset, Disclosure, Reit, ReitMarket
from app.sources import opendart
from app.sources.http import Fetch, SourceError, fetch

DEFAULT_SINCE = date(2025, 1, 1)
DART_VIEW = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo={}"

# 보고서 이름(공백 제거) 안의 글 -> 종류. 위에서부터 먼저 맞는 것을 쓴다. 맞는 게 없는 공시(임원 보고, 주주총회 등)는 저장하지 않는다.
KIND_RULES = (
    ("부동산투자회사자금차입", "borrowing"),
    ("부동산투자회사부동산취득", "acquisition"),
    ("부동산투자회사부동산처분", "disposal"),
    ("부동산투자회사금전배당결정", "dividend_decision"),
    ("유형자산취득결정", "tangible_asset_decision"),
    ("유상증자결정", "equity_offering"),
    ("주요사항보고서", "major"),
    ("사업보고서", "annual"),
    ("반기보고서", "semiannual"),
    ("분기보고서", "quarterly"),
)
PARSERS = {
    "borrowing": filing_parsers.parse_borrowing,
    "acquisition": filing_parsers.parse_acquisition,
    "dividend_decision": filing_parsers.parse_dividend_decision,
}

USAGE_TYPES = (
    ("Office", ("업무",)),
    ("Retail", ("판매", "근린생활", "상가", "소매", "쇼핑")),
    ("Industrial", ("창고", "물류", "공장", "산업", "운수")),
    ("Residential", ("공동주택", "주거", "아파트", "기숙사", "임대주택")),
    ("Lodging", ("숙박", "호텔")),
)


def classify(report_name: str) -> str | None:
    compact = report_name.replace(" ", "")
    return next((kind for text, kind in KIND_RULES if text in compact), None)


def property_type_from_usage(usage: str | None) -> str | None:
    """서식의 용도 글에서 sample과 같은 분류 이름(Office 등)을 고른다. 둘 이상이면 Mixed, 모르면 None."""
    if not usage:
        return None
    found = {name for name, words in USAGE_TYPES if any(word in usage for word in words)}
    if len(found) > 1:
        return "Mixed"
    return next(iter(found), None)


@dataclass
class Report:
    listed: dict[str, int] = field(default_factory=dict)  # 리츠 -> 저장한 공시 수
    parsed: int = 0
    parse_errors: dict[str, str] = field(default_factory=dict)  # 접수번호 -> 읽지 못한 이유(서식이 달라서)
    unreachable: dict[str, str] = field(default_factory=dict)  # 접수번호 -> 받지 못한 이유(다음에 다시 시도)
    assets: int = 0
    skipped_assets: list[str] = field(default_factory=list)
    dividends: list[str] = field(default_factory=list)  # 최근 배당을 갱신한 리츠
    problems: dict[str, str] = field(default_factory=dict)


def ensure_codes(session: Session, *, fetcher: Fetch = fetch, key: str | None = None) -> None:
    """종목코드와 고유번호가 비어 있는 리츠를 채운다(app.market을 먼저 돌렸으면 할 일이 없다)."""
    tickers = load_tickers()
    corp_by_stock = None
    for reit in session.scalars(select(Reit).where((Reit.corp_code.is_(None)) | (Reit.stock_code.is_(None)))):
        stock = tickers.get(reit.name)
        if stock is None:
            continue
        reit.stock_code = stock
        if corp_by_stock is None:
            corp_by_stock = opendart.corp_codes(key=key, fetcher=fetcher)
        reit.corp_code = corp_by_stock.get(stock)


def collect_filings(
    session: Session,
    *,
    since: date,
    until: date,
    fetcher: Fetch = fetch,
    key: str | None = None,
    names: Sequence[str] | None = None,
    report: Report | None = None,
) -> Report:
    report = report or Report()
    query = select(Reit).where(Reit.corp_code.is_not(None)).order_by(Reit.name)
    if names:
        query = query.where(Reit.name.in_(names))
    for reit in session.scalars(query):
        try:
            rows = opendart.list_filings(reit.corp_code, since, until, key=key, fetcher=fetcher)
        except SourceError as exc:
            report.problems[reit.name] = str(exc)
            continue
        values = []
        for row in rows:
            kind = classify(row["report_nm"])
            if kind is None:
                continue
            day = row["rcept_dt"]
            values.append(
                {
                    "rcept_no": row["rcept_no"],
                    "reit_id": reit.id,
                    "report_name": row["report_nm"].strip(),
                    "kind": kind,
                    "filed_at": date(int(day[:4]), int(day[4:6]), int(day[6:8])),
                    "url": DART_VIEW.format(row["rcept_no"]),
                }
            )
        for start in range(0, len(values), 500):
            statement = insert(Disclosure).values(values[start : start + 500])
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=["rcept_no"],
                    set_={c: statement.excluded[c] for c in ("report_name", "kind", "filed_at", "url")},
                )
            )
        report.listed[reit.name] = len(values)
    return report


def parse_filings(
    session: Session,
    *,
    fetcher: Fetch = fetch,
    key: str | None = None,
    names: Sequence[str] | None = None,
    pause: float = 0.1,
    report: Report | None = None,
    retry_errors: bool = False,
) -> Report:
    """아직 읽지 않은 표준 서식 공시의 원문을 받아 항목을 disclosure.parsed에 저장한다.

    retry_errors: 서식을 못 읽어 오류로 남겨 둔 공시도 다시 읽는다(파서를 고친 뒤에 쓴다).
    """
    report = report or Report()
    unread = Disclosure.parsed.is_(None)
    if retry_errors:
        unread = or_(unread, Disclosure.parsed.has_key("error"))
    query = (
        select(Disclosure)
        .join(Reit, Reit.id == Disclosure.reit_id)
        .where(Disclosure.kind.in_(PARSERS), unread)
        .order_by(Disclosure.filed_at, Disclosure.rcept_no)
    )
    if names:
        query = query.where(Reit.name.in_(names))
    for disclosure in session.scalars(query):
        try:
            lines = opendart.document_lines(disclosure.rcept_no, key=key, fetcher=fetcher)
        except SourceError as exc:
            report.unreachable[disclosure.rcept_no] = str(exc)
            continue
        try:
            disclosure.parsed = PARSERS[disclosure.kind](lines)
            report.parsed += 1
        except filing_parsers.ParseError as exc:
            disclosure.parsed = {"error": str(exc)}
            report.parse_errors[disclosure.rcept_no] = str(exc)
        time.sleep(pause)
    return report


def ok_parsed(disclosure: Disclosure) -> dict[str, Any] | None:
    parsed = disclosure.parsed
    return parsed if parsed and "error" not in parsed else None


def derive_assets(session: Session, report: Report | None = None) -> Report:
    """부동산 취득 공시 -> asset. 물건이 하나인 공시만 넣고(취득가액을 나눌 수 없어서), 여럿이면 건너뛴 목록에 남긴다.

    (리츠, 이름)이 같으면 갱신한다. 학습 표본과의 연결(sample_id)과 감정가는 건드리지 않는다.
    """
    report = report or Report()
    disclosures = session.scalars(
        select(Disclosure).where(Disclosure.kind == "acquisition", Disclosure.parsed.is_not(None)).order_by(Disclosure.filed_at, Disclosure.rcept_no)
    )
    for disclosure in disclosures:
        parsed = ok_parsed(disclosure)
        if parsed is None:
            continue
        if parsed["multiple"]:
            report.skipped_assets.append(f"{disclosure.rcept_no}: 한 공시에 물건이 여럿이라 취득가액을 나눌 수 없다")
            continue
        asset = parsed["assets"][0]
        planned = parsed["planned_date"] or parsed["decided_date"]
        values = {
            "reit_id": disclosure.reit_id,
            "name": asset["name"],
            "address": asset["address"],
            "country": "Republic of Korea",
            "property_type": property_type_from_usage(parsed["usage"]),
            "acquisition_price": parsed["price_million_krw"] * 1e6,
            "currency": "KRW",
            "acquired_at": date.fromisoformat(planned) if planned else None,
            "disclosure_id": disclosure.id,
        }
        statement = insert(Asset).values(**values)
        update = {key: statement.excluded[key] for key in values if key not in ("reit_id", "name")}
        session.execute(statement.on_conflict_do_update(index_elements=["reit_id", "name"], set_=update))
        report.assets += 1
    return report


def apply_dividend_decisions(session: Session, report: Report | None = None) -> Report:
    """금전배당 결정 공시가 reit_market의 최근 배당보다 새로우면(배당기준일이 늦으면) 그 값으로 갱신한다.

    사업보고서의 주당 배당은 결산 뒤 몇 달이 지나야 나와서, 이사회가 막 결정한 배당이 더 최신이다.
    결산일이 같은 기는 감사 뒤 값(사업보고서)을 그대로 둔다. 배당 이력은 공시 값까지 합쳐 일회성 배당을 가리는 데 쓴다.
    """
    report = report or Report()
    for reit in session.scalars(select(Reit).order_by(Reit.name)):
        market = session.scalar(select(ReitMarket).where(ReitMarket.reit_id == reit.id).order_by(ReitMarket.as_of.desc()).limit(1))
        if market is None:
            continue
        decisions = []
        for disclosure in session.scalars(select(Disclosure).where(Disclosure.reit_id == reit.id, Disclosure.kind == "dividend_decision")):
            parsed = ok_parsed(disclosure)
            if parsed:
                decisions.append((parsed["record_date"], disclosure.filed_at, disclosure, parsed))
        if not decisions:
            continue
        decisions.sort(key=lambda item: (item[0], item[1]))
        newest_date, _, disclosure, newest = decisions[-1]

        sources = dict(market.sources or {})
        history = dict(sources.get("dps_history", {}))
        for record_date, _, _, parsed in decisions:
            history.setdefault(record_date, parsed["dps_common"])
        sources["dps_history"] = history

        record = date.fromisoformat(newest_date)
        if market.dps_period_end is None or record > market.dps_period_end:
            market.dps = newest["dps_common"]
            market.dps_period_end = record
            if newest["periods_per_year"]:
                market.periods_per_year = newest["periods_per_year"]
            sources["dps"] = f"거래소 공시 부동산투자회사 금전배당 결정({disclosure.rcept_no}, 배당기준일 {newest_date})"
            report.dividends.append(reit.name)
        market.sources = sources
    return report


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    parser = argparse.ArgumentParser(description="OpenDART 공시를 받아 편입 자산과 최신 배당을 갱신한다")
    parser.add_argument("--since", type=date.fromisoformat, default=DEFAULT_SINCE)
    parser.add_argument("--until", type=date.fromisoformat, default=date.today())
    parser.add_argument("--reit", nargs="*", help="이 리츠만(이름)")
    parser.add_argument("--retry-errors", action="store_true", help="서식을 못 읽어 오류로 남은 공시도 다시 읽는다")
    args = parser.parse_args(argv)

    report = Report()
    with Session(make_engine()) as session, session.begin():
        ensure_codes(session)
        collect_filings(session, since=args.since, until=args.until, names=args.reit, report=report)
    print(f"공시 목록: {len(report.listed)}곳, {sum(report.listed.values())}건 저장")
    with Session(make_engine()) as session, session.begin():
        parse_filings(session, names=args.reit, report=report, retry_errors=args.retry_errors)
        derive_assets(session, report)
        apply_dividend_decisions(session, report)
    print(f"원문 읽음 {report.parsed}건, 서식이 달라 못 읽음 {len(report.parse_errors)}건, 받지 못함 {len(report.unreachable)}건")
    print(f"편입 자산 {report.assets}건 반영, 최근 배당 갱신 {len(report.dividends)}곳")
    for label, items in (("못 읽음", report.parse_errors), ("받지 못함", report.unreachable), ("리츠 오류", report.problems)):
        for key, why in items.items():
            print(f"  {label} {key}: {why}")
    for note in report.skipped_assets:
        print(f"  건너뜀 {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

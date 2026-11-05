"""공시 수집: 목록 저장 -> 표준 서식 파싱 -> 편입 자산, 최신 배당, 신규 차입 알림. 가짜 OpenDART 응답과 임시 Postgres로 확인한다."""
import html
import io
import json
import zipfile
from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.filings import (
    Report,
    apply_dividend_decisions,
    classify,
    collect_filings,
    derive_assets,
    parse_filings,
    property_type_from_usage,
)
from app.models import Asset, Disclosure, RefiCache, Reit, ReitMarket
from app.refi_batch import compute_refinancing
from app.sources.http import SourceError
from test_filing_parsers import ACQUISITION_SAMSUNG, BORROWING_KORAMCO, DIVIDEND_SK
from test_refinancing_batch import SNAPSHOT, TODAY, add_rates, add_reit


def document_zip(lines):
    xml = "<DOCUMENT>" + "".join(f"<P>{html.escape(line)}</P>" for line in lines) + "</DOCUMENT>"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("document.xml", xml)
    return buffer.getvalue()


def row(rcept_no, name, day="20261102"):
    return {"rcept_no": rcept_no, "report_nm": name, "rcept_dt": day, "corp_name": "테스트리츠"}


def make_fetcher(listing=None, documents=None, down=()):
    """list.json과 document.xml에 답하는 가짜. down에 든 접수번호는 받기에 실패한다."""
    documents = documents or {}

    def fetcher(url, params):
        if url.endswith("list.json"):
            rows = listing or []
            return json.dumps({"status": "000" if rows else "013", "total_page": 1, "list": rows}).encode()
        if url.endswith("document.xml"):
            if params["rcept_no"] in down:
                raise SourceError("opendart.fss.or.kr 응답 오류 504")
            return document_zip(documents[params["rcept_no"]])
        raise AssertionError(url)

    return fetcher


@pytest.mark.parametrize(
    "name, kind",
    [
        ("부동산투자회사자금차입", "borrowing"),
        ("[기재정정]부동산투자회사자금차입", "borrowing"),
        ("부동산투자회사 부동산 취득", "acquisition"),
        ("부동산투자회사부동산처분", "disposal"),
        ("부동산투자회사금전배당결정", "dividend_decision"),
        ("현금ㆍ현물배당을위한주주명부폐쇄결정", None),
        ("임원ㆍ주요주주특정증권등소유상황보고서", None),
        ("사업보고서 (2025.12)", "annual"),
        ("반기보고서 (2026.06)", "semiannual"),
        ("주요사항보고서(유상증자결정)", "equity_offering"),
        ("기타경영사항(자율공시)", None),
    ],
)
def test_classify_keeps_only_filings_that_matter_for_a_reit(name, kind):
    assert classify(name) == kind


@pytest.mark.parametrize(
    "usage, expected",
    [("업무시설", "Office"), ("판매시설", "Retail"), ("창고시설(물류센터)", "Industrial"), ("공동주택", "Residential"),
     ("업무시설, 판매시설", "Mixed"), ("특수시설", None), (None, None)],
)
def test_property_type_follows_the_sample_taxonomy(usage, expected):
    assert property_type_from_usage(usage) == expected


@pytest.fixture
def reit_session(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = Reit(name="테스트리츠", corp_code="00000001", stock_code="000001")
        session.add(reit)
    return migrated_engine


def test_collect_filings_stores_only_relevant_kinds_and_can_run_again(reit_session):
    listing = [row("20261102000001", "부동산투자회사자금차입"), row("20261102000002", "임원ㆍ주요주주특정증권등소유상황보고서"),
               row("20261103000003", "부동산투자회사금전배당결정", "20261103")]
    for _ in range(2):
        with Session(reit_session) as session, session.begin():
            report = collect_filings(session, since=date(2025, 1, 1), until=TODAY, key="K", fetcher=make_fetcher(listing))
    assert report.listed == {"테스트리츠": 2}
    with Session(reit_session) as session:
        rows = session.scalars(select(Disclosure).order_by(Disclosure.rcept_no)).all()
        assert [(r.kind, r.filed_at) for r in rows] == [("borrowing", date(2026, 11, 2)), ("dividend_decision", date(2026, 11, 3))]
        assert rows[0].url.endswith("rcpNo=20261102000001") and rows[0].parsed is None


def seed_disclosures(engine, *items):
    with Session(engine) as session, session.begin():
        reit = session.scalar(select(Reit))
        for rcept_no, kind, day in items:
            session.add(Disclosure(rcept_no=rcept_no, reit_id=reit.id, report_name=kind, kind=kind, filed_at=day, url="u"))


def test_parse_filings_stores_fields_marks_unreadable_forms_and_retries_unreachable_ones(reit_session):
    seed_disclosures(
        reit_session,
        ("A1", "dividend_decision", date(2026, 11, 4)),
        ("A2", "acquisition", date(2026, 7, 7)),
        ("A3", "borrowing", date(2026, 10, 16)),
        ("A4", "borrowing", date(2026, 10, 17)),  # 서식이 달라 못 읽는다
        ("A5", "borrowing", date(2026, 10, 18)),  # 받지 못한다
        ("A6", "disposal", date(2026, 10, 26)),  # 읽는 서식이 아니다
    )
    documents = {"A1": DIVIDEND_SK, "A2": ACQUISITION_SAMSUNG, "A3": BORROWING_KORAMCO, "A4": ["회사/이상한 서식/(2026.10.17)", "내용 없음"]}
    with Session(reit_session) as session, session.begin():
        report = parse_filings(session, key="K", fetcher=make_fetcher(documents=documents, down={"A5"}), pause=0)
    assert report.parsed == 3 and list(report.parse_errors) == ["A4"] and list(report.unreachable) == ["A5"]

    with Session(reit_session) as session:
        parsed = {d.rcept_no: d.parsed for d in session.scalars(select(Disclosure))}
    assert parsed["A1"]["dps_common"] == 72.0 and parsed["A2"]["price_million_krw"] == 163000.0
    assert parsed["A3"]["amount_krw"] == 14e9 and "error" in parsed["A4"]
    assert parsed["A5"] is None and parsed["A6"] is None  # 받지 못한 것은 다음에 다시, 읽지 않는 서식은 그대로

    # 다시 돌리면 이미 읽은 것은 받지 않는다(A4도 서식 오류로 기록돼 다시 받지 않는다). 받지 못했던 A5만 시도한다.
    asked = []

    def counting(url, params):
        asked.append(params.get("rcept_no"))
        return make_fetcher(documents={"A5": BORROWING_KORAMCO})(url, params)

    with Session(reit_session) as session, session.begin():
        parse_filings(session, key="K", fetcher=counting, pause=0)
    assert asked == ["A5"]


def parsed_disclosure(engine, rcept_no, kind, day, parsed):
    with Session(engine) as session, session.begin():
        reit = session.scalar(select(Reit))
        session.add(Disclosure(rcept_no=rcept_no, reit_id=reit.id, report_name=kind, kind=kind, filed_at=day, url="u", parsed=parsed))


ACQ = {"form": "acquisition", "assets": [{"name": "에이원타워 당산", "address": "서울특별시 영등포구 당산동4가 38-1"}], "multiple": False,
       "price_million_krw": 163000.0, "land_area_m2": 1852.0, "floor_area_m2": 24531.0, "usage": "업무시설",
       "planned_date": "2026-08-13", "decided_date": "2026-07-07"}


def test_derive_assets_fills_the_asset_table_and_keeps_manual_fields_on_update(reit_session):
    parsed_disclosure(reit_session, "B1", "acquisition", date(2026, 7, 7), ACQ)
    with Session(reit_session) as session, session.begin():
        report = derive_assets(session)
    assert report.assets == 1
    with Session(reit_session) as session, session.begin():
        asset = session.scalar(select(Asset))
        assert (asset.name, asset.address, asset.property_type, asset.currency, asset.country) == (
            "에이원타워 당산", "서울특별시 영등포구 당산동4가 38-1", "Office", "KRW", "Republic of Korea")
        assert asset.acquisition_price == Decimal("163000000000.00") and asset.acquired_at == date(2026, 8, 13)
        assert asset.disclosure_id is not None
        asset.appraisal_value = Decimal("170000000000")  # 사람이 넣은 값

    parsed_disclosure(reit_session, "B2", "acquisition", date(2026, 7, 20), {**ACQ, "price_million_krw": 165000.0})  # 정정된 취득가액
    with Session(reit_session) as session, session.begin():
        derive_assets(session)
    with Session(reit_session) as session:
        assets = session.scalars(select(Asset)).all()
        assert len(assets) == 1 and assets[0].acquisition_price == Decimal("165000000000.00")
        assert assets[0].appraisal_value == Decimal("170000000000.00")


def test_an_acquisition_of_several_assets_or_an_unreadable_one_is_not_turned_into_an_asset(reit_session):
    parsed_disclosure(reit_session, "C1", "acquisition", date(2026, 7, 7), {**ACQ, "multiple": True})
    parsed_disclosure(reit_session, "C2", "acquisition", date(2026, 7, 8), {"error": "취득가액을 찾지 못했다"})
    with Session(reit_session) as session, session.begin():
        report = derive_assets(session)
    assert report.assets == 0 and len(report.skipped_assets) == 1
    with Session(reit_session) as session:
        assert session.scalar(select(Asset)) is None


def add_market(engine, **kw):
    values = dict(price=4950, shares=301017620, dps=68, dps_period_end=date(2026, 6, 30), periods_per_year=4,
                  sources={"dps_history": {"2026-03-31": 68.0, "2026-06-30": 68.0}})
    values.update(kw)
    with Session(engine) as session, session.begin():
        session.add(ReitMarket(reit_id=session.scalar(select(Reit)).id, as_of=date(2026, 11, 4), **values))


DIV = {"form": "dividend_decision", "dps_common": 72.0, "record_date": "2026-09-30", "periods_per_year": 4}


def test_a_newer_dividend_decision_replaces_the_latest_dividend(reit_session):
    add_market(reit_session)
    parsed_disclosure(reit_session, "D1", "dividend_decision", date(2026, 11, 4), DIV)
    with Session(reit_session) as session, session.begin():
        report = apply_dividend_decisions(session)
    assert report.dividends == ["테스트리츠"]
    with Session(reit_session) as session:
        market = session.scalar(select(ReitMarket))
        assert (float(market.dps), market.dps_period_end, market.periods_per_year) == (72.0, date(2026, 9, 30), 4)
        assert market.sources["dps_history"]["2026-09-30"] == 72.0 and market.sources["dps_history"]["2026-06-30"] == 68.0
        assert "D1" in market.sources["dps"]


def test_a_dividend_decision_for_the_same_or_an_earlier_period_leaves_the_audited_value(reit_session):
    add_market(reit_session)
    parsed_disclosure(reit_session, "D2", "dividend_decision", date(2026, 8, 10), {**DIV, "record_date": "2026-06-30", "dps_common": 70.0})
    with Session(reit_session) as session, session.begin():
        report = apply_dividend_decisions(session)
    assert report.dividends == []
    with Session(reit_session) as session:
        assert float(session.scalar(select(ReitMarket)).dps) == 68.0


def test_a_decision_with_no_dividend_makes_the_latest_dividend_unknown(reit_session):
    add_market(reit_session)
    parsed_disclosure(reit_session, "D3", "dividend_decision", date(2026, 11, 4), {**DIV, "dps_common": None})
    with Session(reit_session) as session, session.begin():
        apply_dividend_decisions(session)
    with Session(reit_session) as session:
        assert session.scalar(select(ReitMarket)).dps is None


def test_borrowings_filed_after_the_debt_snapshot_are_listed_in_the_refinancing_assumptions(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        reit_id = reit.id
        session.add_all(
            [
                Disclosure(rcept_no="E1", reit_id=reit_id, report_name="부동산투자회사자금차입", kind="borrowing", filed_at=date(2026, 5, 1), url="u1",
                           parsed={"amount_krw": 1e9, "maturity_date": "2027-01-01"}),  # 공시 기준일(2026-06-30) 이전이라 이미 목록에 있다고 본다
                Disclosure(rcept_no="E2", reit_id=reit_id, report_name="[기재정정]부동산투자회사자금차입", kind="borrowing", filed_at=date(2026, 10, 16), url="u2",
                           parsed={"amount_krw": 14e9, "drawdown_date": "2026-10-16", "maturity_date": "2028-10-16", "purpose": "유동성 확보",
                                   "rate_hint": "발행금리: 연 6.0%", "correction": True}),
                Disclosure(rcept_no="E3", reit_id=reit_id, report_name="부동산투자회사자금차입", kind="borrowing", filed_at=date(2026, 10, 20), url="u3",
                           parsed={"error": "차입금액을 찾지 못했다"}),
            ]
        )
        compute_refinancing(session, today=TODAY)
    with Session(migrated_engine) as session:
        assumptions = session.scalar(select(RefiCache).where(RefiCache.shift_pct == 0)).assumptions
    newer = assumptions["newer_borrowings"]
    assert [n["filed_at"] for n in newer] == ["2026-10-16", "2026-10-20"]
    assert newer[0]["amount_krw"] == 14e9 and newer[0]["correction"] is True and newer[0]["rate_hint"] == "발행금리: 연 6.0%"
    assert newer[1]["amount_krw"] is None and newer[1]["url"] == "u3"  # 읽지 못한 공시도 원문 링크와 함께 알린다
    assert any("공시 기준일(2026-06-30) 이후 자금차입 공시가 2건" in note for note in assumptions["notes"])
    assert SNAPSHOT == date(2026, 6, 30)

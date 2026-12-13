"""차환 후 배당: 수집 저장 -> refi_cache -> GET /refinancing. 임시 Postgres에서 확인한다.

값은 손으로 계산할 수 있게 정했다. 변동금리 대출 1,000억 원(CD + 1.00%p)을 공시 기준일 CD 3.0%에서 지금 CD 3.5%로 갈아타면
금리 4.0% -> 4.5%라 연 이자가 5억 원 늘고, 1억 주에 반기 배당이면 주당 2.5원이 준다.
"""
import io
import json
import zipfile
from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.benchmarks import collect_benchmarks
from app.db import get_session
from app.main import app
from app.market import collect_market
from app.models import BenchmarkRate, Debt, FxRate, OwnershipEdge, OwnershipEntity, RefiCache, Reit, ReitMarket
from app.refi_batch import MissingBenchmarks, compute_refinancing, excluded_summary
from app.refinancing import latest_refinancing
from app.sources import overseas
from app.sources.http import SourceError

TODAY = date(2026, 11, 5)
SNAPSHOT = date(2026, 6, 30)


def add_rates(session, cd_now=3.5):
    for code, day, value in [
        ("CD_91D", SNAPSHOT, 3.0), ("CD_91D", TODAY, cd_now), ("KTB_3Y", TODAY, 3.7), ("KTB_5Y", TODAY, 3.8),
    ]:
        session.add(BenchmarkRate(code=code, as_of=day, value_pct=value, source="test"))


def add_reit(session, name="테스트리츠", *, market=True, **market_kw):
    reit = Reit(name=name)
    session.add(reit)
    session.flush()
    session.add(
        Debt(reit_id=reit.id, instrument="loan", lender="A은행", rate_type="floating", benchmark_index="CD_91D", spread_pct=1.0,
             amount_million_krw=100000, maturity_date=date(2027, 3, 1), snapshot_as_of=SNAPSHOT)
    )
    if market:
        values = dict(price=2000, shares=100_000_000, dps=100, dps_period_end=date(2026, 6, 30), periods_per_year=2,
                      sources={"dps_history": {"2026-03-31": 100, "2026-06-30": 100}})
        values.update(market_kw)
        session.add(ReitMarket(reit_id=reit.id, as_of=date(2026, 11, 4), **values))
    return reit


@pytest.fixture
def seeded(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        add_reit(session)
    return migrated_engine


def rows_by_shift(engine):
    with Session(engine) as session:
        return {float(r.shift_pct): r for r in session.scalars(select(RefiCache))}


def test_dividend_range_matches_the_hand_calculation(seeded):
    with Session(seeded) as session, session.begin():
        run = compute_refinancing(session, today=TODAY)
    assert run.stored == {"테스트리츠": 3}

    rows = rows_by_shift(seeded)
    base = rows[0.0]
    assert float(base.extra_interest_low) == pytest.approx(5e8) and float(base.extra_interest_high) == pytest.approx(5e8)
    assert float(base.dps_low) == pytest.approx(97.5) and float(base.dps_high) == pytest.approx(97.5)
    # 주가 배수 2,000 / (100 x 2) = 10배 -> 97.5 x 2 x 10
    assert float(base.price_low) == pytest.approx(1950.0)
    assert base.as_of == TODAY
    # 기준금리가 1%p 더 오르면 이자 증가 15억, 주당 7.5원 감소. 1%p 내리면 이자 5억 감소.
    assert float(rows[1.0].dps_low) == pytest.approx(92.5)
    assert float(rows[-1.0].extra_interest_low) == pytest.approx(-5e8) and float(rows[-1.0].dps_low) == pytest.approx(102.5)


def test_assumptions_record_the_inputs_the_screen_will_show(seeded):
    with Session(seeded) as session, session.begin():
        compute_refinancing(session, today=TODAY)
    assumptions = rows_by_shift(seeded)[0.0].assumptions
    assert assumptions["benchmarks"]["CD_91D"] == {"value_pct": 3.5, "as_of": "2026-11-05"}
    assert assumptions["snapshot_as_of"] == "2026-06-30"
    assert assumptions["loans"][0]["current_rate_pct"] == pytest.approx(4.0)
    assert assumptions["loans"][0]["spread_basis"] == "공시된 가산금리"
    assert assumptions["market"]["usable"] is True and assumptions["market"]["periods_per_year"] == 2
    assert assumptions["horizon"] == {"from": "2026-11-05", "to": "2027-11-05"}


def test_recomputing_replaces_the_rows(seeded):
    for _ in range(2):
        with Session(seeded) as session, session.begin():
            compute_refinancing(session, today=TODAY)
    assert len(rows_by_shift(seeded)) == 3
    with Session(seeded) as session:
        assert len(session.scalars(select(RefiCache)).all()) == 3


def test_without_market_inputs_only_the_extra_interest_is_stored(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        add_reit(session, market=False)
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    assert float(base.extra_interest_low) == pytest.approx(5e8)
    assert base.dps_low is None and base.price_low is None
    assert "시장 입력" in base.assumptions["notes"][0]


@pytest.mark.parametrize(
    "market_kw, note",
    [
        ({"dps": 400}, "일회성"),  # 직전 기(100원)의 3배를 넘는다
        ({"dps": None}, "배당이 없거나"),
        ({"dps": 0}, "0이라"),
        ({"periods_per_year": None}, "배당 주기를 알 수 없어"),
    ],
)
def test_a_dividend_that_cannot_be_trusted_is_left_out_with_a_reason(migrated_engine, market_kw, note):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        add_reit(session, **market_kw)
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    assert base.dps_low is None and float(base.extra_interest_low) == pytest.approx(5e8)
    assert any(note in n for n in base.assumptions["notes"])


def test_a_very_high_yield_only_warns(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        add_reit(session, price=500)  # 연 환산 수익률 40%
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    assert base.dps_low is not None
    assert any("수익률이 40%로 높다" in n for n in base.assumptions["notes"])


def test_only_the_latest_snapshot_of_a_reit_is_used(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        session.add(  # 더 오래된 기준일의 큰 차입은 무시돼야 한다
            Debt(reit_id=reit.id, instrument="loan", rate_type="floating", benchmark_index="CD_91D", spread_pct=1.0,
                 amount_million_krw=900000, maturity_date=date(2027, 3, 1), snapshot_as_of=date(2026, 3, 31))
        )
        compute_refinancing(session, today=TODAY)
    assert float(rows_by_shift(migrated_engine)[0.0].extra_interest_low) == pytest.approx(5e8)


def test_a_reit_without_debts_is_skipped_and_missing_benchmarks_are_reported(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        session.add(Reit(name="차입없는리츠"))
        add_reit(session)
    with Session(migrated_engine) as session, session.begin():
        with pytest.raises(MissingBenchmarks):
            compute_refinancing(session, today=TODAY)
        add_rates(session)
        run = compute_refinancing(session, today=TODAY)
    assert run.skipped == {"차입없는리츠": "공시 차입 자료가 없다"}


# --- 외화 차입과 연결 대상이 아닌 차입 ------------------------------------------------------------------------


def add_overseas_inputs(session):
    session.add(BenchmarkRate(code="SOFR", as_of=TODAY, value_pct=3.9, source="test"))
    session.add(FxRate(currency="USD", as_of=TODAY, krw_per_unit=1350, source="test"))


def usd_debts(reit, **kw):
    """달러 고정금리 대출(1년 안에 만기, 1억 달러, 3.6%)과, 가산금리 표본이 되는 달러 변동금리 대출(만기는 먼 2029년, 가산금리 1.6%p)."""
    fixed = dict(reit_id=reit.id, instrument="loan", lender="해외대주", original_currency="USD", amount_original=100_000_000,
                 amount_million_krw=140000, rate_type="fixed", rate_pct=3.6, maturity_date=date(2027, 3, 1), snapshot_as_of=SNAPSHOT)
    fixed.update(kw)
    sample = dict(reit_id=reit.id, instrument="loan", lender="표본대주", original_currency="USD", amount_original=50_000_000,
                  amount_million_krw=70000, rate_type="floating", spread_pct=1.6, maturity_date=date(2029, 3, 1), snapshot_as_of=SNAPSHOT)
    return [Debt(**fixed), Debt(**sample)]


def test_a_foreign_loan_is_converted_at_the_current_rate_and_follows_its_currency_benchmark(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        add_overseas_inputs(session)
        reit = add_reit(session)
        session.add_all(usd_debts(reit))
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    # 원화 대출 1,000억 원 4.0% -> 4.5%(5억 원)에 더해, 1억 달러 x 1,350원 = 1,350억 원이 3.6% -> SOFR 3.9 + 1.6 = 5.5%(25.65억 원)
    assert float(base.extra_interest_low) == pytest.approx(5e8 + 100e6 * 1350 * 1.9 / 100)
    assumptions = base.assumptions
    assert assumptions["fx"] == {"USD": {"krw_per_unit": 1350.0, "as_of": "2026-11-05"}}
    assert assumptions["benchmarks"]["SOFR"] == {"value_pct": 3.9, "as_of": "2026-11-05"}
    usd = [loan for loan in assumptions["loans"] if loan["currency"] == "USD"][0]
    assert (usd["benchmark"], usd["principal_krw"], usd["fx_krw_per_unit"], usd["amount_original"]) == ("SOFR", 135e9, 1350.0, 100e6)
    assert any("외화 차입 1건" in note and "금리 헤지(스왑)는 반영하지 못했다" in note for note in assumptions["notes"])
    assert any("고정금리 차입은 공시된 금리를 총금리로 봤다" in note for note in assumptions["notes"])


def test_a_foreign_loan_is_left_out_with_a_reason_when_its_benchmark_has_not_been_collected(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        session.add_all(usd_debts(reit))
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    assert float(base.extra_interest_low) == pytest.approx(5e8)  # 원화 대출만
    reasons = [e["reason"] for e in base.assumptions["excluded"]]
    assert any("SOFR의 지금 값이 없다" in reason for reason in reasons)
    assert base.assumptions["fx"] == {}


def add_structure(session, reit, *, share=0.4, match=("펀드A",)):
    """리츠 -> 펀드A(share). 펀드A의 차입은 debt.matched_assets에 '펀드A'가 적힌 연결 대상이 아닌 차입이다."""
    root = OwnershipEntity(key="reit:00000001", name=reit.name, label=reit.name, kind="reit", reit_id=reit.id, origin="dart")
    fund = OwnershipEntity(key="name:펀드A", name="펀드A", label="펀드A", kind="fund", origin="curated", debt_reit_id=reit.id, debt_match=list(match))
    session.add_all([root, fund])
    session.flush()
    session.add(OwnershipEdge(owner_id=root.id, owned_id=fund.id, share=share, basis="units", origin="curated"))


def lookthrough_debt(reit, **kw):
    values = dict(reit_id=reit.id, instrument="loan", lender="펀드대주", rate_type="floating", benchmark_index="CD_91D", spread_pct=1.0,
                  amount_million_krw=100000, maturity_date=date(2027, 3, 1), snapshot_as_of=SNAPSHOT, lookthrough_only=True,
                  consolidation_scope="non_consolidated_lookthrough", matched_assets=["펀드A"])
    values.update(kw)
    return Debt(**values)


def test_a_lookthrough_debt_enters_with_the_effective_share_from_the_ownership_graph(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        add_structure(session, reit)
        session.add(lookthrough_debt(reit))
        session.add(lookthrough_debt(reit, matched_assets=["지분구조에없는자산"], lender="붙을곳없는대주"))
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    assert float(base.extra_interest_low) == pytest.approx(5e8 + 0.4 * 5e8)  # 연결 대출 5억 + 펀드 대출 5억 x 지분 40%
    shown = [loan for loan in base.assumptions["loans"] if loan["share"] < 1][0]
    # 계산에는 정밀한 지분을 저장하고, 화면에 나가는 문구에는 정수 %만 적는다
    assert shown["share"] == pytest.approx(0.4) and shown["principal_krw"] == 100000e6 and "펀드A의 실질 지분 40% 만큼만" in shown["share_basis"]
    excluded = base.assumptions["excluded"]
    assert len(excluded) == 1 and "지분 구조에서 찾지 못했다" in excluded[0]["reason"]
    assert any("실질 지분만큼만" in note for note in base.assumptions["notes"])
    assert any("1건(원금 합계 1,000억 원)은 아래 이유로 계산에서 뺐다" in note for note in base.assumptions["notes"])


def test_a_reit_without_an_ownership_structure_keeps_its_lookthrough_debt_out_with_the_reason(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        session.add(lookthrough_debt(reit))
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    assert float(base.extra_interest_low) == pytest.approx(5e8)
    assert "지분 구조를 아직 적지 않아" in base.assumptions["excluded"][0]["reason"]
    assert any("계산에서 뺐다" in note for note in base.assumptions["notes"])


def test_a_loan_without_a_known_amount_is_named_in_the_left_out_note(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        session.add(lookthrough_debt(reit))
        session.add(lookthrough_debt(reit, lender="금액모름대주", amount_million_krw=None))
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    note = next(n for n in base.assumptions["notes"] if "계산에서 뺐다" in n)
    assert "2건" in note and "금액을 모르는 차입 포함" in note


def excluded(reason, principal):
    return {"name": "차입", "reason": reason, "principal_krw": principal, "currency": "KRW"}


@pytest.mark.parametrize(
    "items, expected",
    [
        ([excluded("현재 금리를 알 수 없다", 100e9)], "1년 안 만기 차입 1건(원금 합계 1,000억 원)"),
        ([excluded("만기를 알 수 없다", 50e9), excluded("만기를 알 수 없다", None)], "만기를 알 수 없는 차입 2건(원금 합계 500억 원, 금액을 모르는 차입 포함)"),
        (
            [excluded("현재 금리를 알 수 없다", 100e9), excluded("만기를 알 수 없다", 50e9), excluded("가산금리를 추정할 근거가 없다", 20e9)],
            "1년 안 만기 차입 2건(원금 합계 1,200억 원)과 만기를 알 수 없는 차입 1건(원금 합계 500억 원)",
        ),
        ([excluded("만기를 알 수 없다", None)], "만기를 알 수 없는 차입 1건(금액 알 수 없음)"),
    ],
)
def test_the_left_out_note_separates_unknown_maturities_from_debts_due_within_a_year(items, expected):
    assert excluded_summary(items) == expected


def test_a_debt_without_a_maturity_is_not_called_due_within_a_year_in_the_note(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        session.add(Debt(reit_id=reit.id, instrument="loan", lender="B은행", spread_pct=1.0, amount_million_krw=100000, snapshot_as_of=SNAPSHOT))
        compute_refinancing(session, today=TODAY)
    base = rows_by_shift(migrated_engine)[0.0]
    note = next(n for n in base.assumptions["notes"] if "계산에서 뺐다" in n)
    assert note.startswith("만기를 알 수 없는 차입 1건(원금 합계 1,000억 원)은") and "1년 안 만기" not in note


# --- 수집 -----------------------------------------------------------------------------------------------


def sources(*, down=()):
    """ECOS(원화 금리, 환율), 뉴욕 연준, 유럽중앙은행, 영란은행을 흉내 내는 가짜 fetch. down에 든 주소 조각이 있으면 그 곳은 오류를 낸다."""

    def fetcher(url, params):
        for part in down:
            if part in url:
                raise SourceError(f"{part} 응답 오류 403", 403)
        if "ecos.bok.or.kr" in url:
            table, item = url.split("/")[-5], url.rsplit("/", 1)[1]
            value = {("817Y002", "010502000"): "3.34", ("817Y002", "010200000"): "3.70", ("817Y002", "010200001"): "3.80",
                     ("731Y001", "0000001"): "1340.5", ("731Y001", "0000003"): "1480.25", ("731Y001", "0000012"): "1770.0"}[(table, item)]
            return json.dumps({"StatisticSearch": {"row": [{"TIME": "20261102", "DATA_VALUE": value}, {"TIME": "20261103", "DATA_VALUE": value}]}}).encode()
        if url == overseas.NYFED_URL:
            return json.dumps({"refRates": [{"effectiveDate": "2026-11-03", "type": "SOFR", "percentRate": 3.91}, {"effectiveDate": "2026-11-02", "type": "SOFR", "percentRate": 3.9}]}).encode()
        if url == overseas.ECB_URL:
            return b"KEY,FREQ,TIME_PERIOD,OBS_VALUE\nFM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA,M,2026-10,2.63\n"
        if url == overseas.BOE_URL:
            return b"DATE,IUDSOIA\n02 Nov 2026,3.98\n03 Nov 2026,3.97\n"
        raise AssertionError(url)

    return fetcher


def test_collect_benchmarks_stores_each_series_and_can_run_again(migrated_engine):
    for _ in range(2):
        with Session(migrated_engine) as session, session.begin():
            run = collect_benchmarks(session, since=date(2026, 11, 1), until=date(2026, 11, 5), key="K", fetcher=sources())
    assert run.problems == {}
    assert run.saved == {"CD_91D": 2, "KTB_3Y": 2, "KTB_5Y": 2, "SOFR": 2, "EURIBOR_3M": 1, "SONIA": 2, "FX_USD": 2, "FX_EUR": 2, "FX_GBP": 2}
    with Session(migrated_engine) as session:
        rows = session.scalars(select(BenchmarkRate).where(BenchmarkRate.code == "CD_91D")).all()
        assert sorted(float(r.value_pct) for r in rows) == [3.34, 3.34]
        sofr = {r.as_of: float(r.value_pct) for r in session.scalars(select(BenchmarkRate).where(BenchmarkRate.code == "SOFR"))}
        assert sofr == {date(2026, 11, 2): 3.9, date(2026, 11, 3): 3.91}
        euribor = session.scalars(select(BenchmarkRate).where(BenchmarkRate.code == "EURIBOR_3M")).all()
        assert [(r.as_of, float(r.value_pct)) for r in euribor] == [(date(2026, 10, 31), 2.63)]  # 월평균은 월말 날짜
        fx = {(r.currency, r.as_of): float(r.krw_per_unit) for r in session.scalars(select(FxRate))}
        assert fx[("USD", date(2026, 11, 3))] == 1340.5 and fx[("EUR", date(2026, 11, 2))] == 1480.25 and len(fx) == 6


def test_one_overseas_source_failing_does_not_stop_the_others(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        run = collect_benchmarks(session, since=date(2026, 11, 1), until=date(2026, 11, 5), key="K", fetcher=sources(down=("bankofengland",)))
    assert list(run.problems) == ["SONIA"] and "SONIA" not in run.saved
    assert run.saved["SOFR"] == 2 and run.saved["FX_USD"] == 2
    with Session(migrated_engine) as session:
        assert session.scalars(select(BenchmarkRate).where(BenchmarkRate.code == "SONIA")).all() == []


def test_a_failing_won_benchmark_stops_the_run(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        with pytest.raises(SourceError):
            collect_benchmarks(session, since=date(2026, 11, 1), until=date(2026, 11, 5), key="K", fetcher=sources(down=("ecos.bok.or.kr",)))


def test_collect_market_fills_codes_shares_price_and_dividend(migrated_engine):
    corp_xml = "<result><list><corp_code>01669226</corp_code><corp_name>한화리츠</corp_name><stock_code>451800</stock_code></list></result>"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("CORPCODE.xml", corp_xml)

    def fetcher(url, params):
        if url.endswith("corpCode.xml"):
            return buffer.getvalue()
        if url.endswith("alotMatter.json"):
            rows = [
                {"se": "주당 현금배당금(원)", "stock_knd": "보통주", "thstrm": "135", "stlm_dt": "2026-04-30"},
                {"se": "주당 현금배당금(원)", "stock_knd": "보통주", "thstrm": "135", "stlm_dt": "2025-10-31"},
            ]
            return json.dumps({"status": "000", "list": rows if params["bsns_year"] == 2026 else []}).encode()
        item = {"basDt": "20261104", "srtnCd": "451800", "itmsNm": "한화리츠", "clpr": "4805", "lstgStCnt": "179600000"}
        return json.dumps({"response": {"header": {"resultCode": "00"}, "body": {"items": {"item": [item]}}}}).encode()

    with Session(migrated_engine) as session, session.begin():
        session.add_all([Reit(name="한화리츠"), Reit(name="이름모를리츠")])
    with Session(migrated_engine) as session, session.begin():
        report = collect_market(session, today=TODAY, fetcher=fetcher, dart_key="K", datago_key="K")
    assert report.saved == ["한화리츠"] and "이름모를리츠" in report.problems

    with Session(migrated_engine) as session:
        reit = session.scalar(select(Reit).where(Reit.name == "한화리츠"))
        assert (reit.stock_code, reit.corp_code, reit.shares_outstanding) == ("451800", "01669226", 179600000)
        market = session.scalar(select(ReitMarket))
        assert (float(market.price), float(market.dps), market.periods_per_year, market.dps_period_end) == (4805.0, 135.0, 2, date(2026, 4, 30))
        assert market.sources["dps_history"] == {"2025-10-31": 135.0, "2026-04-30": 135.0}


# --- API ------------------------------------------------------------------------------------------------


@pytest.fixture
def client(seeded):
    with Session(seeded) as session, session.begin():
        compute_refinancing(session, today=TODAY)

    def override():
        with Session(seeded) as session:
            yield session

    app.dependency_overrides[get_session] = override
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_get_refinancing_returns_scenarios_in_order_with_their_basis(client):
    body = client.get("/refinancing").json()
    assert len(body) == 1
    item = body[0]
    assert item["reit"] == "테스트리츠" and item["current_dps"] == 100.0 and item["periods_per_year"] == 2
    assert [s["shift_pct"] for s in item["scenarios"]] == [-1.0, 0.0, 1.0]
    base = item["scenarios"][1]
    # 배당은 원 단위로 내보낸다(97.5원은 화면처럼 98원). 변화율은 반올림 전의 배당으로 계산한다
    assert base["extra_interest_low"] == 5e8 and base["dps_low"] == 98.0 and base["dps_change_low"] == -0.025
    assert item["benchmarks"]["CD_91D"]["value_pct"] == 3.5 and item["fx"] == {}
    assert len(item["loans"]) == 1 and item["excluded"] == []
    assert item["loans"][0]["currency"] == "KRW" and item["loans"][0]["share"] == 1.0


def test_get_refinancing_filters_by_reit_and_finds_one(client):
    assert len(client.get("/refinancing", params={"reit": "테스트리츠"}).json()) == 1
    assert client.get("/refinancing", params={"reit": "없는리츠"}).json() == []
    reit_id = client.get("/refinancing").json()[0]["reit_id"]
    assert client.get(f"/refinancing/{reit_id}").json()["reit_id"] == reit_id
    assert client.get("/refinancing/999999").status_code == 404


def test_the_newest_base_date_wins(seeded):
    with Session(seeded) as session, session.begin():
        session.add(BenchmarkRate(code="CD_91D", as_of=date(2026, 11, 6), value_pct=4.5, source="test"))
        session.add(BenchmarkRate(code="KTB_3Y", as_of=date(2026, 11, 6), value_pct=3.7, source="test"))
    for today in (TODAY, date(2026, 11, 6)):
        with Session(seeded) as session, session.begin():
            compute_refinancing(session, today=today)
    with Session(seeded) as session:
        item = latest_refinancing(session)[0]
    assert item["as_of"] == date(2026, 11, 6)
    base = [s for s in item["scenarios"] if s["shift_pct"] == 0.0][0]
    assert base["extra_interest_low"] == pytest.approx(100000e6 * (4.5 + 1.0 - 4.0) / 100)

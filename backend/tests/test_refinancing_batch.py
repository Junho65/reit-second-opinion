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
from app.models import BenchmarkRate, Debt, RefiCache, Reit, ReitMarket
from app.refi_batch import MissingBenchmarks, compute_refinancing
from app.refinancing import latest_refinancing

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


# --- 수집 -----------------------------------------------------------------------------------------------


def test_collect_benchmarks_stores_each_series_and_can_run_again(migrated_engine):
    def fetcher(url, params):
        item = url.rsplit("/", 1)[1]
        value = {"010502000": "3.34", "010200000": "3.70", "010200001": "3.80"}[item]
        return json.dumps({"StatisticSearch": {"row": [{"TIME": "20261102", "DATA_VALUE": value}, {"TIME": "20261103", "DATA_VALUE": value}]}}).encode()

    for _ in range(2):
        with Session(migrated_engine) as session, session.begin():
            saved = collect_benchmarks(session, since=date(2026, 11, 1), until=date(2026, 11, 5), key="K", fetcher=fetcher)
    assert saved == {"CD_91D": 2, "KTB_3Y": 2, "KTB_5Y": 2}
    with Session(migrated_engine) as session:
        rows = session.scalars(select(BenchmarkRate).where(BenchmarkRate.code == "CD_91D")).all()
        assert sorted(float(r.value_pct) for r in rows) == [3.34, 3.34]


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
    assert base["extra_interest_low"] == pytest.approx(5e8) and base["dps_low"] == pytest.approx(97.5)
    assert item["benchmarks"]["CD_91D"]["value_pct"] == 3.5
    assert len(item["loans"]) == 1 and item["excluded"] == []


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

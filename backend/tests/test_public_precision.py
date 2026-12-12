"""서버 밖으로 나가는 값의 자릿수(app.precision). 계산은 정밀하게 하고 API 응답과 Q&A 도구 글만 화면 자릿수로 줄인다.

API는 읽기 함수를 가짜로 바꿔 DB 없이 확인하고, Q&A 도구는 리츠 이름을 찾느라 임시 Postgres를 쓴다.
"""
import math
import re
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app import main
from app.db import get_session
from app.models import Reit
from app.precision import (
    coarse_share,
    exact_share_text,
    public_loan,
    public_refinancing,
    public_scenario,
    public_valuation,
    round_eok,
    round_half_up,
)
from app.qa import guard, tools
from app.routes import refinancing as refinancing_route
from app.routes import valuation as valuation_route

EOK = 1e8
DECIMAL_PCT = re.compile(r"\d+\.\d+\s*%")


def places(value: float) -> int:
    """소수 자릿수(정수면 0)."""
    exponent = Decimal(repr(value)).normalize().as_tuple().exponent
    return max(0, -int(exponent))


# --- 반올림 -------------------------------------------------------------------------------------------------


def test_half_rounds_up_like_the_screen_not_to_even():
    assert round(132.5) == 132  # 파이썬은 짝수 쪽으로 보낸다
    assert round_half_up(132.5) == 133.0 and round_half_up(133.29) == 133.0 and round_half_up(47.5) == 48.0
    assert round_half_up(-2.5) == -2.0  # Math.round(-2.5)도 -2
    assert round_half_up(-0.2) == 0.0 and str(round_half_up(-0.2)) == "0.0"  # -0.0을 내보내지 않는다
    assert round_half_up(None) is None


def js_round(value: float) -> float:
    """화면의 Math.round(.5는 위로)."""
    return float(math.floor(value + 0.5))


def test_computed_amounts_round_to_whole_eok_like_the_screen():
    # 화면(format.js eok, Refinancing.jsx toEok)은 억 원 정수로만 쓴다. 작은 금액도 0.1억으로 내보내지 않는다
    assert round_eok(3_067_184_000) == 31 * EOK
    assert round_eok(101_654_500) == 1 * EOK
    assert round_eok(-118_000_000) == -1 * EOK
    assert round_eok(12_346_000_000) == 123 * EOK
    assert round_eok(-1_250_000_000) == -12 * EOK  # Math.round(-12.5)도 -12
    assert round_eok(None) is None
    # Q&A 글: 이 서비스의 계산 금액은 1억 원 단위, 공시 금액은 예전처럼 0.1억 원까지
    assert tools.eok(3_067_184_000, whole=True) == "31억 원" and tools.eok(-47_800_000, whole=True) == "0억 원"
    assert tools.eok(3_067_184_000) == "30.7억 원" and tools.eok(12_346_000_000) == "123억 원"


# 0.1억으로 내보내던 때 화면이 한 번 더 반올림해 1억씩 어긋난 값(개발 DB에서 찾은 예): 29.463억, 45.456억, 0.478억, −12.517억, 95.495억
@pytest.mark.parametrize("value", [2_946_300_000, 4_545_600_000, 47_800_000, -1_251_700_000, 9_549_500_000, -3_640_000_000, 760_000_000])
def test_the_screen_shows_the_same_eok_from_the_rounded_value_as_from_the_exact_one(value):
    sent = round_eok(value)
    assert sent % EOK == 0  # 화면보다 정밀한 자리가 없다
    assert js_round(sent / EOK) == js_round(value / EOK)  # 화면이 다시 반올림해도 정밀한 값에서 바로 줄인 것과 같다


@pytest.mark.parametrize(("share", "text"), [(0.9998, "99% 초과"), (0.004, "1% 미만"), (0.499, "50%"), (0.4, "40%"), (1.0, "100%")])
def test_share_text_for_the_batch_basis_has_no_decimals(share, text):
    assert exact_share_text(share) == text


# --- 편입가 검증 --------------------------------------------------------------------------------------------


def valuation_row(**overrides):
    row = dict(
        asset_id=7,
        asset_name="시험빌딩",
        reit="시험리츠",
        address="서울 중구",
        property_type="office",
        acquired_at=date(2024, 5, 1),
        currency="KRW",
        acquisition_price=99_970_000_000.0,  # 999.7억(공시 값, 그대로 나간다)
        acquisition_source=None,
        appraisal_value=99_970_000_000.0,
        appraisal_detail=None,
        estimated_value=70_712_345_678.9,
        land_value=21_000_123_456.7,
        building_value=49_712_222_222.2,
        range_low=50_012_345_678.9,
        range_high=99_960_000_000.0,  # 999.6억. 1억 단위로 줄이면 1,000억이 되어 편입가보다 커진다
        fsd=0.3493,
        purchase_percentile=15.5,
        within_range=False,  # 배치가 정밀한 범위로 정한 판정
        appraisal_percentile=15.49,
        appraisal_within_range=False,
        model_version="kr-test",
        computed_at=datetime(2026, 12, 1, 9, 0),
    )
    row.update(overrides)
    return row


@pytest.fixture
def api():
    def no_session():
        yield None

    main.app.dependency_overrides[get_session] = no_session
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_valuation_api_carries_no_more_precision_than_the_screen(api, monkeypatch):
    monkeypatch.setattr(valuation_route, "latest_valuations", lambda session, **kw: [valuation_row()])
    item = api.get("/valuation").json()[0]
    for name in ("estimated_value", "land_value", "building_value", "range_low", "range_high"):
        assert item[name] % EOK == 0, name
    assert item["estimated_value"] == 707 * EOK and item["range_high"] == 1000 * EOK
    assert item["purchase_percentile"] == 16 and item["appraisal_percentile"] == 15  # 정수
    assert isinstance(item["purchase_percentile"], int) and item["fsd"] == 0.35
    # 공시 값은 그대로
    assert item["acquisition_price"] == 99_970_000_000.0 and item["appraisal_value"] == 99_970_000_000.0


def test_flags_and_directions_come_from_exact_values_even_when_rounding_would_flip_them(api, monkeypatch):
    """반올림한 범위(1,000억)로 다시 비교하면 편입가(999.7억)가 범위 안이 된다. 판정과 방향은 정밀한 999.6억으로 정한다."""
    monkeypatch.setattr(valuation_route, "latest_valuations", lambda session, **kw: [valuation_row()])
    item = api.get("/valuation").json()[0]
    assert item["range_low"] <= item["acquisition_price"] <= item["range_high"]  # 반올림한 값으로는 안이지만
    assert item["within_range"] is False and item["needs_review"] is True
    assert item["note"] == "추가 확인 필요: 편입가가 추정 범위보다 높다"
    assert item["price_side"] == "above" and item["appraisal_within_range"] is False and item["appraisal_side"] == "above"


def test_a_price_inside_the_range_has_no_side():
    row = public_valuation(valuation_row(acquisition_price=80e9, within_range=True, appraisal_value=None, appraisal_within_range=None, appraisal_percentile=None))
    assert row["price_side"] is None and row["appraisal_side"] is None and row["appraisal_percentile"] is None
    # 통화가 달라 배치가 견주지 않은 편입가(within_range가 null)는 범위보다 큰 숫자여도 방향을 정하지 않는다
    unplaced = public_valuation(valuation_row(acquisition_price=5e11, within_range=None, purchase_percentile=None))
    assert unplaced["price_side"] is None


def test_foreign_currency_estimates_round_to_millions():
    row = public_valuation(valuation_row(currency="USD", estimated_value=123_456_789.0, range_low=98_765_432.1, range_high=150_000_499.0))
    assert row["estimated_value"] == 123_000_000.0 and row["range_low"] == 99_000_000.0 and row["range_high"] == 150_000_000.0


# --- 차환 후 배당 -------------------------------------------------------------------------------------------

OLD_BASIS = "지분 구조상 458호의 실질 지분 99.98% 만큼만 넣었다(지분율은 공시의 좌수·주식 수 기준이라 경제적 몫과 다를 수 있다)"


def refi_item(**overrides):
    item = dict(
        reit_id=3,
        reit="시험리츠",
        as_of=date(2026, 12, 1),
        computed_at=datetime(2026, 12, 1, 9, 0),
        snapshot_as_of="2026-06-30",
        horizon_from="2026-12-01",
        horizon_to="2027-12-01",
        benchmarks={"CD_91D": {"value_pct": 2.815, "as_of": "2026-12-01"}, "SOFR": {"value_pct": 3.8912, "as_of": "2026-11-28"}},
        fx={"USD": {"krw_per_unit": 1387.25, "as_of": "2026-12-01"}},
        newer_borrowings=[],
        applied={"added": [], "replaced": []},
        corrected=[],
        loans=[
            dict(
                name="대출 · A은행", principal_krw=50_000_000_000.0, currency="KRW", share=1.0, share_basis=None,
                current_rate_pct=3.255, rate_basis="공시된 금리", benchmark="CD_91D", benchmark_basis="공시된 기준금리",
                spread_low_pct=1.006, spread_high_pct=1.8, spread_basis="같은 유형(대출(담보 불명)) 공시 차입 111건의 16~84% 분위",
                maturity_date="2027-03-31",
            ),
            dict(
                name="대출 · Illini", principal_krw=99_046_500_000.0, currency="USD", share=0.9998, share_basis=OLD_BASIS,
                current_rate_pct=5.49123, rate_basis="공시 기준일(2026-06-30) SOFR + 가산금리", benchmark="SOFR",
                benchmark_basis="공시된 기준금리", spread_low_pct=1.6012, spread_high_pct=1.6012, spread_basis="공시된 가산금리",
                maturity_date="2027-05-01",
            ),
            dict(
                name="대출 · 작은 펀드", principal_krw=30_000_000_000.0, currency="KRW", share=0.004,
                share_basis="지분 구조상 펀드의 실질 지분 0.40% 만큼만 넣었다", current_rate_pct=4.1, rate_basis="공시된 금리",
                benchmark="CD_91D", benchmark_basis="공시된 기준금리", spread_low_pct=0.0597, spread_high_pct=2.8299,
                spread_basis="같은 유형(무담보사채) 공시 차입 48건의 16~84% 분위", maturity_date="2027-01-31",
            ),
        ],
        excluded=[{"name": "사채 · B", "reason": "만기를 알 수 없다", "principal_krw": 12_345_000_000.0, "currency": "KRW"}],
        not_due=2,
        already_matured=0,
        notes=["시험용 비고"],
        current_dps=140.0,
        dps_period_end="2026-06-30",
        periods_per_year=2,
        price=4321.0,
        shares=100_000_000,
        price_as_of="2026-12-01",
        scenarios=[
            dict(shift_pct=-1.0, extra_interest_low=-1_317_369_600.0, extra_interest_high=4_089_177_600.0, dps_low=186.87, dps_high=217.45, price_low=1599.97, price_high=1861.8),
            dict(shift_pct=0.0, extra_interest_low=3_067_184_000.0, extra_interest_high=12_346_000_000.0, dps_low=133.29, dps_high=133.69, price_low=3782.97, price_high=3794.5),
        ],
    )
    item.update(overrides)
    return item


def assert_public_refinancing(item):
    for s in item["scenarios"]:
        for name in ("extra_interest_low", "extra_interest_high"):
            assert s[name] % EOK == 0, (name, s[name])
        for name in ("dps_low", "dps_high", "price_low", "price_high"):
            assert s[name] is None or places(s[name]) == 0, (name, s[name])
        for name in ("dps_change_low", "dps_change_high"):
            assert s[name] is None or places(s[name]) <= 3, (name, s[name])
    for loan in item["loans"]:
        assert places(loan["share"]) <= 2 and loan["attributed_krw"] % EOK == 0
        assert not DECIMAL_PCT.search(loan.get("share_basis") or "")
        if not loan["spread_disclosed"]:
            assert places(loan["spread_low_pct"]) <= 2 and places(loan["spread_high_pct"]) <= 2


def test_refinancing_api_rounds_computed_values_and_keeps_disclosed_ones(api, monkeypatch):
    monkeypatch.setattr(refinancing_route, "latest_refinancing", lambda session, **kw: [refi_item()])
    item = api.get("/refinancing").json()[0]
    assert_public_refinancing(item)
    base = item["scenarios"][1]
    assert base["extra_interest_low"] == 31 * EOK and base["extra_interest_high"] == 123 * EOK  # 30.67억은 화면처럼 31억
    assert (base["dps_low"], base["dps_high"], base["price_low"], base["price_high"]) == (133.0, 134.0, 3783.0, 3795.0)
    assert base["dps_change_low"] == -0.048 and base["dps_change_high"] == -0.045  # (133.29 − 140) ÷ 140, 정밀한 배당으로 계산
    krw, usd, tiny = item["loans"]
    assert (krw["spread_low_pct"], krw["spread_high_pct"], krw["spread_disclosed"]) == (1.01, 1.8, False)  # 가정한 분위 범위
    assert (tiny["spread_low_pct"], tiny["spread_high_pct"]) == (0.06, 2.83)
    assert (usd["spread_low_pct"], usd["spread_disclosed"]) == (1.6012, True)  # 공시된 가산금리는 그대로
    assert krw["current_rate_pct"] == 3.255 and usd["current_rate_pct"] == 5.49  # 공시된 금리는 그대로, 맞춘 금리만 줄인다
    # 공시와 공개 자료는 그대로
    assert usd["principal_krw"] == 99_046_500_000.0 and item["benchmarks"]["SOFR"]["value_pct"] == 3.8912
    assert item["fx"]["USD"]["krw_per_unit"] == 1387.25 and item["excluded"][0]["principal_krw"] == 12_345_000_000.0
    assert item["current_dps"] == 140.0 and item["price"] == 4321.0


def test_shares_round_to_whole_percent_and_attributed_principal_uses_the_exact_share(api, monkeypatch):
    monkeypatch.setattr(refinancing_route, "latest_refinancing", lambda session, **kw: [refi_item()])
    reit_id = api.get("/refinancing").json()[0]["reit_id"]
    item = api.get(f"/refinancing/{reit_id}").json()
    krw, usd, tiny = item["loans"]
    assert (krw["share"], krw["share_bound"], krw["attributed_krw"]) == (1.0, None, 500 * EOK)
    assert (usd["share"], usd["share_bound"]) == (0.99, "above")
    assert usd["attributed_krw"] == 990 * EOK  # 990.27억(정밀한 99.98%로 곱함). 0.99로 곱하면 980.6억이다
    assert (tiny["share"], tiny["share_bound"]) == (0.0, "below")
    assert tiny["attributed_krw"] == 1 * EOK  # 1.2억. 지분을 0으로 줄여도 귀속 원금은 사라지지 않는다
    # 예전 배치가 저장한 '99.98%'도 내보낼 때 정수 %로 바꾼다
    assert usd["share_basis"] == OLD_BASIS.replace("99.98%", "99% 초과")
    assert tiny["share_basis"] == "지분 구조상 펀드의 실질 지분 1% 미만 만큼만 넣었다"


def test_share_basis_written_by_the_new_batch_is_left_alone():
    basis = "지분 구조상 458호의 실질 지분 99% 초과 만큼만 넣었다"
    assert public_loan({"principal_krw": 1e9, "share": 0.9998, "share_basis": basis, "spread_basis": "공시된 가산금리", "rate_basis": "공시된 금리"})["share_basis"] == basis


def test_public_rounding_does_not_touch_the_exact_rows():
    item = refi_item()
    public_refinancing(item)
    assert item["loans"][1]["share"] == 0.9998 and item["scenarios"][1]["dps_low"] == 133.29  # 순위와 판정은 정밀한 값으로 한다


def test_a_scenario_without_dividend_has_no_change():
    s = public_scenario({"shift_pct": 0.0, "extra_interest_low": 0.0, "extra_interest_high": 0.0, "dps_low": None, "dps_high": None, "price_low": None, "price_high": None}, None)
    assert s["dps_change_low"] is None and s["dps_low"] is None and s["extra_interest_low"] == 0.0


# --- Q&A 도구 -----------------------------------------------------------------------------------------------


@pytest.fixture
def session(migrated_engine):
    with Session(migrated_engine) as s:
        s.add(Reit(name="시험리츠", corp_code="00000009"))
        s.commit()
        yield s


def test_refinancing_tool_text_has_the_rounded_numbers_and_an_answer_quoting_them_is_grounded(session, monkeypatch):
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: [refi_item()])
    box = tools.Toolbox(session, None)
    result = box.run("get_refinancing", {"reit": "시험리츠"})
    assert result.ok
    text = result.content
    assert "가산금리 1.01~1.8%p" in text and "1.006" not in text  # 가정한 분위 범위는 소수 둘째 자리까지
    assert "0.06~2.83%p" in text and "2.8299" not in text
    assert "가산금리 1.6012%p(공시된 가산금리)" in text  # 공시 값은 그대로
    assert "차환 후 1주 배당 133 ~ 134원" in text and "133.29" not in text
    assert "연 이자 증가 31억 원 ~ 123억 원" in text and "30.7" not in text  # 화면과 같은 1억 원 단위
    assert "연 이자 증가 -13억 원 ~ 41억 원" in text  # -13.17억, 40.89억
    # 귀속 몫은 정밀한 지분으로 곱한 값을 1억 원으로 줄인 것의 합(500억 + 990억 + 1억). 반올림한 지분(0.99, 0)으로 곱하지 않는다
    assert "99.98" not in text and "원금 합계 1,790억 원, 그중 리츠 귀속 몫 1,491억 원" in text
    answer = "현재 금리 기준 차환 후 1주 배당은 133~134원이고 연 이자는 31억 원에서 123억 원 늘어납니다. 가산금리는 1.01~1.8%p로 가정했습니다 [S1]."
    assert guard.ungrounded_numbers(answer, [text]) == []
    assert guard.ungrounded_numbers("배당은 133.29원입니다.", [text]) == ["133.29"]  # 정밀한 값은 근거에 없다
    assert guard.ungrounded_numbers("연 이자는 30.7억 원 늘어납니다.", [text]) != []  # 화면보다 정밀한 이자 증감도 근거에 없다


def test_valuation_tool_text_uses_whole_percentiles_and_two_digit_fsd(session, monkeypatch):
    from app.models import Asset

    reit = session.query(Reit).one()
    asset = Asset(reit_id=reit.id, name="시험빌딩", acquisition_price=Decimal("99970000000"), currency="KRW", acquired_at=date(2024, 5, 1))
    session.add(asset)
    session.commit()
    monkeypatch.setattr(tools, "latest_valuations", lambda s, reit_name=None: [valuation_row(asset_id=asset.id)])
    result = tools.Toolbox(session, None).run("get_valuation", {"reit": "시험리츠"})
    assert result.ok
    assert "상위 16%, 추정 범위 밖(추가 확인 필요)" in result.content and "15.5" not in result.content
    assert "로그 오차 0.35" in result.content and "0.349" not in result.content
    assert "추정 범위 500억 원 ~ 1,000억 원" in result.content
    assert guard.ungrounded_numbers("추정은 707억 원, 범위는 500억~1,000억 원이고 편입가는 상위 16%입니다.", [result.content]) == []


def test_compare_writes_whole_won_dividends_rounding_half_up(session, monkeypatch):
    item = refi_item(current_dps=140.0)
    item["scenarios"][1].update(dps_low=132.5, dps_high=132.5)
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: [item])
    result = tools.Toolbox(session, None).run("compare_refinancing", {"metric": "dividend_change"})
    assert result.ok and "차환 후 1주 배당 133 ~ 133원" in result.content  # 132.5를 짝수 쪽 132로 내리지 않는다


# --- API 문서 -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_api_docs_are_closed_when_api_docs_is_off(monkeypatch, value):
    monkeypatch.setenv("API_DOCS", value)
    client = TestClient(main.create_app())
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path
    assert client.get("/health").json() == {"status": "ok"}


def test_api_docs_are_open_by_default_for_local_development(monkeypatch):
    monkeypatch.delenv("API_DOCS", raising=False)
    client = TestClient(main.create_app())
    assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200


def test_production_compose_closes_the_api_docs():
    compose = (Path(__file__).resolve().parents[2] / "docker-compose.prod.yml").read_text(encoding="utf-8")
    backend = compose.split("\n  backend:\n", 1)[1].split("\n  web:\n", 1)[0]
    assert re.search(r'^\s+API_DOCS: "0"$', backend, re.MULTILINE)


def test_graph_route_still_exports_coarse_share():
    from app.routes.graph import coarse_share as from_route

    assert from_route is coarse_share


def test_notes_with_decimal_shares_are_rewritten_to_whole_percent():
    from app.precision import whole_percent_text

    assert whole_percent_text("제1종 38.34% + 제3종 7.91%") == "제1종 38% + 제3종 8%"
    assert whole_percent_text("151호 전체 약 164.3백만좌(제1종 63백만좌 ÷ 38.34%)") == "151호 전체 약 164.3백만좌(제1종 63백만좌 ÷ 38%)"
    assert whole_percent_text("지분 99.98%, 다른 지분 0.4%") == "지분 99% 초과, 다른 지분 1% 미만"
    assert whole_percent_text("정수 46% 그대로") == "정수 46% 그대로"
    assert whole_percent_text(None) is None

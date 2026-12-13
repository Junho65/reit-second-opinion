"""공시 차입 -> 차환 입력 변환 규칙. DB 없이 확인한다."""
from datetime import date
from types import SimpleNamespace

import pytest

from app.engine.refinancing import extra_interest
from app.refi_inputs import (
    Attribution,
    BenchmarkHistory,
    benchmark_for,
    implied_spread,
    instrument_samples,
    percentile,
    plan_loans,
    spread_samples,
)

TODAY = date(2026, 11, 5)


def debt(**kw):
    base = dict(
        id=None, reit_id=1, instrument="loan", collateral_type=None, rate_type=None, rate_pct=None, all_in_rate_pct=None, spread_pct=None,
        benchmark_index=None, drawdown_date=None, maturity_date=date(2027, 3, 1), amount_million_krw=100000, amount_original=None,
        original_currency=None, consolidation_scope=None, lookthrough_only=None, lender="A은행", fund_or_trust_name=None,
        bond_type=None, snapshot_as_of=date(2026, 6, 30),
    )
    return SimpleNamespace(**{**base, **kw})


HISTORY = BenchmarkHistory({
    "CD_91D": {date(2024, 1, 2): 3.5, date(2026, 6, 30): 3.0, date(2026, 11, 5): 3.5},
    "KTB_3Y": {date(2024, 1, 2): 3.3, date(2026, 11, 5): 3.7},
    "SOFR": {date(2026, 6, 30): 4.2, date(2026, 11, 5): 3.9},
    "EURIBOR_3M": {date(2026, 6, 30): 2.0, date(2026, 10, 31): 2.6},  # 한 달 평균을 월말 날짜에 둔다
    "SONIA": {date(2026, 6, 30): 4.0, date(2026, 11, 5): 3.98},
})
FX = {"USD": 1348.5, "EUR": 1472.97, "GBP": 1763.5}
NOW = {"CD_91D": 3.5, "KTB_3Y": 3.7, "SOFR": 3.9, "EURIBOR_3M": 2.6, "SONIA": 3.98}


def plan(debts, type_samples=None, own_samples=None, **kw):
    return plan_loans(debts, today=TODAY, history=HISTORY, type_samples=type_samples or {}, own_samples=own_samples or {}, **kw)


def test_percentile_interpolates_linearly():
    assert percentile([1, 2, 3, 4, 5], 16) == pytest.approx(1.64)
    assert percentile([1, 2, 3, 4, 5], 84) == pytest.approx(4.36)
    assert percentile([2.0], 16) == 2.0


def test_history_uses_the_previous_business_day_but_not_a_stale_value():
    assert HISTORY.at("CD_91D", date(2024, 1, 5)) == 3.5  # 휴장일이 낀 3일 뒤
    assert HISTORY.at("CD_91D", date(2024, 3, 1)) is None  # 한 달 넘게 지난 값은 쓰지 않는다
    assert HISTORY.at("CD_91D", date(2023, 12, 31)) is None
    assert HISTORY.latest("KTB_3Y") == (date(2026, 11, 5), 3.7)


def test_a_monthly_average_series_is_read_up_to_a_longer_gap():
    assert HISTORY.observed("EURIBOR_3M", date(2026, 11, 14)) == (date(2026, 10, 31), 2.6)  # 14일 전의 월평균
    assert HISTORY.at("EURIBOR_3M", date(2026, 12, 15)) == 2.6  # 45일째까지
    assert HISTORY.at("EURIBOR_3M", date(2026, 12, 16)) is None
    assert HISTORY.at("SOFR", date(2026, 12, 15)) is None  # 일별 값은 10일을 넘기면 안 쓴다


def test_benchmark_defaults_and_unsupported_indices():
    assert benchmark_for(debt()) == "CD_91D"
    assert benchmark_for(debt(instrument="unsecured_bond")) == "KTB_3Y"
    assert benchmark_for(debt(benchmark_index="CD_91D")) == "CD_91D"
    assert benchmark_for(debt(benchmark_index="EURIBOR_3M")) is None  # 원화 차입에 유로 기준금리는 맞지 않는다


@pytest.mark.parametrize(
    "kw, expected",
    [
        ({"original_currency": "USD"}, "SOFR"),  # 공시에 기준금리 이름이 없으면 통화의 기본 기준금리
        ({"original_currency": "EUR"}, "EURIBOR_3M"),
        ({"original_currency": "GBP"}, "SONIA"),
        ({"original_currency": "EUR", "benchmark_index": "EURIBOR_3M"}, "EURIBOR_3M"),
        ({"original_currency": "EUR", "benchmark_index": "SONIA"}, None),  # 통화와 맞지 않는 기준금리
        ({"original_currency": "USD", "benchmark_index": "OTHER"}, None),
        ({"original_currency": "JPY"}, None),  # 엔은 환율과 기준금리를 연결하지 않았다
    ],
)
def test_foreign_benchmarks_follow_the_currency(kw, expected):
    assert benchmark_for(debt(**kw)) == expected


def test_implied_spread_is_the_rate_minus_the_benchmark_on_the_drawdown_date():
    assert implied_spread(debt(rate_pct=5.0, drawdown_date=date(2024, 1, 2)), HISTORY) == pytest.approx(1.5)
    assert implied_spread(debt(rate_pct=5.0), HISTORY) is None  # 차입일을 모른다
    assert implied_spread(debt(drawdown_date=date(2024, 1, 2)), HISTORY) is None  # 금리를 모른다


def test_spread_samples_pool_disclosed_and_implied_values_by_type():
    debts = [
        debt(collateral_type="real_estate_lien", spread_pct=1.2),
        debt(collateral_type="real_estate_lien", rate_pct=5.0, drawdown_date=date(2024, 1, 2)),
        debt(instrument="unsecured_bond", rate_pct=4.0, drawdown_date=date(2024, 1, 2)),
        debt(original_currency="USD", spread_pct=9.9),
    ]
    samples = spread_samples(debts, HISTORY)
    assert samples["loan:real_estate_lien"] == pytest.approx([1.2, 1.5])
    assert samples["loan"] == pytest.approx([1.2, 1.5])  # 담보 불명 대출은 대출 전체 표본을 쓴다. 외화는 여기에 섞이지 않는다
    assert samples["unsecured_bond"] == pytest.approx([0.7])
    assert samples["USD"] == [9.9]  # 외화는 통화별 표본
    assert instrument_samples(debts, HISTORY)["loan"] == pytest.approx([1.2, 1.5])  # 이 리츠 표본은 원화만


def test_foreign_samples_use_disclosed_spreads_only_and_count_a_reannounced_loan_once():
    debts = [
        debt(original_currency="EUR", benchmark_index="EURIBOR_3M", spread_pct=1.2, amount_million_krw=134429),
        debt(original_currency="EUR", benchmark_index="EURIBOR_3M", spread_pct=1.1, amount_million_krw=40923, reit_id=2),
        debt(original_currency="EUR", rate_pct=1.2, drawdown_date=date(2024, 1, 2)),  # 고정금리: 거꾸로 구한 가산금리는 쓰지 않는다
        debt(original_currency="USD", spread_pct=2.4, amount_million_krw=128509, benchmark_index=None),  # 최초 공시
        debt(original_currency="USD", spread_pct=2.4, amount_million_krw=128509, benchmark_index="SOFR"),  # 정정 공시(같은 차입)
        debt(original_currency="USD", spread_pct=3.0, benchmark_index="OTHER"),  # 지원하지 않는 기준금리
        debt(original_currency="JPY", spread_pct=0.8),
    ]
    samples = spread_samples(debts, HISTORY)
    assert samples["EUR"] == [1.2, 1.1]
    assert samples["USD"] == [2.4]
    assert "JPY" not in samples


def test_convertible_bonds_are_left_out_of_the_spread_samples():
    issued = dict(instrument="unsecured_bond", drawdown_date=date(2024, 1, 2), maturity_date=date(2027, 1, 2))
    debts = [
        debt(**issued, bond_type="convertible bond", rate_pct=3.0),
        debt(**issued, bond_type="전환사채(제1회 무기명식 이권부 무보증 사모)", rate_pct=3.5),
        debt(**issued, bond_type="공모회사채", rate_pct=4.0, evidence="사모전환사채도 '무보증'"),  # 근거 문구만 전환사채를 말한다
    ]
    assert spread_samples(debts, HISTORY)["unsecured_bond"] == pytest.approx([0.7])
    assert instrument_samples(debts, HISTORY)["unsecured_bond"] == pytest.approx([0.7])


def test_one_bond_issue_split_by_underwriter_counts_as_one_sample():
    issued = dict(instrument="unsecured_bond", bond_type="전자단기사채", rate_pct=4.0, drawdown_date=date(2024, 1, 2), maturity_date=date(2024, 4, 2))
    split = [debt(**issued, lender=lender, amount_million_krw=amount) for lender, amount in [("가증권", 50000), ("나증권", 40000), ("다증권", 20000)]]
    other_maturity = debt(**{**issued, "maturity_date": date(2024, 7, 2)})  # 만기가 다르면 다른 발행
    other_reit = debt(**issued, reit_id=2)
    undated = [debt(instrument="unsecured_bond", spread_pct=1.0), debt(instrument="unsecured_bond", spread_pct=1.0)]  # 날짜를 모르면 묶지 않는다
    samples = spread_samples([*split, other_maturity, other_reit, *undated], HISTORY)
    assert samples["unsecured_bond"] == pytest.approx([0.7, 0.7, 0.7, 1.0, 1.0])
    assert instrument_samples(split, HISTORY)["unsecured_bond"] == pytest.approx([0.7])


def test_loans_split_by_lender_stay_separate_samples():
    issued = dict(collateral_type="real_estate_lien", spread_pct=1.5, drawdown_date=date(2024, 1, 2), maturity_date=date(2027, 1, 2))
    samples = spread_samples([debt(**issued, lender="A은행"), debt(**issued, lender="B은행")], HISTORY)
    assert samples["loan:real_estate_lien"] == [1.5, 1.5]


def test_only_debts_maturing_within_a_year_are_planned_and_the_rest_are_counted():
    result = plan([
        debt(maturity_date=date(2027, 3, 1), rate_pct=5.0, spread_pct=1.0),
        debt(maturity_date=date(2026, 10, 1), rate_pct=5.0, spread_pct=1.0),  # 이미 지남
        debt(maturity_date=date(2028, 1, 1), rate_pct=5.0, spread_pct=1.0),  # 1년보다 멀다
        debt(maturity_date=None, rate_pct=5.0, spread_pct=1.0),
    ])
    assert len(result.loans) == 1 and (result.already_matured, result.not_due) == (1, 1)
    assert [e["reason"] for e in result.excluded] == ["만기를 알 수 없다"]


def test_the_window_includes_the_last_day_of_the_year():
    assert len(plan([debt(maturity_date=date(2027, 11, 5), rate_pct=5.0, spread_pct=1.0)]).loans) == 1
    assert plan([debt(maturity_date=date(2027, 11, 6), rate_pct=5.0, spread_pct=1.0)]).not_due == 1


@pytest.mark.parametrize(
    "kw, reason",
    [
        ({"original_currency": "JPY", "rate_pct": 4.0}, "JPY 차입은 환율과 기준금리를 아직 연결하지 않았다"),
        ({"original_currency": "EUR", "rate_pct": 4.0}, "가산금리를 추정할 근거가 없다(같은 통화 EUR"),
        ({"lookthrough_only": True, "rate_pct": 4.0}, "연결 대상이 아닌 차입"),
        ({"consolidation_scope": "non_consolidated_lookthrough", "rate_pct": 4.0}, "연결 대상이 아닌 차입"),
        ({"amount_million_krw": None, "rate_pct": 4.0}, "금액을 알 수 없다"),
        ({"benchmark_index": "SONIA", "rate_pct": 4.0}, "SONIA"),
        ({}, "현재 금리를 알 수 없다"),
    ],
)
def test_debts_that_cannot_be_planned_are_listed_with_a_reason(kw, reason):
    result = plan([debt(**kw)], type_samples={"loan": [1.0] * 5})
    assert not result.loans and reason in result.excluded[0]["reason"]


def test_a_benchmark_without_a_current_value_excludes_the_debt_with_a_reason():
    sofr = debt(original_currency="USD", rate_pct=3.6, amount_original=1e6)
    result = plan([sofr], type_samples={"USD": [1.6]}, fx=FX, current={"CD_91D": 3.5})
    assert not result.loans and "SOFR의 지금 값이 없다" in result.excluded[0]["reason"]
    assert len(plan([sofr], type_samples={"USD": [1.6]}, fx=FX, current=NOW).loans) == 1


def test_a_disclosed_spread_is_used_as_is_and_a_floating_rate_comes_from_the_benchmark_at_the_snapshot():
    result = plan([debt(rate_type="floating", benchmark_index="CD_91D", spread_pct=1.0)])
    loan = result.loans[0]
    assert loan.benchmark == "CD_91D" and loan.spread_pct == (1.0, 1.0)
    assert loan.rate_pct == pytest.approx(4.0)  # 공시 기준일(2026-06-30) CD 3.0 + 1.0
    assert loan.principal_krw == 100000 * 1e6 and loan.share == 1.0
    assert "공시 기준일" in result.included[0]["rate_basis"] and result.included[0]["spread_basis"] == "공시된 가산금리"
    assert result.included[0]["currency"] == "KRW" and result.included[0]["share"] == 1.0


def test_unknown_spread_uses_the_type_range_when_the_sample_is_large_enough():
    result = plan([debt(rate_pct=5.0, collateral_type="real_estate_lien")], type_samples={"loan:real_estate_lien": [1, 2, 3, 4, 5]})
    assert result.loans[0].spread_pct == pytest.approx((1.64, 4.36))
    assert "5건의 16~84% 분위" in result.included[0]["spread_basis"]


def test_a_small_type_sample_falls_back_to_the_reits_own_debts_and_then_to_exclusion():
    small = {"loan:real_estate_lien": [1.0, 2.0]}
    own = plan([debt(rate_pct=5.0, collateral_type="real_estate_lien")], type_samples=small, own_samples={"loan": [0.8, 1.2]})
    assert own.loans[0].spread_pct == pytest.approx((0.8 + 0.4 * 0.16, 0.8 + 0.4 * 0.84))
    assert "이 리츠의 같은 종류 차입 2건" in own.included[0]["spread_basis"]

    none = plan([debt(rate_pct=5.0, collateral_type="real_estate_lien")], type_samples=small)
    assert not none.loans and "근거가 없다" in none.excluded[0]["reason"]


# --- 외화 차입 -----------------------------------------------------------------------------------------


def test_a_floating_foreign_loan_uses_its_currency_benchmark_and_the_current_exchange_rate():
    eur = debt(original_currency="EUR", benchmark_index="EURIBOR_3M", rate_type="floating", spread_pct=1.2,
               amount_original=80_925_000, amount_million_krw=134429, snapshot_as_of=date(2026, 6, 30))
    result = plan([eur], fx=FX, current=NOW)
    loan, shown = result.loans[0], result.included[0]
    assert loan.benchmark == "EURIBOR_3M" and loan.spread_pct == (1.2, 1.2)
    assert loan.rate_pct == pytest.approx(3.2)  # 공시 기준일(2026-06-30) EURIBOR 2.0 + 1.2
    assert loan.principal_krw == pytest.approx(80_925_000 * 1472.97)  # 공시의 원화 환산액이 아니라 지금 환율
    assert (shown["currency"], shown["amount_original"], shown["fx_krw_per_unit"]) == ("EUR", 80_925_000, 1472.97)
    assert "환율 1,472.97원" in shown["principal_basis"] and shown["benchmark_basis"] == "공시된 기준금리"


def test_a_fixed_foreign_loan_takes_the_range_of_disclosed_spreads_of_the_same_currency():
    eur = debt(original_currency="EUR", rate_type="fixed", rate_pct=1.2, amount_original=242_775_000, amount_million_krw=403288)
    result = plan([eur], type_samples={"EUR": [1.2, 1.1]}, fx=FX, current=NOW)
    loan, shown = result.loans[0], result.included[0]
    assert loan.benchmark == "EURIBOR_3M" and loan.rate_pct == 1.2 and loan.spread_pct == (1.1, 1.2)
    assert "같은 통화(EUR) 공시 가산금리 2건의 최소~최대" in shown["spread_basis"]
    assert "기본 기준금리 EURIBOR_3M" in shown["benchmark_basis"]


def test_a_single_foreign_spread_is_used_with_a_warning_and_five_or_more_use_percentiles():
    usd = debt(original_currency="USD", rate_pct=3.6, amount_original=71_400_000)
    one = plan([usd], type_samples={"USD": [1.6]}, fx=FX, current=NOW)
    assert one.loans[0].spread_pct == (1.6, 1.6) and "1건을 그대로 썼다" in one.included[0]["spread_basis"]
    many = plan([usd], type_samples={"USD": [1, 2, 3, 4, 5]}, fx=FX, current=NOW)
    assert many.loans[0].spread_pct == pytest.approx((1.64, 4.36)) and "5건의 16~84% 분위" in many.included[0]["spread_basis"]


def test_without_an_exchange_rate_the_disclosed_won_amount_is_used_and_without_either_the_debt_is_left_out():
    usd = debt(original_currency="USD", rate_pct=3.6, amount_original=71_400_000, amount_million_krw=101388)
    result = plan([usd], type_samples={"USD": [1.6]}, fx={}, current=NOW)
    assert result.loans[0].principal_krw == pytest.approx(101388e6)
    assert "공시의 원화 환산액" in result.included[0]["principal_basis"] and result.included[0]["fx_krw_per_unit"] is None

    nothing = debt(original_currency="USD", rate_pct=3.6, amount_original=None, amount_million_krw=None)
    left_out = plan([nothing], type_samples={"USD": [1.6]}, fx=FX, current=NOW)
    assert not left_out.loans and left_out.excluded[0]["reason"] == "금액을 알 수 없다"


def test_the_igis_example_is_reproduced_from_the_disclosure_row():
    """기획서 예시: 458호 Illini Tower의 USD 71.4M, 고정 3.60%, SOFR 3.89 + 공시 1건 1.6%p, 귀속 지분 99.98%."""
    illini = debt(id=7, original_currency="USD", rate_type="fixed", rate_pct=3.6, amount_original=71_400_000, amount_million_krw=101388,
                  lookthrough_only=True, consolidation_scope="non_consolidated_lookthrough", maturity_date=date(2027, 4, 30))
    share = Attribution(0.9998, "이지스 458호의 실질 지분 99.98%")
    result = plan([illini], type_samples={"USD": [1.6]}, fx={"USD": 1348.5}, attributions={7: share}, current={"SOFR": 3.89})
    loan = result.loans[0]
    assert (loan.benchmark, loan.rate_pct, loan.spread_pct, loan.share) == ("SOFR", 3.6, (1.6, 1.6), 0.9998)
    assert loan.principal_krw == pytest.approx(71.4e6 * 1348.5)
    low, high = extra_interest(result.loans, {"SOFR": 3.89})
    assert low == high == pytest.approx(71.4e6 * 1348.5 * 0.9998 * (3.89 + 1.6 - 3.6) / 100)
    assert result.included[0]["share"] == 0.9998 and result.included[0]["share_basis"] == share.basis


# --- 연결 대상이 아닌 차입(귀속 지분) ----------------------------------------------------------------------


def test_a_lookthrough_debt_enters_with_its_attributed_share_and_the_reason_when_none():
    fund = debt(id=1, lookthrough_only=True, rate_pct=4.0, amount_million_krw=100000, benchmark_index="CD_91D", spread_pct=1.0)
    other = debt(id=2, consolidation_scope="non_consolidated_lookthrough", rate_pct=4.0)
    unknown = debt(id=3, lookthrough_only=True, rate_pct=4.0)
    attributions = {
        1: Attribution(0.5051, "이지스 151호의 실질 지분 50.51%"),
        2: Attribution(None, "이 차입이 지분 구조의 점 둘 이상에 걸려 귀속 지분율을 정할 수 없다"),
    }
    result = plan([fund, other, unknown], type_samples={"loan": [1.0] * 5}, attributions=attributions)
    assert [(loan.share, loan.principal_krw) for loan in result.loans] == [(0.5051, 100000e6)]  # 원금은 전액, 지분은 따로
    assert result.included[0]["share"] == 0.5051 and "50.51%" in result.included[0]["share_basis"]
    assert [e["reason"] for e in result.excluded] == [
        "이 차입이 지분 구조의 점 둘 이상에 걸려 귀속 지분율을 정할 수 없다",
        "연결 대상이 아닌 차입이라 리츠 귀속 지분율이 필요한데, 지분 구조 자료가 없다",
    ]

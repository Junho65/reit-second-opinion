"""공시 차입 -> 차환 입력 변환 규칙. DB 없이 확인한다."""
from datetime import date
from types import SimpleNamespace

import pytest

from app.refi_inputs import (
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
        instrument="loan", collateral_type=None, rate_type=None, rate_pct=None, all_in_rate_pct=None, spread_pct=None,
        benchmark_index=None, drawdown_date=None, maturity_date=date(2027, 3, 1), amount_million_krw=100000,
        original_currency=None, consolidation_scope=None, lookthrough_only=None, lender="A은행", fund_or_trust_name=None,
        bond_type=None, snapshot_as_of=date(2026, 6, 30),
    )
    return SimpleNamespace(**{**base, **kw})


HISTORY = BenchmarkHistory({
    "CD_91D": {date(2024, 1, 2): 3.5, date(2026, 6, 30): 3.0, date(2026, 11, 5): 3.5},
    "KTB_3Y": {date(2024, 1, 2): 3.3, date(2026, 11, 5): 3.7},
})


def plan(debts, type_samples=None, own_samples=None):
    return plan_loans(debts, today=TODAY, history=HISTORY, type_samples=type_samples or {}, own_samples=own_samples or {})


def test_percentile_interpolates_linearly():
    assert percentile([1, 2, 3, 4, 5], 16) == pytest.approx(1.64)
    assert percentile([1, 2, 3, 4, 5], 84) == pytest.approx(4.36)
    assert percentile([2.0], 16) == 2.0


def test_history_uses_the_previous_business_day_but_not_a_stale_value():
    assert HISTORY.at("CD_91D", date(2024, 1, 5)) == 3.5  # 휴장일이 낀 3일 뒤
    assert HISTORY.at("CD_91D", date(2024, 3, 1)) is None  # 한 달 넘게 지난 값은 쓰지 않는다
    assert HISTORY.at("CD_91D", date(2023, 12, 31)) is None
    assert HISTORY.latest("KTB_3Y") == (date(2026, 11, 5), 3.7)


def test_benchmark_defaults_and_unsupported_indices():
    assert benchmark_for(debt()) == "CD_91D"
    assert benchmark_for(debt(instrument="unsecured_bond")) == "KTB_3Y"
    assert benchmark_for(debt(benchmark_index="CD_91D")) == "CD_91D"
    assert benchmark_for(debt(benchmark_index="EURIBOR_3M")) is None


def test_implied_spread_is_the_rate_minus_the_benchmark_on_the_drawdown_date():
    assert implied_spread(debt(rate_pct=5.0, drawdown_date=date(2024, 1, 2)), HISTORY) == pytest.approx(1.5)
    assert implied_spread(debt(rate_pct=5.0), HISTORY) is None  # 차입일을 모른다
    assert implied_spread(debt(drawdown_date=date(2024, 1, 2)), HISTORY) is None  # 금리를 모른다


def test_spread_samples_pool_disclosed_and_implied_values_by_type():
    debts = [
        debt(collateral_type="real_estate_lien", spread_pct=1.2),
        debt(collateral_type="real_estate_lien", rate_pct=5.0, drawdown_date=date(2024, 1, 2)),
        debt(instrument="unsecured_bond", rate_pct=4.0, drawdown_date=date(2024, 1, 2)),
        debt(original_currency="USD", spread_pct=9.9),  # 외화는 표본에 넣지 않는다
    ]
    samples = spread_samples(debts, HISTORY)
    assert samples["loan:real_estate_lien"] == pytest.approx([1.2, 1.5])
    assert samples["loan"] == pytest.approx([1.2, 1.5])  # 담보 불명 대출은 대출 전체 표본을 쓴다
    assert samples["unsecured_bond"] == pytest.approx([0.7])
    assert instrument_samples(debts, HISTORY)["loan"] == pytest.approx([1.2, 1.5])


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
        ({"original_currency": "EUR", "rate_pct": 4.0}, "외화 차입(EUR)"),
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


def test_a_disclosed_spread_is_used_as_is_and_a_floating_rate_comes_from_the_benchmark_at_the_snapshot():
    result = plan([debt(rate_type="floating", benchmark_index="CD_91D", spread_pct=1.0)])
    loan = result.loans[0]
    assert loan.benchmark == "CD_91D" and loan.spread_pct == (1.0, 1.0)
    assert loan.rate_pct == pytest.approx(4.0)  # 공시 기준일(2026-06-30) CD 3.0 + 1.0
    assert loan.principal_krw == 100000 * 1e6
    assert "공시 기준일" in result.included[0]["rate_basis"] and result.included[0]["spread_basis"] == "공시된 가산금리"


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

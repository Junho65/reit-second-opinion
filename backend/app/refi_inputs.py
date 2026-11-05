"""공시 차입 목록 -> 차환 계산 엔진의 입력. DB를 읽지 않는 순수 함수라 같은 입력이면 같은 결과가 나온다.

기획서의 규칙을 옮긴 것이다.
- 1년 안에 만기가 오는 차입을 현지 기준금리에 가산금리를 더한 금리로 재조달한다고 본다.
- 가산금리가 공시돼 있으면 그 값을 쓰고, 없으면 같은 유형 공시 차입의 16~84% 분위 범위를 쓴다.
  표본이 모자라면(MIN_TYPE_SAMPLE) 그 리츠의 같은 종류 차입을 기준으로 한다. 그것도 없으면 계산에서 뺀다.
- 고정금리 차입의 가산금리는 공시돼 있지 않아서, 차입일의 기준금리를 빼 거꾸로 구해 같은 유형의 표본으로만 쓴다.
계산에 넣지 못한 차입은 이유와 함께 돌려줘서 화면에서 보여 준다(조용히 빼지 않는다).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Iterable, Mapping, Sequence

from app.engine.refinancing import Loan

HORIZON_DAYS = 365
MIN_TYPE_SAMPLE = 5
SPREAD_PERCENTILES = (16.0, 84.0)
MAX_BENCHMARK_GAP_DAYS = 10  # 휴장일을 건너뛰고 직전 값을 쓸 수 있는 최대 일수

LOAN_BENCHMARK = "CD_91D"
BOND_BENCHMARK = "KTB_3Y"
SUPPORTED_BENCHMARKS = ("CD_91D", "KTB_3Y", "KTB_5Y")

TYPE_LABELS = {
    "loan:real_estate_lien": "부동산 담보대출",
    "loan:equity_pledge": "지분 담보대출",
    "loan": "대출(담보 불명)",
    "secured_bond": "담보부사채",
    "unsecured_bond": "무담보사채",
}


class BenchmarkHistory:
    """기준금리의 일별 값. 휴장일이면 직전 영업일 값을 쓴다."""

    def __init__(self, series: Mapping[str, Mapping[date, float]]):
        self._series = {code: dict(values) for code, values in series.items()}
        self._days = {code: sorted(values) for code, values in self._series.items()}

    def at(self, code: str, day: date, max_gap_days: int = MAX_BENCHMARK_GAP_DAYS) -> float | None:
        days = self._days.get(code)
        if not days:
            return None
        index = bisect.bisect_right(days, day) - 1
        if index < 0 or (day - days[index]).days > max_gap_days:
            return None
        return self._series[code][days[index]]

    def latest(self, code: str) -> tuple[date, float] | None:
        days = self._days.get(code)
        return (days[-1], self._series[code][days[-1]]) if days else None


def type_key(debt: Any) -> str:
    if debt.instrument == "loan":
        if debt.collateral_type == "real_estate_lien":
            return "loan:real_estate_lien"
        if debt.collateral_type == "equity_or_fund_unit_pledge":
            return "loan:equity_pledge"
        return "loan"
    return debt.instrument


def is_krw(debt: Any) -> bool:
    return not debt.original_currency or debt.original_currency == "KRW"


def benchmark_for(debt: Any) -> str | None:
    """이 차입을 차환할 때 붙일 기준금리 이름. 지원하지 않는 기준금리(EURIBOR 등)는 None."""
    if debt.benchmark_index:
        return debt.benchmark_index if debt.benchmark_index in SUPPORTED_BENCHMARKS else None
    return LOAN_BENCHMARK if debt.instrument == "loan" else BOND_BENCHMARK


def disclosed_spread(debt: Any) -> float | None:
    return float(debt.spread_pct) if debt.spread_pct is not None else None


def known_rate(debt: Any) -> float | None:
    for value in (debt.rate_pct, debt.all_in_rate_pct):
        if value is not None:
            return float(value)
    return None


def implied_spread(debt: Any, history: BenchmarkHistory) -> float | None:
    """공시된 가산금리가 없는 고정금리 차입의 가산금리를, 차입일 기준금리를 빼서 구한다."""
    benchmark = benchmark_for(debt)
    rate = known_rate(debt)
    if benchmark is None or rate is None or debt.drawdown_date is None:
        return None
    base = history.at(benchmark, debt.drawdown_date)
    return None if base is None else rate - base


def percentile(values: Sequence[float], pct: float) -> float:
    """선형 보간 분위수(pct는 0~100)."""
    xs = sorted(values)
    if not xs:
        raise ValueError("값이 없다")
    position = (len(xs) - 1) * pct / 100
    low = int(position)
    high = min(low + 1, len(xs) - 1)
    return xs[low] + (xs[high] - xs[low]) * (position - low)


def spread_samples(debts: Iterable[Any], history: BenchmarkHistory) -> dict[str, list[float]]:
    """유형별 가산금리 표본(공시 값 + 거꾸로 구한 값). 담보 불명 대출은 대출 전체 표본을 쓴다."""
    samples: dict[str, list[float]] = {}
    for debt in debts:
        if not is_krw(debt) or benchmark_for(debt) is None:
            continue
        spread = disclosed_spread(debt)
        if spread is None:
            spread = implied_spread(debt, history)
        if spread is None:
            continue
        keys = {type_key(debt)}
        if debt.instrument == "loan":
            keys.add("loan")
        for key in keys:
            samples.setdefault(key, []).append(spread)
    return samples


def instrument_samples(debts: Iterable[Any], history: BenchmarkHistory) -> dict[str, list[float]]:
    """한 리츠의 가산금리 표본을 대출, 담보부사채, 무담보사채별로 모은다(유형 표본이 모자랄 때의 대체 기준)."""
    samples: dict[str, list[float]] = {}
    for debt in debts:
        if not is_krw(debt) or benchmark_for(debt) is None:
            continue
        spread = disclosed_spread(debt)
        if spread is None:
            spread = implied_spread(debt, history)
        if spread is not None:
            samples.setdefault(debt.instrument, []).append(spread)
    return samples


def label(debt: Any) -> str:
    who = debt.lender or debt.fund_or_trust_name or debt.bond_type or "이름 없음"
    return f"{TYPE_LABELS.get(type_key(debt), debt.instrument)} · {who}"


@dataclass
class LoanPlan:
    loans: list[Loan] = field(default_factory=list)
    included: list[dict[str, Any]] = field(default_factory=list)  # 화면에 보여 줄 근거(loans와 같은 순서)
    excluded: list[dict[str, Any]] = field(default_factory=list)  # {name, reason, principal_krw}
    not_due: int = 0  # 만기가 1년보다 먼 차입 수
    already_matured: int = 0  # 이미 만기가 지난 차입 수(공시 이후 갈아탔을 수 있다)


def _exclude(plan: LoanPlan, debt: Any, reason: str) -> None:
    amount = float(debt.amount_million_krw) * 1e6 if debt.amount_million_krw is not None else None
    plan.excluded.append({"name": label(debt), "reason": reason, "principal_krw": amount})


def plan_loans(
    debts: Iterable[Any],
    *,
    today: date,
    history: BenchmarkHistory,
    type_samples: Mapping[str, Sequence[float]],
    own_samples: Mapping[str, Sequence[float]],
) -> LoanPlan:
    """한 리츠의 차입 목록에서 1년 안에 만기가 오는 것만 골라 엔진 입력(Loan)으로 바꾼다.

    own_samples는 이 리츠의 차입에서 나온 가산금리 표본(종류별: loan, secured_bond, unsecured_bond).
    """
    plan = LoanPlan()
    horizon = today + timedelta(days=HORIZON_DAYS)
    for debt in debts:
        if debt.maturity_date is None:
            _exclude(plan, debt, "만기를 알 수 없다")
            continue
        if debt.maturity_date < today:
            plan.already_matured += 1
            continue
        if debt.maturity_date > horizon:
            plan.not_due += 1
            continue

        if not is_krw(debt):
            _exclude(plan, debt, f"외화 차입({debt.original_currency})이라 현지 기준금리를 연결하지 못했다")
            continue
        if debt.lookthrough_only or debt.consolidation_scope == "non_consolidated_lookthrough":
            _exclude(plan, debt, "연결 대상이 아닌 차입이라 리츠 귀속 지분율이 필요하다")
            continue
        if debt.amount_million_krw is None:
            _exclude(plan, debt, "금액을 알 수 없다")
            continue
        benchmark = benchmark_for(debt)
        if benchmark is None:
            _exclude(plan, debt, f"기준금리 {debt.benchmark_index}는 아직 지원하지 않는다")
            continue

        disclosed = disclosed_spread(debt)
        rate = known_rate(debt)
        rate_basis = "공시된 금리"
        if rate is None:
            if disclosed is not None and debt.snapshot_as_of is not None:
                base = history.at(benchmark, debt.snapshot_as_of)
                if base is not None:
                    rate, rate_basis = base + disclosed, f"공시 기준일({debt.snapshot_as_of}) {benchmark} + 가산금리"
        if rate is None:
            _exclude(plan, debt, "현재 금리를 알 수 없다")
            continue

        if disclosed is not None:
            spread, basis = (disclosed, disclosed), "공시된 가산금리"
        else:
            key = type_key(debt)
            pool = type_samples.get(key, [])
            own = own_samples.get(debt.instrument, [])
            if len(pool) >= MIN_TYPE_SAMPLE:
                spread = (percentile(pool, SPREAD_PERCENTILES[0]), percentile(pool, SPREAD_PERCENTILES[1]))
                basis = f"같은 유형({TYPE_LABELS.get(key, key)}) 공시 차입 {len(pool)}건의 16~84% 분위"
            elif own:
                spread = (percentile(own, SPREAD_PERCENTILES[0]), percentile(own, SPREAD_PERCENTILES[1]))
                basis = f"같은 유형 표본이 부족해 이 리츠의 같은 종류 차입 {len(own)}건 기준"
            else:
                _exclude(plan, debt, "가산금리를 추정할 근거가 없다")
                continue

        principal = float(debt.amount_million_krw) * 1e6
        plan.loans.append(Loan(label(debt), principal, rate, benchmark, spread, share=1.0))
        plan.included.append(
            {
                "name": label(debt),
                "principal_krw": principal,
                "current_rate_pct": round(rate, 4),
                "rate_basis": rate_basis,
                "benchmark": benchmark,
                "spread_low_pct": round(spread[0], 4),
                "spread_high_pct": round(spread[1], 4),
                "spread_basis": basis,
                "maturity_date": debt.maturity_date.isoformat(),
            }
        )
    return plan

"""공시 차입 목록 -> 차환 계산 엔진의 입력. DB를 읽지 않는 순수 함수라 같은 입력이면 같은 결과가 나온다.

기획서의 규칙을 옮긴 것이다.
- 1년 안에 만기가 오는 차입을 현지 기준금리에 가산금리를 더한 금리로 재조달한다고 본다.
  원화는 CD 91일과 국고채, 외화는 통화의 기준금리(달러 SOFR, 유로 EURIBOR 3개월, 파운드 SONIA)다.
- 가산금리가 공시돼 있으면 그 값을 쓰고, 없으면 같은 유형 공시 차입의 16~84% 분위 범위를 쓴다.
  표본이 모자라면(MIN_TYPE_SAMPLE) 그 리츠의 같은 종류 차입을 기준으로 한다. 그것도 없으면 계산에서 뺀다.
- 고정금리 차입의 가산금리는 공시돼 있지 않아서, 차입일의 기준금리를 빼 거꾸로 구해 같은 유형의 표본으로만 쓴다(원화만).
- 외화 차입은 같은 통화의 공시 가산금리만 표본으로 쓴다. 표본이 5건에 못 미치면 분위 대신 최소~최대를 범위로 쓰고,
  원금은 지금 환율로 원화로 바꾼다.
- 연결 대상이 아닌 차입(look-through)은 지분 그래프의 실질 지분을 곱해 리츠 몫만 넣는다. 지분을 정하지 못하면 뺀다.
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
KRW_BENCHMARKS = ("CD_91D", "KTB_3Y", "KTB_5Y")
# 외화 차입을 차환할 때 붙일 기준금리. 공시에 기준금리 이름이 없으면 통화의 이 값을 쓴다.
CURRENCY_BENCHMARK = {"USD": "SOFR", "EUR": "EURIBOR_3M", "GBP": "SONIA"}
SUPPORTED_BENCHMARKS = KRW_BENCHMARKS + tuple(CURRENCY_BENCHMARK.values())
# 한 달 평균만 있는 기준금리는 월말 날짜에 두므로 직전 값을 더 오래 쓴다.
MAX_GAP_DAYS = {"EURIBOR_3M": 45}
# 공시 값을 그대로 쓴 차입의 근거 문구. 이 문구가 아니면 이 서비스가 맞추거나 가정한 값이다(app.precision이 자릿수를 줄인다).
DISCLOSED_RATE = "공시된 금리"
DISCLOSED_SPREAD = "공시된 가산금리"
# 만기 없는 차입을 뺄 때의 이유. 이 이유가 아닌 뺀 차입은 모두 1년 안에 만기가 온다(app.refi_batch, app.qa.tools가 나눠 센다).
UNKNOWN_MATURITY = "만기를 알 수 없다"
CONVERTIBLE_MARKERS = ("전환", "convertible")  # 사채 종류(bond_type)에 이 말이 있으면 전환사채

TYPE_LABELS = {
    "loan:real_estate_lien": "부동산 담보대출",
    "loan:equity_pledge": "지분 담보대출",
    "loan": "대출(담보 불명)",
    "secured_bond": "담보부사채",
    "unsecured_bond": "무담보사채",
}


class BenchmarkHistory:
    """기준금리(또는 환율)의 날짜별 값. 값이 없는 날이면 직전 값을 쓴다."""

    def __init__(self, series: Mapping[str, Mapping[date, float]]):
        self._series = {code: dict(values) for code, values in series.items()}
        self._days = {code: sorted(values) for code, values in self._series.items()}

    def observed(self, code: str, day: date, max_gap_days: int | None = None) -> tuple[date, float] | None:
        """day 또는 그 직전에 있는 값과 그 날짜. 너무 오래된 값(max_gap_days 초과)이면 None."""
        days = self._days.get(code)
        if not days:
            return None
        limit = MAX_GAP_DAYS.get(code, MAX_BENCHMARK_GAP_DAYS) if max_gap_days is None else max_gap_days
        index = bisect.bisect_right(days, day) - 1
        if index < 0 or (day - days[index]).days > limit:
            return None
        return days[index], self._series[code][days[index]]

    def at(self, code: str, day: date, max_gap_days: int | None = None) -> float | None:
        found = self.observed(code, day, max_gap_days)
        return None if found is None else found[1]

    def latest(self, code: str) -> tuple[date, float] | None:
        days = self._days.get(code)
        return (days[-1], self._series[code][days[-1]]) if days else None


@dataclass(frozen=True)
class Attribution:
    """연결 대상이 아닌(look-through) 차입이 리츠에 귀속되는 몫. share가 None이면 정하지 못한 것이고 basis에 이유가 있다."""

    share: float | None
    basis: str


def type_key(debt: Any) -> str:
    if debt.instrument == "loan":
        if debt.collateral_type == "real_estate_lien":
            return "loan:real_estate_lien"
        if debt.collateral_type == "equity_or_fund_unit_pledge":
            return "loan:equity_pledge"
        return "loan"
    return debt.instrument


def currency_of(debt: Any) -> str:
    return debt.original_currency or "KRW"


def is_krw(debt: Any) -> bool:
    return currency_of(debt) == "KRW"


def is_lookthrough(debt: Any) -> bool:
    return bool(debt.lookthrough_only) or debt.consolidation_scope == "non_consolidated_lookthrough"


def pool_key(debt: Any) -> str:
    """가산금리 표본을 나누는 기준. 원화는 차입 유형, 외화는 통화(외화 표본은 적어서 유형까지 나누지 않는다)."""
    return type_key(debt) if is_krw(debt) else currency_of(debt)


def benchmark_for(debt: Any) -> str | None:
    """이 차입을 차환할 때 붙일 기준금리 이름. 그 통화에서 지원하지 않는 기준금리나 통화는 None."""
    currency = currency_of(debt)
    if currency == "KRW":
        allowed: tuple[str, ...] = KRW_BENCHMARKS
    elif currency in CURRENCY_BENCHMARK:
        allowed = (CURRENCY_BENCHMARK[currency],)
    else:
        return None
    if debt.benchmark_index:
        return debt.benchmark_index if debt.benchmark_index in allowed else None
    if currency == "KRW":
        return LOAN_BENCHMARK if debt.instrument == "loan" else BOND_BENCHMARK
    return CURRENCY_BENCHMARK[currency]


def benchmark_problem(debt: Any) -> str:
    """benchmark_for가 None일 때 그 이유."""
    currency = currency_of(debt)
    if currency != "KRW" and currency not in CURRENCY_BENCHMARK:
        return f"{currency} 차입은 환율과 기준금리를 아직 연결하지 않았다"
    return f"기준금리 {debt.benchmark_index}는 {currency} 차입에서 아직 지원하지 않는다"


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


def is_convertible(debt: Any) -> bool:
    """전환사채. 금리에 주식 전환권 값이 섞여 있어 가산금리 표본으로 쓰지 않는다."""
    bond_type = (getattr(debt, "bond_type", None) or "").lower()
    return any(marker in bond_type for marker in CONVERTIBLE_MARKERS)


def issue_key(debt: Any, spread: float) -> tuple[Any, ...] | None:
    """한 번의 사채 발행을 인수 기관별로 나눠 적은 행을 한 표본으로 묶는 기준. 대출과, 차입일이나 만기를 모르는 사채는 묶지 않는다."""
    if debt.instrument == "loan" or debt.drawdown_date is None or debt.maturity_date is None:
        return None
    return (getattr(debt, "reit_id", None), debt.instrument, debt.drawdown_date, debt.maturity_date, known_rate(debt), spread)


def _krw_spread(debt: Any, history: BenchmarkHistory, seen_issues: set[tuple[Any, ...]]) -> float | None:
    """원화 차입의 가산금리 표본 값(공시 값, 없으면 거꾸로 구한 값). 전환사채와 이미 센 발행은 None."""
    if is_convertible(debt):
        return None
    spread = disclosed_spread(debt)
    if spread is None:
        spread = implied_spread(debt, history)
    if spread is None:
        return None
    issue = issue_key(debt, spread)
    if issue is not None:
        if issue in seen_issues:
            return None
        seen_issues.add(issue)
    return spread


def spread_samples(debts: Iterable[Any], history: BenchmarkHistory) -> dict[str, list[float]]:
    """유형별 가산금리 표본. 원화는 공시 값과 거꾸로 구한 값을 차입 유형별로, 외화는 공시 값만 통화별로 모은다.

    담보 불명 대출은 대출 전체 표본을 쓴다. 외화 고정금리 차입은 금리에서 차입일 기준금리를 빼도 스왑 같은 사정이 섞여 있어
    가산금리로 보지 않는다. 같은 외화 차입이 정정 공시로 두 번 들어와 있어도 한 건으로 센다.
    원화는 전환사채를 빼고, 같은 사채 발행을 인수 기관별로 나눈 행(리츠, 종류, 차입일, 만기, 금리, 가산금리가 같다)은 한 건으로 센다.
    """
    samples: dict[str, list[float]] = {}
    seen_foreign: set[tuple[Any, ...]] = set()
    seen_issues: set[tuple[Any, ...]] = set()
    for debt in debts:
        if benchmark_for(debt) is None:
            continue
        spread = disclosed_spread(debt)
        if is_krw(debt):
            spread = _krw_spread(debt, history, seen_issues)
        elif spread is not None:
            marker = (getattr(debt, "reit_id", None), currency_of(debt), spread, debt.amount_million_krw)
            if marker in seen_foreign:
                continue
            seen_foreign.add(marker)
        if spread is None:
            continue
        keys = {pool_key(debt)}
        if is_krw(debt) and debt.instrument == "loan":
            keys.add("loan")
        for key in keys:
            samples.setdefault(key, []).append(spread)
    return samples


def instrument_samples(debts: Iterable[Any], history: BenchmarkHistory) -> dict[str, list[float]]:
    """한 리츠의 원화 가산금리 표본을 대출, 담보부사채, 무담보사채별로 모은다(유형 표본이 모자랄 때의 대체 기준).
    전환사채와 같은 발행의 중복 행은 spread_samples와 같은 규칙으로 뺀다."""
    samples: dict[str, list[float]] = {}
    seen_issues: set[tuple[Any, ...]] = set()
    for debt in debts:
        if not is_krw(debt) or benchmark_for(debt) is None:
            continue
        spread = _krw_spread(debt, history, seen_issues)
        if spread is not None:
            samples.setdefault(debt.instrument, []).append(spread)
    return samples


def label(debt: Any) -> str:
    who = debt.lender or debt.fund_or_trust_name or debt.bond_type or "이름 없음"
    return f"{TYPE_LABELS.get(type_key(debt), debt.instrument)} · {who}"


def principal_krw(debt: Any, fx: Mapping[str, float] | None) -> tuple[float | None, str, float | None]:
    """(원금 원화, 근거, 쓴 환율). 외화는 원래 통화 금액에 지금 환율을 곱하고, 환율이 없으면 공시의 원화 환산액을 쓴다."""
    disclosed = float(debt.amount_million_krw) * 1e6 if debt.amount_million_krw is not None else None
    if is_krw(debt):
        return disclosed, "공시의 원화 금액", None
    currency = currency_of(debt)
    original = getattr(debt, "amount_original", None)
    rate = (fx or {}).get(currency)
    if original is not None and rate:
        return float(original) * rate, f"{currency} {float(original):,.0f} x 환율 {rate:,.2f}원", rate
    if disclosed is not None:
        return disclosed, "공시의 원화 환산액(지금 환율이나 원래 통화 금액이 없다)", None
    return None, "", None


@dataclass
class LoanPlan:
    loans: list[Loan] = field(default_factory=list)
    included: list[dict[str, Any]] = field(default_factory=list)  # 화면에 보여 줄 근거(loans와 같은 순서)
    excluded: list[dict[str, Any]] = field(default_factory=list)  # {name, reason, principal_krw}
    not_due: int = 0  # 만기가 1년보다 먼 차입 수
    already_matured: int = 0  # 이미 만기가 지난 차입 수(공시 이후 갈아탔을 수 있다)


def _exclude(plan: LoanPlan, debt: Any, reason: str, fx: Mapping[str, float] | None = None) -> None:
    amount, _, _ = principal_krw(debt, fx)
    plan.excluded.append({"name": label(debt), "reason": reason, "principal_krw": amount, "currency": currency_of(debt)})


def plan_loans(
    debts: Iterable[Any],
    *,
    today: date,
    history: BenchmarkHistory,
    type_samples: Mapping[str, Sequence[float]],
    own_samples: Mapping[str, Sequence[float]],
    fx: Mapping[str, float] | None = None,
    attributions: Mapping[int, Attribution] | None = None,
    current: Mapping[str, float] | None = None,
) -> LoanPlan:
    """한 리츠의 차입 목록에서 1년 안에 만기가 오는 것만 골라 엔진 입력(Loan)으로 바꾼다.

    own_samples는 이 리츠의 차입에서 나온 가산금리 표본(종류별: loan, secured_bond, unsecured_bond).
    fx는 통화별 지금 환율(원, 1단위당), attributions는 연결 대상이 아닌 차입(debt.id)의 리츠 귀속 몫,
    current는 엔진에 넘길 지금의 기준금리(없는 기준금리를 쓰는 차입은 이유를 달아 뺀다. None이면 확인하지 않는다).
    """
    plan = LoanPlan()
    horizon = today + timedelta(days=HORIZON_DAYS)
    for debt in debts:
        if debt.maturity_date is None:
            _exclude(plan, debt, UNKNOWN_MATURITY, fx)
            continue
        if debt.maturity_date < today:
            plan.already_matured += 1
            continue
        if debt.maturity_date > horizon:
            plan.not_due += 1
            continue

        currency = currency_of(debt)
        if not is_krw(debt) and currency not in CURRENCY_BENCHMARK:
            _exclude(plan, debt, benchmark_problem(debt), fx)
            continue

        share, share_basis = 1.0, None
        if is_lookthrough(debt):
            attribution = (attributions or {}).get(getattr(debt, "id", None))
            if attribution is None:
                _exclude(plan, debt, "연결 대상이 아닌 차입이라 리츠 귀속 지분율이 필요한데, 지분 구조 자료가 없다", fx)
                continue
            if attribution.share is None:
                _exclude(plan, debt, attribution.basis, fx)
                continue
            share, share_basis = attribution.share, attribution.basis

        principal, principal_basis, fx_rate = principal_krw(debt, fx)
        if principal is None:
            _exclude(plan, debt, "금액을 알 수 없다", fx)
            continue
        benchmark = benchmark_for(debt)
        if benchmark is None:
            _exclude(plan, debt, benchmark_problem(debt), fx)
            continue
        if current is not None and benchmark not in current:
            _exclude(plan, debt, f"기준금리 {benchmark}의 지금 값이 없다(python -m app.benchmarks로 받는다)", fx)
            continue
        benchmark_basis = "공시된 기준금리" if debt.benchmark_index else (
            f"공시에 기준금리 이름이 없어 {currency}의 기본 기준금리 {benchmark}로 봤다" if not is_krw(debt)
            else f"공시에 기준금리 이름이 없어 {'대출' if debt.instrument == 'loan' else '사채'}의 기본 기준금리 {benchmark}로 봤다"
        )

        disclosed = disclosed_spread(debt)
        rate = known_rate(debt)
        rate_basis = DISCLOSED_RATE
        if rate is None:
            if disclosed is not None and debt.snapshot_as_of is not None:
                base = history.at(benchmark, debt.snapshot_as_of)
                if base is not None:
                    rate, rate_basis = base + disclosed, f"공시 기준일({debt.snapshot_as_of}) {benchmark} + 가산금리"
        if rate is None:
            _exclude(plan, debt, "현재 금리를 알 수 없다", fx)
            continue

        if disclosed is not None:
            spread, basis = (disclosed, disclosed), DISCLOSED_SPREAD
        elif is_krw(debt):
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
                _exclude(plan, debt, "가산금리를 추정할 근거가 없다", fx)
                continue
        else:
            pool = type_samples.get(currency, [])
            if len(pool) >= MIN_TYPE_SAMPLE:
                spread = (percentile(pool, SPREAD_PERCENTILES[0]), percentile(pool, SPREAD_PERCENTILES[1]))
                basis = f"같은 통화({currency}) 공시 가산금리 {len(pool)}건의 16~84% 분위"
            elif pool:
                spread = (min(pool), max(pool))
                basis = (
                    f"같은 통화({currency}) 공시 가산금리 {len(pool)}건의 최소~최대(표본이 5건에 못 미쳐 분위를 쓰지 않았다)"
                    if len(pool) > 1
                    else f"같은 통화({currency}) 공시 가산금리 1건을 그대로 썼다(표본이 1건뿐이라 실제와 다를 수 있다)"
                )
            else:
                _exclude(plan, debt, f"가산금리를 추정할 근거가 없다(같은 통화 {currency}의 공시 가산금리가 없다)", fx)
                continue

        plan.loans.append(Loan(label(debt), principal, rate, benchmark, spread, share=share))
        plan.included.append(
            {
                "name": label(debt),
                "principal_krw": principal,
                "currency": currency,
                "amount_original": float(debt.amount_original) if not is_krw(debt) and getattr(debt, "amount_original", None) is not None else None,
                "fx_krw_per_unit": fx_rate,
                "principal_basis": principal_basis,
                "share": share,
                "share_basis": share_basis,
                "current_rate_pct": round(rate, 4),
                "rate_basis": rate_basis,
                "benchmark": benchmark,
                "benchmark_basis": benchmark_basis,
                "spread_low_pct": round(spread[0], 4),
                "spread_high_pct": round(spread[1], 4),
                "spread_basis": basis,
                "spread_disclosed": disclosed is not None,
                "maturity_date": debt.maturity_date.isoformat(),
            }
        )
    return plan

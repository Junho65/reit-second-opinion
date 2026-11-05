"""차환 후 배당 계산 엔진.

기획서의 산식을 그대로 옮긴 순수 계산 모듈이다. DB, 네트워크, LLM에 기대지 않으므로
같은 입력이면 항상 같은 결과가 나온다.

    차환 금리   = 기준금리 + 금리 충격 + 가산금리
    이자 변화   = 차입금 × 지분율 × (차환 금리 − 기존 금리)      (연간, 원)
    주당 배당   = 현재 배당 − 이자 변화 ÷ 주식 수 ÷ 연간 배당 횟수
    주가 범위   = 차환 후 연 배당 × 주가 배수(현재 주가 ÷ 현재 연 배당)

가산금리는 같은 유형 공시 차입의 16~84% 분위 범위로 받으므로 결과도 범위다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

PERIODS_PER_YEAR = 2  # 반기 배당


@dataclass(frozen=True)
class Loan:
    """1년 안에 만기가 오는 차입 1건."""

    name: str
    principal_krw: float
    rate_pct: float
    benchmark: str  # 차환 때 붙일 기준금리 이름(예: "CD", "SOFR")
    spread_pct: tuple[float, float]  # 가산금리 범위(낮은 값, 높은 값), %p
    share: float = 1.0  # 리츠에 귀속되는 지분율(자리츠 등 연결 대상 아닌 몫은 제외)


@dataclass(frozen=True)
class RefinanceResult:
    """각 항목은 (낮은 값, 높은 값) 범위."""

    extra_interest_krw: tuple[float, float]  # 연간 이자 증가
    dps: tuple[float, float]  # 차환 후 1회 주당 배당
    price: tuple[float, float]  # 배당을 주가로 환산한 값


def _extra_interest(
    loans: Iterable[Loan], benchmarks: Mapping[str, float], shift_pct: float, side: int
) -> float:
    total = 0.0
    for loan in loans:
        base = benchmarks.get(loan.benchmark)
        if base is None:
            raise ValueError(f"기준금리 '{loan.benchmark}'가 없습니다 ({loan.name})")
        refi_rate = base + shift_pct + loan.spread_pct[side]
        total += loan.principal_krw * loan.share * (refi_rate - loan.rate_pct) / 100
    return total


def extra_interest(
    loans: Iterable[Loan], benchmarks: Mapping[str, float], shift_pct: float = 0.0
) -> tuple[float, float]:
    """차환했을 때 늘어나는 연간 이자의 (낮은 값, 높은 값). 주식 수, 배당, 주가가 없어도 계산된다."""
    loans = list(loans)
    return (
        _extra_interest(loans, benchmarks, shift_pct, 0),
        _extra_interest(loans, benchmarks, shift_pct, 1),
    )


def _validate(loans: list[Loan], shares: float, price: float, dps: float) -> None:
    if shares <= 0:
        raise ValueError("주식 수는 0보다 커야 합니다")
    if price <= 0:
        raise ValueError("주가는 0보다 커야 합니다")
    if dps <= 0:
        raise ValueError("현재 배당은 0보다 커야 합니다")
    for loan in loans:
        if loan.principal_krw < 0:
            raise ValueError(f"차입금은 0 이상이어야 합니다 ({loan.name})")
        if not 0 <= loan.share <= 1:
            raise ValueError(f"지분율은 0~1 사이여야 합니다 ({loan.name})")
        if loan.spread_pct[0] > loan.spread_pct[1]:
            raise ValueError(f"가산금리 범위는 (낮은 값, 높은 값) 순서여야 합니다 ({loan.name})")


def refinance(
    loans: Iterable[Loan],
    benchmarks: Mapping[str, float],
    *,
    dps: float,
    shares: float,
    price: float,
    shift_pct: float = 0.0,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> RefinanceResult:
    """만기 차입을 현재 기준금리로 차환할 때의 배당과 주가 범위를 계산한다.

    dps는 현재 1회(반기) 주당 배당, shift_pct는 기준금리가 더 움직이는 폭(%p)이다.
    """
    loans = list(loans)
    _validate(loans, shares, price, dps)

    extra_low, extra_high = extra_interest(loans, benchmarks, shift_pct)

    # 이자가 많이 늘수록 배당이 적으므로 높은 가산금리가 낮은 배당이 된다.
    dps_high = dps - extra_low / shares / periods_per_year
    dps_low = dps - extra_high / shares / periods_per_year

    multiple = price / (dps * periods_per_year)
    return RefinanceResult(
        extra_interest_krw=(extra_low, extra_high),
        dps=(dps_low, dps_high),
        price=(dps_low * periods_per_year * multiple, dps_high * periods_per_year * multiple),
    )

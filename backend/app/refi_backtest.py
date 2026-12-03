"""차환 가정의 과거 사례 검증. 실행은 `python -m app.refi_backtest`(DB를 읽기만 하고 아무것도 쓰지 않는다).

기획서의 지표: 차환 계산은 "과거 사례의 실제 금리가 가정 범위에 든 비율"로 평가한다. 가정 범위는 차환 후 배당 계산이 쓰는 것과 같다:
`기준금리(예측 시점 값) + 가산금리 16~84% 분위(같은 유형의 공시 차입)`. 이 도구는 옛 차입이 만기가 되어 새 차입으로 갈아탄 사례마다
(1) 예측 시점에 배포된 규칙(app.refi_inputs.plan_loans)을 옛 차입 하나에 그대로 적용해 가정 범위를 만들고, (2) 새 차입의 실제 금리가
그 범위에 드는지 본다.

계산하기 전에 정한 규칙(결과를 보고 바꾸지 않는다):
- 사례 목록은 아래 PAIRS다. 옛 차입이 새 차입으로 대체된 연결(debt.superseded_by_id) 64건 중, 새 차입의 차입일이 옛 차입의 만기일 앞뒤
  7일 안이고 새 만기가 더 뒤인 것만 갈아타기로 본다. 나머지는 같은 차입의 정정이나 다시 올린 공시다(만기와 차입일이 그대로이거나 금리만
  채운 행). 금리가 새로 공시되지 않았거나(케이탑 우리은행 110억) 옛 차입이 8일짜리 브리지 어음뿐인 것은 뺀다.
- 브리지: 만기가 31일 이내인 중간 차입은 건너뛰고 그 뒤 차입의 금리를 실제로 본다(롯데리츠 2026-10: 사채 만기 -> 2주 브리지 -> 1년 담보부사채).
- 한 새 차입에 옛 차입이 여럿이면 하나로 센다(이지스레지던스리츠 900억 대출 하나에 단기 사채 셋). 원금이 가장 큰 옛 차입을 쓴다.
- 예측 시점 t0는 옛 차입 행의 기준일(snapshot_as_of)이다. 그날 공시에 이미 보이는 차입 목록이다. 기준금리는 t0 또는 그 직전 값이다.
- 가산금리 표본은 세 가지로 만들어 모두 보인다. 주된 값은 pit다.
    pit     표본 = 일괄 적재 목록의 차입 중 t0까지 차입한 것(차입일이 없으면 기준일이 t0 이전인 것). 그때 이미 있던 차입이다.
    strict  표본 = 기준일이 t0 이전인 일괄 적재 목록의 차입만. 그날 공시로 실제 볼 수 있었던 목록이라 가장 엄격하나 표본이 작다.
    shipped 표본 = 지금 배포된 표본 전부(미래 정보가 섞인 참고 값. 가장 느슨하다).
  새 차입은 공시 승인으로 들어온 행이라 어느 표본에도 들어 있지 않다(정답이 표본에 섞이지 않는다).
- 맞았다는 기준: 실제 금리가 [기준금리 + 가산금리 하한, 기준금리 + 가산금리 상한] 안(0%p 시나리오), 화면의 -1~+1%p 시나리오 전체를 합친 범위 안,
  그리고 예측 시점의 기준금리 대신 실제 차입일의 기준금리를 쓴 범위 안(기준금리 변동을 맞히지 못한 몫을 떼어 가산금리 표본만 본다).
- 비교 기준은 "금리가 그대로"(새 금리 = 옛 금리)다.
- 실제 금리의 정의(첫 실행 뒤 원문 대조에서 고친 것): 새 차입이 변동금리면 DB의 금리는 보고서 기준일(2026-09-30)의 값이지 차입일의 금리가
  아니다(케이탑리츠 5건, 분기보고서의 "3개월 CD + 0.81%" 각주). 이 경우 실제 금리는 `차입일의 기준금리 + 공시 가산금리`로 다시 만들고,
  그 기준금리를 받지 않았으면(MOR) 실제 금리를 알 수 없어 사례에서 뺀다. 고정금리는 공시된 금리를 그대로 쓴다. 이 수정은 결과를 본 뒤에
  했고, 이유는 결과를 맞추려는 것이 아니라 날짜가 다른 값을 견주었기 때문이다(고치기 전 숫자는 README에 함께 적는다).

한계(결과와 함께 적는다): 사례가 스무 건 안팎이고 한 리츠가 많이 차지한다(SK리츠의 3개월 단기사채 7건은 같은 어음의 연속이다). 일괄 적재
목록은 리츠마다 가장 최근 기준일 하나뿐이라 그 전에 갚은 차입은 표본에 없다(pit의 생존 편향). 사례는 2026년 3~10월에 몰려 있다.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.refi_inputs import (
    SUPPORTED_BENCHMARKS,
    BenchmarkHistory,
    benchmark_for,
    instrument_samples,
    known_rate,
    plan_loans,
    spread_samples,
    type_key,
)

NEAR_DAYS = 7  # 새 차입의 차입일이 옛 차입의 만기일 앞뒤로 이 일수 안이면 갈아타기로 본다
BRIDGE_DAYS = 31  # 이 일수 이하의 중간 차입은 브리지로 보고 건너뛴다
SHORT_TERM_DAYS = 100  # 새 차입의 기간이 이 일수 이하면 단기 롤오버(3개월 어음)
POOL_MODES = ("pit", "strict", "shipped")
SHIFTS = (-1.0, 0.0, 1.0)


@dataclass(frozen=True)
class Pair:
    """옛 차입이 새 차입으로 바뀐 사례 하나. id는 개발 DB의 debt.id이고, 나머지는 행이 맞는지 확인하는 값이다."""

    old_id: int
    new_id: int
    reit: str
    new_rate: float  # 새 차입의 공시 금리(행과 맞는지 확인한다)
    via: tuple[int, ...] = ()  # 건너뛴 브리지 차입의 id
    note: str = ""


PAIRS: tuple[Pair, ...] = (
    Pair(1160, 1618, "NH올원리츠", 5.50, note="농협은행 외 3곳 대출 850억 -> 에프엔에이원 대출(새 행은 450억으로 정정)"),
    # SK리츠: 3개월 무담보 단기사채의 연속 차환(같은 어음이 이어진다)
    Pair(1205, 1540, "SK리츠", 3.41, note="단기사채 1,500억 1회차"),
    Pair(1540, 1574, "SK리츠", 3.71, note="단기사채 1,500억 2회차"),
    Pair(1197, 1541, "SK리츠", 3.40, note="사채 950억(2024-05 발행) -> 6주 단기사채"),
    Pair(1541, 1549, "SK리츠", 4.56, note="단기사채 950억 2회차"),
    Pair(1549, 1605, "SK리츠", 3.96, note="단기사채 3회차(850억으로 줄어듦)"),
    Pair(1206, 1544, "SK리츠", 3.56, note="단기사채 1,000억 1회차"),
    Pair(1544, 1583, "SK리츠", 3.73, note="단기사채 1,000억 2회차"),
    # 롯데리츠
    Pair(1241, 1552, "롯데리츠", 4.80, note="무담보 단기사채 1,070억 -> 960억(2026-07)"),
    Pair(1232, 1615, "롯데리츠", 4.64, via=(1606,), note="담보부사채 500억 -> 2주 브리지(4.05%) -> 1년 담보부사채"),
    Pair(1233, 1616, "롯데리츠", 4.844, via=(1611,), note="담보부사채 750억 -> 2주 브리지(4.05%) -> 2년 담보부사채"),
    # 이지스레지던스리츠: 사모 사채 -> 한국투자증권 3개월 단기사채(4.30%) -> 에프엔아이알제일차 대출 900억(5.80%)
    Pair(1346, 1530, "이지스레지던스리츠", 4.30, note="사모 사채 220억(6.85%) -> 3개월 단기사채"),
    Pair(1349, 1531, "이지스레지던스리츠", 4.30, note="사모 사채 350억(4.10%) -> 3개월 단기사채"),
    Pair(1347, 1533, "이지스레지던스리츠", 4.30, note="사모 사채 100억(4.70%) -> 3개월 단기사채"),
    Pair(1531, 1546, "이지스레지던스리츠", 5.80, note="단기사채 3건(350억 대표)이 하나의 900억 대출로 합쳐짐. 유형이 사채에서 대출로 바뀜"),
    Pair(1351, 1542, "이지스밸류플러스리츠", 5.50, note="무담보 사채 550억(4.10%) -> 삼성증권 대출 550억. 유형이 사채에서 대출로 바뀜"),
    # 케이탑리츠: 은행 대출 만기 연장(1년)
    Pair(1368, 1529, "케이탑리츠", 4.05, note="신한은행 66억 -> 농협은행 66억(MOR 6개월 + 0.42%)"),
    Pair(1370, 1532, "케이탑리츠", 4.03, note="신한은행 35억 -> CD 91일 + 0.81%"),
    Pair(1364, 1545, "케이탑리츠", 3.90, note="국민은행 30억 -> CD 91일 + 0.78%"),
    Pair(1369, 1560, "케이탑리츠", 3.63, note="신한은행 120억 -> CD 91일 + 0.69%"),
    Pair(1366, 1561, "케이탑리츠", 3.44, note="농협은행 106억 -> 농협은행 MOR 3개월 + 0.50%"),
)


# ---- 사례 확인 ----

def realized_rate(debt: Any, history: BenchmarkHistory | None = None) -> tuple[float | None, str]:
    """새 차입이 차입일에 실제로 받은 금리와 그 근거(근거를 못 만들면 None과 이유).

    고정금리는 공시된 금리다. 변동금리의 공시 금리는 보고서 기준일의 값이라 차입일 금리가 아니므로, 지원하는 기준금리면
    `차입일의 기준금리 + 공시 가산금리`로 다시 만든다.
    """
    if getattr(debt, "rate_type", None) != "floating":
        rate = known_rate(debt)
        return (rate, "공시된 고정금리") if rate is not None else (None, "새 차입의 금리가 공시되지 않았다")
    bench = getattr(debt, "benchmark_index", None)
    if debt.spread_pct is None or bench not in SUPPORTED_BENCHMARKS:
        return None, f"변동금리인데 기준금리({bench or '이름 없음'})를 받지 않아 차입일의 금리를 알 수 없다(공시 금리는 보고서 기준일의 값이다)"
    if debt.drawdown_date is None or history is None:
        return None, "변동금리인데 차입일을 알 수 없다"
    base = history.at(bench, debt.drawdown_date)
    if base is None:
        return None, f"차입일({debt.drawdown_date})의 {bench} 값이 없다"
    return base + float(debt.spread_pct), f"차입일의 {bench} + 공시 가산금리 {float(debt.spread_pct):.2f}%p"


def check_pair(pair: Pair, rows: Mapping[int, Any], reit_names: Mapping[int, str]) -> list[str]:
    """사례가 규칙에 맞는지와 행이 기대한 것인지를 확인해 문제를 돌려준다(빈 목록이면 통과)."""
    problems: list[str] = []
    old, new = rows.get(pair.old_id), rows.get(pair.new_id)
    bridges = [rows.get(i) for i in pair.via]
    if old is None or new is None or any(b is None for b in bridges):
        return [f"debt 행이 없다(old {pair.old_id}, new {pair.new_id}, via {pair.via})"]
    for row in (old, new):
        if reit_names.get(row.reit_id) != pair.reit:
            problems.append(f"#{row.id}의 리츠가 {reit_names.get(row.reit_id)}이다({pair.reit}가 아니다)")
    rate = known_rate(new)  # 행에 적힌 공시 금리(변동금리면 보고서 기준일의 값)
    if rate is None or abs(rate - pair.new_rate) > 1e-9:
        problems.append(f"새 차입 #{new.id}의 금리가 {rate}이다({pair.new_rate}가 아니다)")
    if old.maturity_date is None:
        return problems + ["옛 차입의 만기가 없다"]
    previous_maturity = old.maturity_date
    for bridge in bridges:
        if bridge.drawdown_date is None or bridge.maturity_date is None:
            problems.append(f"브리지 #{bridge.id}의 날짜가 없다")
            return problems
        if abs((bridge.drawdown_date - previous_maturity).days) > NEAR_DAYS:
            problems.append(f"브리지 #{bridge.id}의 차입일이 앞 차입의 만기에서 {NEAR_DAYS}일보다 멀다")
        if (bridge.maturity_date - bridge.drawdown_date).days > BRIDGE_DAYS:
            problems.append(f"브리지 #{bridge.id}의 기간이 {BRIDGE_DAYS}일보다 길다")
        previous_maturity = bridge.maturity_date
    if new.drawdown_date is None or new.maturity_date is None:
        problems.append("새 차입의 날짜가 없다")
    else:
        if abs((new.drawdown_date - previous_maturity).days) > NEAR_DAYS:
            problems.append(f"새 차입의 차입일이 앞 차입의 만기에서 {NEAR_DAYS}일보다 멀다")
        if new.maturity_date <= previous_maturity + timedelta(days=NEAR_DAYS):
            problems.append("새 만기가 앞 만기보다 뒤가 아니다(같은 차입의 정정으로 보인다)")
    return problems


# ---- 한 사례의 계산 ----

def benchmarks_at(history: BenchmarkHistory, day: date) -> dict[str, float]:
    """그날 또는 직전의 지원하는 기준금리 값(차환 계산의 current와 같은 모양)."""
    out: dict[str, float] = {}
    for code in SUPPORTED_BENCHMARKS:
        value = history.at(code, day)
        if value is not None:
            out[code] = value
    return out


def pool_rows(mode: str, bulk: Sequence[Any], t0: date) -> list[Any]:
    """가산금리 표본이 될 일괄 적재 목록의 행. 모드 설명은 모듈 문서에 있다."""
    if mode == "shipped":
        return list(bulk)
    if mode == "strict":
        return [d for d in bulk if d.snapshot_as_of <= t0]
    if mode == "pit":
        return [d for d in bulk if (d.drawdown_date or d.snapshot_as_of) <= t0]
    raise ValueError(f"알 수 없는 표본 모드: {mode}")


@dataclass
class Outcome:
    pair: Pair
    mode: str
    reit: str
    computable: bool
    reason: str = ""  # 계산하지 못한 이유(규칙이 이 차입을 빼는 이유)
    t0: date | None = None
    horizon_days: int | None = None
    old_rate: float | None = None
    new_rate: float | None = None
    new_rate_basis: str = ""
    old_type: str | None = None
    new_type: str | None = None
    new_term_days: int | None = None
    principal_krw: float | None = None
    benchmark: str | None = None
    bench_t0: float | None = None
    bench_at_new: float | None = None
    spread_low: float | None = None
    spread_high: float | None = None
    spread_basis: str = ""
    range_low: float | None = None
    range_high: float | None = None
    hit: bool | None = None  # 실제 금리가 0%p 시나리오 범위 안
    hit_band: bool | None = None  # -1~+1%p 시나리오 전체 범위 안
    hit_oracle: bool | None = None  # 실제 차입일의 기준금리로 만든 범위 안
    err_mid: float | None = None  # 실제 - 범위 가운데(%p)
    err_unchanged: float | None = None  # 실제 - 옛 금리(%p)
    bench_move: float | None = None  # 차입일 기준금리 - t0 기준금리(%p)
    spread_in_range: bool | None = None  # 새 차입이 공시한 가산금리가 표본 범위 안(공시 기준금리가 이 규칙의 기준금리와 같을 때만)
    spread_note: str = ""

    @property
    def type_changed(self) -> bool | None:
        return None if self.old_type is None or self.new_type is None else self.old_type != self.new_type

    @property
    def short_term(self) -> bool | None:
        return None if self.new_term_days is None else self.new_term_days <= SHORT_TERM_DAYS


def evaluate_pair(
    pair: Pair,
    old: Any,
    new: Any,
    *,
    reit: str,
    mode: str,
    history: BenchmarkHistory,
    bulk: Sequence[Any],
) -> Outcome:
    """옛 차입 하나에 배포된 규칙(plan_loans)을 t0 시점으로 적용해 가정 범위를 만들고, 새 차입의 실제 금리와 견준다."""
    t0 = old.snapshot_as_of
    outcome = Outcome(pair=pair, mode=mode, reit=reit, computable=False, t0=t0)
    outcome.new_rate, outcome.new_rate_basis = realized_rate(new, history)
    outcome.old_type, outcome.new_type = type_key(old), type_key(new)
    if new.drawdown_date is not None and new.maturity_date is not None:
        outcome.new_term_days = (new.maturity_date - new.drawdown_date).days
    if outcome.new_rate is None:
        outcome.reason = outcome.new_rate_basis
        return outcome

    rows = pool_rows(mode, bulk, t0)
    reit_rows = [d for d in rows if d.reit_id == old.reit_id]
    plan = plan_loans(
        [old],
        today=t0,
        history=history,
        type_samples=spread_samples(rows, history),
        own_samples=instrument_samples(reit_rows, history),
        current=benchmarks_at(history, t0),
    )
    if not plan.loans:
        outcome.reason = plan.excluded[0]["reason"] if plan.excluded else "예측 시점에 1년 안에 만기가 오는 차입이 아니다"
        return outcome

    loan, shown = plan.loans[0], plan.included[0]
    outcome.computable = True
    outcome.horizon_days = (old.maturity_date - t0).days
    outcome.old_rate = loan.rate_pct
    outcome.principal_krw = loan.principal_krw
    outcome.benchmark = loan.benchmark
    outcome.bench_t0 = benchmarks_at(history, t0)[loan.benchmark]
    outcome.spread_low, outcome.spread_high = loan.spread_pct
    outcome.spread_basis = shown["spread_basis"]
    outcome.range_low = outcome.bench_t0 + outcome.spread_low
    outcome.range_high = outcome.bench_t0 + outcome.spread_high
    outcome.hit = outcome.range_low <= outcome.new_rate <= outcome.range_high
    outcome.hit_band = outcome.range_low + SHIFTS[0] <= outcome.new_rate <= outcome.range_high + SHIFTS[-1]

    taken = outcome.new_rate
    if new.drawdown_date is not None:
        at_new = history.at(loan.benchmark, new.drawdown_date)
        outcome.bench_at_new = at_new
        if at_new is not None:
            outcome.hit_oracle = at_new + outcome.spread_low <= taken <= at_new + outcome.spread_high
            outcome.bench_move = at_new - outcome.bench_t0
    outcome.err_mid = taken - (outcome.range_low + outcome.range_high) / 2
    outcome.err_unchanged = taken - loan.rate_pct

    if new.spread_pct is not None and new.benchmark_index == loan.benchmark:
        spread = float(new.spread_pct)
        outcome.spread_in_range = outcome.spread_low <= spread <= outcome.spread_high
    elif new.spread_pct is not None:
        outcome.spread_note = f"공시 기준금리 {new.benchmark_index or '이름 없음'}는 이 규칙의 {loan.benchmark}가 아니라 가산금리를 직접 견주지 않았다"
    else:
        outcome.spread_note = "공시된 가산금리가 없다"
    return outcome


# ---- 요약 ----

def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """이항 비율의 윌슨 95% 구간(0~100%)."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - half) * 100, min(1.0, centre + half) * 100)


@dataclass
class Summary:
    label: str
    n: int
    hit: int
    hit_band: int
    hit_oracle: int
    n_oracle: int
    median_abs_err_mid: float | None
    median_abs_err_unchanged: float | None
    closer_than_unchanged: int
    median_bench_move: float | None

    def ci(self) -> tuple[float, float]:
        return wilson(self.hit, self.n)


def summarize(label: str, outcomes: Sequence[Outcome]) -> Summary:
    ok = [o for o in outcomes if o.computable]
    oracle = [o for o in ok if o.hit_oracle is not None]
    mids = [abs(o.err_mid) for o in ok if o.err_mid is not None]
    keeps = [abs(o.err_unchanged) for o in ok if o.err_unchanged is not None]
    moves = [o.bench_move for o in ok if o.bench_move is not None]
    return Summary(
        label=label,
        n=len(ok),
        hit=sum(bool(o.hit) for o in ok),
        hit_band=sum(bool(o.hit_band) for o in ok),
        hit_oracle=sum(bool(o.hit_oracle) for o in oracle),
        n_oracle=len(oracle),
        median_abs_err_mid=statistics.median(mids) if mids else None,
        median_abs_err_unchanged=statistics.median(keeps) if keeps else None,
        closer_than_unchanged=sum(abs(o.err_mid) < abs(o.err_unchanged) for o in ok if o.err_mid is not None and o.err_unchanged is not None),
        median_bench_move=statistics.median(moves) if moves else None,
    )


def strata(outcomes: Sequence[Outcome]) -> list[tuple[str, list[Outcome]]]:
    ok = [o for o in outcomes if o.computable]
    groups: list[tuple[str, list[Outcome]]] = [("전체", ok)]
    groups += [
        ("같은 유형으로 갈아탐", [o for o in ok if o.type_changed is False]),
        ("유형이 바뀜(사채<->대출)", [o for o in ok if o.type_changed is True]),
        (f"단기 롤오버(새 차입 {SHORT_TERM_DAYS}일 이하)", [o for o in ok if o.short_term is True]),
        ("기간이 긴 차입", [o for o in ok if o.short_term is False]),
    ]
    for reit in sorted({o.reit for o in ok}):
        groups.append((f"리츠: {reit}", [o for o in ok if o.reit == reit]))
    return groups


def pct(k: int, n: int) -> str:
    return "-" if n == 0 else f"{k}/{n} ({k / n * 100:.0f}%)"


def render_summary(outcomes: Sequence[Outcome]) -> list[str]:
    lines = [f"{'구분':34}{'표본':>5}  {'범위 안(0%p)':>14}  {'95% 구간':>12}  {'-1~+1%p':>12}  {'실제 기준금리':>13}  {'|오차| 가운데':>12}  {'|오차| 그대로':>12}"]
    for label, group in strata(outcomes):
        s = summarize(label, group)
        lo, hi = s.ci()
        interval = "-" if s.n == 0 else f"{lo:.0f}~{hi:.0f}%"
        err = lambda v: "-" if v is None else f"{v:.2f}%p"  # noqa: E731
        lines.append(
            f"{label:34}{s.n:>5}  {pct(s.hit, s.n):>14}  {interval:>12}  {pct(s.hit_band, s.n):>12}  {pct(s.hit_oracle, s.n_oracle):>13}  "
            f"{err(s.median_abs_err_mid):>12}  {err(s.median_abs_err_unchanged):>12}"
        )
    return lines


def render_table(outcomes: Sequence[Outcome]) -> list[str]:
    lines = [
        f"{'리츠':10}{'옛 id':>6}{'새 id':>6} {'t0':10} {'남은 일':>6} {'원금(억)':>8} {'옛 금리':>7} {'기준':7}{'기준금리':>8} {'가산 범위':>12} {'가정 범위':>13} {'실제':>6} {'맞음':>4} {'±1':>3} {'실기준':>5} {'표본':>4}"
    ]
    for o in outcomes:
        if not o.computable:
            lines.append(f"{o.reit[:8]:10}{o.pair.old_id:>6}{o.pair.new_id:>6} {str(o.t0):10} 계산 못 함: {o.reason}")
            continue
        size = re.search(r"(\d+)건", o.spread_basis)
        lines.append(
            f"{o.reit[:8]:10}{o.pair.old_id:>6}{o.pair.new_id:>6} {str(o.t0):10} {o.horizon_days:>6} {o.principal_krw / 1e8:>8,.0f} {o.old_rate:>7.2f} {o.benchmark:7}{o.bench_t0:>8.2f}"
            f" {o.spread_low:>5.2f}~{o.spread_high:<5.2f} {o.range_low:>6.2f}~{o.range_high:<6.2f} {o.new_rate:>6.2f}"
            f" {'O' if o.hit else 'X':>4} {'O' if o.hit_band else 'X':>3} {'-' if o.hit_oracle is None else ('O' if o.hit_oracle else 'X'):>5} {size.group(1) if size else '?':>4}"
        )
    return lines


# ---- 원문 대조 ----

def rate_variants(rate: float) -> list[str]:
    text = f"{rate:.4f}".rstrip("0").rstrip(".")
    return sorted({text, f"{rate:.2f}", f"{rate:.3f}"}, key=len, reverse=True)


def rate_in_text(text: str, rate: float) -> bool:
    return any(re.search(rf"(?<![\d.]){re.escape(variant)}(?!\d)", text) for variant in rate_variants(rate))


@dataclass
class SourceCheck:
    pair: Pair
    extraction_id: int | None
    disclosure: str | None
    url: str | None
    rate_in_source: bool | None
    refinance_words: list[str] = field(default_factory=list)
    basis: str = "공시 원문"


REFINANCE_WORDS = ("차환", "상환", "만기", "대환")


def check_sources(session: Any, pairs: Sequence[Pair], rows: Mapping[int, Any]) -> list[SourceCheck]:
    """새 차입(과 브리지)을 만든 승인된 공시 원문에 그 금리가 그대로 있는지, 차환·상환 같은 말이 있는지 본다."""
    from app.models import DebtExtraction, Disclosure

    checks: list[SourceCheck] = []
    for pair in pairs:
        new = rows[pair.new_id]
        if new.extraction_id is None:
            checks.append(SourceCheck(pair, None, None, None, None))
            continue
        extraction = session.get(DebtExtraction, new.extraction_id)
        disclosure = session.get(Disclosure, extraction.disclosure_id) if extraction else None
        text = extraction.source_text if extraction else ""
        rate = known_rate(new)
        in_source = rate_in_text(text, rate) if rate is not None else None
        basis = "공시 원문"
        if in_source is False:
            # 자금차입 공시에 금리가 없으면(최종 금리 확정은 대표이사에게 위임) 정기보고서에서 읽어 채운 값이다. 그 근거 줄을 대조한다.
            evidence = [line for c in (new.corrections or []) for s in c.get("sources", []) for line in s.get("evidence", [])]
            fields = [f for c in (new.corrections or []) for f in [c.get("fields", {})]]
            spread = next((f.get("spread_pct") for f in fields if f.get("spread_pct")), None)
            if evidence and rate is not None and any(rate_in_text(line, rate) for line in evidence) and (spread is None or any(rate_in_text(line, float(spread)) for line in evidence)):
                in_source, basis = True, "정정 근거(정기보고서 원문 줄)"
        checks.append(
            SourceCheck(
                pair=pair,
                extraction_id=extraction.id if extraction else None,
                disclosure=f"{disclosure.filed_at} {disclosure.report_name}" if disclosure else None,
                url=disclosure.url if disclosure else None,
                rate_in_source=in_source,
                refinance_words=[w for w in REFINANCE_WORDS if w in text],
                basis=basis,
            )
        )
    return checks


# ---- 실행 ----

def load_inputs(session: Any) -> tuple[Mapping[int, Any], Mapping[int, str], Sequence[Any], BenchmarkHistory]:
    from sqlalchemy import select

    from app.current_debts import load_debt_view
    from app.models import Debt, Reit
    from app.refi_batch import load_history

    ids = {i for p in PAIRS for i in (p.old_id, p.new_id, *p.via)}
    rows = {d.id: d for d in session.scalars(select(Debt).where(Debt.id.in_(ids)))}
    reit_names = {r.id: r.name for r in session.scalars(select(Reit))}
    return rows, reit_names, load_debt_view(session).base, load_history(session)


def run(session: Any, modes: Sequence[str] = POOL_MODES) -> tuple[dict[str, list[Outcome]], dict[Pair, list[str]]]:
    rows, reit_names, bulk, history = load_inputs(session)
    problems = {pair: check_pair(pair, rows, reit_names) for pair in PAIRS}
    valid = [pair for pair in PAIRS if not problems[pair]]
    outcomes = {
        mode: [
            evaluate_pair(p, rows[p.old_id], rows[p.new_id], reit=reit_names[rows[p.old_id].reit_id], mode=mode, history=history, bulk=bulk)
            for p in valid
        ]
        for mode in modes
    }
    return outcomes, {pair: found for pair, found in problems.items() if found}


def main(argv: Sequence[str] | None = None) -> int:
    from sqlalchemy.orm import Session

    from app.db import make_engine

    parser = argparse.ArgumentParser(description="차환 가정의 과거 사례 검증(백테스트). DB를 읽기만 한다")
    parser.add_argument("--check-sources", action="store_true", help="새 차입을 만든 공시 원문에 금리가 그대로 있는지 대조한다")
    parser.add_argument("--json", type=Path, help="결과를 JSON으로도 저장한다")
    args = parser.parse_args(argv)

    with Session(make_engine()) as session:
        outcomes, problems = run(session)
        rows, _, _, _ = load_inputs(session)
        sources = check_sources(session, [p for p in PAIRS if p not in problems], rows) if args.check_sources else None

    print(f"사례 {len(PAIRS)}건 중 규칙 확인을 통과한 것 {len(PAIRS) - len(problems)}건")
    for pair, found in problems.items():
        print(f"  통과 못 함 #{pair.old_id}->#{pair.new_id}: {'; '.join(found)}")
    for mode in POOL_MODES:
        print()
        print(f"[가산금리 표본: {mode}]")
        if mode == "pit":
            print("\n".join(render_table(outcomes[mode])))
            print()
        print("\n".join(render_summary(outcomes[mode])))
    spread_rows = [o for o in outcomes["pit"] if o.computable]
    tested = [o for o in spread_rows if o.spread_in_range is not None]
    print()
    print(f"새 차입이 공시한 가산금리를 직접 견준 것(pit): {pct(sum(bool(o.spread_in_range) for o in tested), len(tested))}")
    for o in spread_rows:
        if o.spread_in_range is None:
            print(f"  견주지 않음 #{o.pair.new_id} {o.reit}: {o.spread_note}")
    if sources is not None:
        print()
        print("원문 대조(새 차입을 만든 공시)")
        for check in sources:
            state = f"{check.basis}에 금리 있음" if check.rate_in_source else "원문에서 금리를 못 찾음" if check.rate_in_source is False else "승인 공시가 아님"
            print(f"  #{check.pair.old_id}->#{check.pair.new_id} {check.pair.reit}: {state}; {check.disclosure}; 말: {','.join(check.refinance_words) or '-'}")
    if args.json:
        payload = {mode: [asdict(o) for o in found] for mode, found in outcomes.items()}
        args.json.write_text(json.dumps(payload, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

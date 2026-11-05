"""리츠별 차환 후 배당 범위를 미리 계산해 refi_cache에 넣는다. 실행은 `python -m app.refi_batch`.

입력은 DB에 있는 것뿐이다: 공시 차입(debt), 기준금리(benchmark_rate, python -m app.benchmarks), 시장 입력(reit_market,
python -m app.market). 금리 충격(shift)별로 한 줄씩 저장하고, 계산에 쓴 기준금리와 차입 목록, 뺀 차입과 그 이유를
assumptions에 함께 넣어 화면이 "이 가정으로 계산했다"를 보여 줄 수 있게 한다. 같은 (리츠, 기준일, 충격)은 덮어쓴다.
"""
from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Sequence

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.current_debts import load_debt_view
from app.engine.refinancing import extra_interest, refinance
from app.models import BenchmarkRate, Debt, DebtExtraction, Disclosure, RefiCache, Reit, ReitMarket
from app.refi_inputs import (
    BOND_BENCHMARK,
    HORIZON_DAYS,
    LOAN_BENCHMARK,
    SUPPORTED_BENCHMARKS,
    BenchmarkHistory,
    instrument_samples,
    label,
    plan_loans,
    spread_samples,
)

SHIFTS = (-1.0, 0.0, 1.0)  # 기준금리가 더 움직이는 폭(%p)
SPIKE_RATIO = 3.0  # 최근 배당이 직전 기 배당의 이 배수를 넘으면 일회성으로 본다
HIGH_YIELD_PCT = 20.0  # 연 환산 배당수익률이 이보다 높으면 경고한다


class MissingBenchmarks(RuntimeError):
    pass


@dataclass
class Run:
    stored: dict[str, int] = field(default_factory=dict)  # 리츠 이름 -> 저장한 행 수
    skipped: dict[str, str] = field(default_factory=dict)


def load_history(session: Session) -> BenchmarkHistory:
    series: dict[str, dict[date, float]] = {}
    for code, day, value in session.execute(select(BenchmarkRate.code, BenchmarkRate.as_of, BenchmarkRate.value_pct)):
        series.setdefault(code, {})[day] = float(value)
    return BenchmarkHistory(series)


def current_benchmarks(history: BenchmarkHistory) -> tuple[date, dict[str, float], dict[str, dict[str, Any]]]:
    """(기준일, 엔진에 넘길 기준금리, 화면에 보여 줄 근거). CD와 국고채 3년이 모두 있는 가장 최근 날을 기준일로 한다."""
    latest = {code: history.latest(code) for code in (LOAN_BENCHMARK, BOND_BENCHMARK)}
    if any(value is None for value in latest.values()):
        raise MissingBenchmarks("기준금리가 없다. 먼저 python -m app.benchmarks 를 실행해 달라")
    as_of = min(day for day, _ in latest.values())  # type: ignore[misc]
    values: dict[str, float] = {}
    shown: dict[str, dict[str, Any]] = {}
    for code in SUPPORTED_BENCHMARKS:
        value = history.at(code, as_of)
        if value is not None:
            values[code] = value
            shown[code] = {"value_pct": value, "as_of": as_of.isoformat()}
    return as_of, values, shown


def resolve_market(market: ReitMarket | None) -> tuple[dict[str, Any], list[str]]:
    """시장 입력에서 배당 환산에 쓸 수 있는 값과, 쓰지 못한 이유나 주의 문구를 만든다."""
    notes: list[str] = []
    if market is None:
        return {"usable": False}, ["시장 입력(주가, 주식 수, 배당)이 없어 이자 증가액만 계산했다"]

    price = float(market.price) if market.price else None
    dps = float(market.dps) if market.dps is not None else None
    periods = market.periods_per_year
    end = market.dps_period_end.isoformat() if market.dps_period_end else None

    if dps is None:
        notes.append(f"최근 기({end}) 배당이 없거나 공시에 숫자로 나오지 않아 배당 환산을 하지 않았다")
    elif dps <= 0:
        notes.append(f"최근 기({end}) 배당이 0이라 배당 환산을 하지 않았다")
        dps = None
    if dps is not None:
        history = (market.sources or {}).get("dps_history", {})
        earlier = [v for day, v in sorted(history.items()) if end and day < end and v is not None][-3:]
        if earlier and dps > SPIKE_RATIO * statistics.median(earlier):
            notes.append(
                f"최근 기({end}) 배당 {dps:,.0f}원이 직전 기 배당({', '.join(f'{v:,.0f}' for v in earlier)}원)의 "
                f"{SPIKE_RATIO:.0f}배를 넘어 일회성 배당으로 보고 배당 환산에서 뺐다"
            )
            dps = None
    if dps is not None and periods is None:
        notes.append("배당 주기를 알 수 없어 배당 환산을 하지 않았다")
    if dps is not None and price and periods:
        annual_yield = dps * periods / price * 100
        if annual_yield > HIGH_YIELD_PCT:
            notes.append(f"최근 배당을 연으로 환산한 수익률이 {annual_yield:.0f}%로 높다. 일회성 배당이 섞였는지 확인이 필요하다")
    if not price or not market.shares:
        notes.append("주가나 주식 수가 없어 배당 환산을 하지 않았다")

    usable = bool(dps and price and market.shares and periods)
    shown = {
        "usable": usable,
        "price": price,
        "shares": market.shares,
        "dps": dps,
        "dps_period_end": end,
        "periods_per_year": periods,
        "price_as_of": market.as_of.isoformat(),
    }
    return shown, notes


def newer_borrowings(session: Session, reit_id: int, snapshot: date | None) -> list[dict[str, Any]]:
    """차입 목록의 공시 기준일 뒤에 접수됐고 아직 사람이 처리(승인 또는 거절)하지 않은 자금차입 공시(표준 서식에서 읽은 항목과 원문 링크)."""
    handled = select(DebtExtraction.disclosure_id).where(DebtExtraction.status.in_(("approved", "rejected")))
    query = select(Disclosure).where(Disclosure.reit_id == reit_id, Disclosure.kind == "borrowing", Disclosure.id.not_in(handled))
    if snapshot is not None:
        query = query.where(Disclosure.filed_at > snapshot)
    rows = session.scalars(query.order_by(Disclosure.filed_at, Disclosure.rcept_no))
    out = []
    for disclosure in rows:
        parsed = disclosure.parsed or {}
        ok = parsed and "error" not in parsed
        out.append(
            {
                "filed_at": disclosure.filed_at.isoformat(),
                "report_name": disclosure.report_name,
                "url": disclosure.url,
                "amount_krw": parsed.get("amount_krw") if ok else None,
                "drawdown_date": parsed.get("drawdown_date") if ok else None,
                "maturity_date": parsed.get("maturity_date") if ok else None,
                "purpose": parsed.get("purpose") if ok else None,
                "term_hint": parsed.get("term_hint") if ok else None,
                "rate_hint": parsed.get("rate_hint") if ok else None,
                "correction": bool(parsed.get("correction")) if ok else None,
            }
        )
    return out


def applied_updates(session: Session, reit_id: int, debts: Sequence[Debt], snapshot: date | None) -> dict[str, list[dict[str, Any]]]:
    """승인한 공시가 차입 목록을 어떻게 바꿨는지(화면에 보여 줄 근거): 덧붙인 차입과, 그 때문에 뺀 기존 차입."""
    added = [
        {
            "name": label(debt),
            "principal_krw": float(debt.amount_million_krw) * 1e6 if debt.amount_million_krw is not None else None,
            "maturity_date": debt.maturity_date.isoformat() if debt.maturity_date else None,
            "filed_at": debt.snapshot_as_of.isoformat(),
            "url": debt.source_document,
            "rate_pct": float(debt.rate_pct) if debt.rate_pct is not None else None,
            "benchmark": debt.benchmark_index,
            "spread_pct": float(debt.spread_pct) if debt.spread_pct is not None else None,
        }
        for debt in debts
        if debt.extraction_id is not None
    ]
    replaced: list[dict[str, Any]] = []
    if snapshot is not None:
        old_rows = session.scalars(
            select(Debt).where(
                Debt.reit_id == reit_id, Debt.extraction_id.is_(None), Debt.snapshot_as_of == snapshot, Debt.superseded_by_id.is_not(None)
            ).order_by(Debt.id)
        ).all()
        newer = {d.id: d for d in session.scalars(select(Debt).where(Debt.id.in_([o.superseded_by_id for o in old_rows])))} if old_rows else {}
        for old in old_rows:
            new = newer.get(old.superseded_by_id)
            replaced.append(
                {
                    "name": label(old),
                    "principal_krw": float(old.amount_million_krw) * 1e6 if old.amount_million_krw is not None else None,
                    "maturity_date": old.maturity_date.isoformat() if old.maturity_date else None,
                    "replaced_by": label(new) if new else None,
                    "filed_at": new.snapshot_as_of.isoformat() if new else None,
                    "url": new.source_document if new else None,
                }
            )
    return {"added": added, "replaced": replaced}


def compute_refinancing(
    session: Session, *, today: date, shifts: Sequence[float] = SHIFTS, reit_names: Sequence[str] | None = None
) -> Run:
    run = Run()
    history = load_history(session)
    as_of, benchmarks, shown_benchmarks = current_benchmarks(history)

    # 리츠마다 가장 최근 공시 기준일의 차입 목록에, 그 뒤 승인한 공시의 차입을 덧붙이고 대체된 것을 뺀 것이 지금의 차입이다(current_debts.py).
    # 가산금리 표본은 일괄 적재 목록(대체된 행 포함)으로만 만든다. 새로 덧붙인 단기사채 같은 행이 유형별 분포를 흔들지 않게 하려는 것이다.
    view = load_debt_view(session)
    base_by_reit: dict[int, list[Debt]] = {}
    for debt in view.base:
        base_by_reit.setdefault(debt.reit_id, []).append(debt)
    type_samples = spread_samples(view.base, history)

    query = select(Reit).order_by(Reit.name)
    if reit_names:
        query = query.where(Reit.name.in_(reit_names))
    for reit in session.scalars(query):
        reit_debts = view.current.get(reit.id)
        if not reit_debts:
            run.skipped[reit.name] = "공시 차입 자료가 없다"
            continue

        plan = plan_loans(
            reit_debts, today=today, history=history, type_samples=type_samples,
            own_samples=instrument_samples(base_by_reit.get(reit.id, []), history),
        )
        market_row = session.scalar(
            select(ReitMarket).where(ReitMarket.reit_id == reit.id).order_by(ReitMarket.as_of.desc()).limit(1)
        )
        market, notes = resolve_market(market_row)

        snapshot = view.snapshot.get(reit.id)  # 일괄 적재 목록이 없고 승인한 공시만 있는 리츠는 None
        newer = newer_borrowings(session, reit.id, snapshot)
        applied = applied_updates(session, reit.id, reit_debts, snapshot)
        if applied["added"]:
            notes.append(
                f"차입 목록의 공시 기준일({snapshot}) 이후 자금차입 공시 중 확인해 반영한 차입이 {len(applied['added'])}건, "
                f"그 때문에 뺀 기존 차입이 {len(applied['replaced'])}건 있다"
            )
        if newer:
            since = f"공시 기준일({snapshot}) 이후" if snapshot else "확인 전"
            notes.append(
                f"차입 목록의 {since} 자금차입 공시가 {len(newer)}건 있다(정정 포함). "
                "아직 차입 목록에 반영하지 못해 이 계산이 최신이 아닐 수 있다"
            )

        assumptions = {
            "benchmarks": shown_benchmarks,
            "horizon": {"from": today.isoformat(), "to": (today + timedelta(days=HORIZON_DAYS)).isoformat()},
            "snapshot_as_of": snapshot.isoformat() if snapshot else None,
            "newer_borrowings": newer,
            "applied": applied,
            "loans": plan.included,
            "excluded": plan.excluded,
            "not_due": plan.not_due,
            "already_matured": plan.already_matured,
            "market": market,
            "notes": notes,
        }
        for shift in shifts:
            if market["usable"]:
                result = refinance(
                    plan.loans,
                    benchmarks,
                    dps=market["dps"],
                    shares=market["shares"],
                    price=market["price"],
                    shift_pct=shift,
                    periods_per_year=market["periods_per_year"],
                )
                extra, dps, price = result.extra_interest_krw, result.dps, result.price
            else:
                extra, dps, price = extra_interest(plan.loans, benchmarks, shift), (None, None), (None, None)
            values = {
                "reit_id": reit.id,
                "as_of": as_of,
                "shift_pct": shift,
                "extra_interest_low": extra[0],
                "extra_interest_high": extra[1],
                "dps_low": dps[0],
                "dps_high": dps[1],
                "price_low": price[0],
                "price_high": price[1],
                "assumptions": assumptions,
            }
            statement = insert(RefiCache).values(**values)
            update = {key: statement.excluded[key] for key in values if key not in ("reit_id", "as_of", "shift_pct")}
            update["computed_at"] = func.now()
            session.execute(
                statement.on_conflict_do_update(index_elements=["reit_id", "as_of", "shift_pct"], set_=update)
            )
        run.stored[reit.name] = len(shifts)
    return run


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    parser = argparse.ArgumentParser(description="리츠별 차환 후 배당 범위를 계산해 refi_cache에 넣는다")
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    parser.add_argument("--reit", nargs="*", help="이 리츠만(이름)")
    args = parser.parse_args(argv)

    try:
        with Session(make_engine()) as session, session.begin():
            run = compute_refinancing(session, today=args.today, reit_names=args.reit)
    except MissingBenchmarks as exc:
        print(exc)
        return 1
    print(f"저장 {len(run.stored)}곳, 건너뜀 {len(run.skipped)}곳")
    for name, why in run.skipped.items():
        print(f"  {name}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

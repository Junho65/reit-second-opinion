"""확인 대기(pending) 중인 추출 결과를 사람이 보고 승인하거나 거절한다. 실행은 `python -m app.extraction.review`.

승인하면 읽어 낸 차입(덩어리)마다 debt 행이 하나씩 덧붙는다(extraction_id로 어느 추출에서 왔는지 남긴다). 일괄 적재한 기준일 목록의
행은 고치지 않는다. 새 차입이 갚은 기존 차입과 정정으로 바뀐 이전 차입은 지우지 않고 superseded_by_id로 "이 새 행이 대체했다"고 표시한다
(차환 후 배당 계산이 같은 돈을 두 번 세지 않게 하는 장치이고, `revert`로 되돌릴 수 있다).

무엇을 대체했는지는 코드가 제안하되 확실한 것만 자동으로 적용한다.
- 같은 차입의 정정: 종류, 금액, 만기가 같은 남아 있는 차입(정정공시나 같은 내용의 재공시)
- 차환 대상: 공시의 "차환 대상" 문장에 적힌 금액과 만기일이 남아 있는 차입과 함께 맞는 것(문장 안에서 가까이 있어야 한다). "일부"가 들어 있으면 제외
- 만기 연장: 이름에 '연장'이 있고 대주와 금액이 같으며 기존 만기가 더 이른 것
금액만 맞는 것은 후보로만 보여 주고, 적용하려면 `--replace 덩어리번호:차입번호,...`로 직접 정한다.
같은 리츠의 공시는 접수 순서대로 승인해야 앞 공시가 만든 차입을 뒤 공시가 대체할 수 있다(한꺼번에 주면 코드가 순서대로 처리한다).
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.current_debts import load_debt_view
from app.extraction.checks import dates_at, normalize
from app.models import Debt, DebtExtraction, Disclosure, Reit
from app.refi_inputs import CURRENCY_BENCHMARK, label

_UNITS = {"조": 1e12, "억": 1e8, "만": 1e4}
_AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(조|억|만)\s*(?:원)?")
_WON = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3}){2,})\s*원")
PROXIMITY = 60  # 문장에서 금액과 날짜가 이 글자 수 안에 있으면 같은 차입을 가리킨다고 본다
DATE_TOLERANCE_DAYS = 3  # 주말이면 만기가 앞뒤로 며칠 밀린다
MAX_SHOWN_CANDIDATES = 3


class ApprovalError(RuntimeError):
    pass


def amounts_in(text: str) -> list[tuple[int, float]]:
    """글에 적힌 금액(원)과 위치. 1,070억원 / 66억 / 66,000,000,000원."""
    text = unicodedata.normalize("NFKC", text)
    found = [(m.start(), float(m.group(1).replace(",", "")) * _UNITS[m.group(2)]) for m in _AMOUNT.finditer(text)]
    found += [(m.start(), float(m.group(1).replace(",", ""))) for m in _WON.finditer(text)]
    return sorted(found)


def won_of(debt: Debt) -> float | None:
    return float(debt.amount_million_krw) * 1e6 if debt.amount_million_krw is not None else None


def close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= max(0.005 * max(a, b), 1e6)


def instrument_of(tranche: dict[str, Any]) -> str:
    """읽어 낸 종류를 debt.instrument(대출, 담보부사채, 무담보사채)로 바꾼다. '단기사채' 같은 기타는 사채로 본다."""
    kind = tranche["instrument"]
    if kind in ("loan", "secured_bond", "unsecured_bond"):
        return kind
    if "사채" in f"{tranche.get('bond_type') or ''}{tranche['label']}":
        return "secured_bond" if tranche.get("secured") else "unsecured_bond"
    raise ApprovalError(f"차입 종류를 정할 수 없다: {tranche['label']} (instrument={kind}). 모델 결과를 확인해 거절하거나 따로 처리해 달라")


def is_same_borrowing(debt: Debt, tranche: dict[str, Any]) -> bool:
    maturity = tranche.get("maturity_date")
    return (
        maturity is not None
        and debt.maturity_date is not None
        and debt.maturity_date.isoformat() == maturity
        and debt.instrument == instrument_of(tranche)
        and close(won_of(debt), tranche.get("amount_krw"))
    )


def shared_lender(debt: Debt, tranche: dict[str, Any]) -> bool:
    if not debt.lender:
        return False
    mine = normalize(debt.lender)
    return any(normalize(name) in mine or mine in normalize(name) for name in tranche.get("lenders") or [] if name)


def replaced_by_text(text: str | None, debts: Sequence[Debt]) -> tuple[list[tuple[Debt, str]], list[tuple[Debt, str]]]:
    """"차환 대상" 문장에서 남아 있는 차입을 찾는다. (확실한 것, 금액만 맞는 후보)."""
    strong: list[tuple[Debt, str]] = []
    weak: list[tuple[Debt, str]] = []
    if not text:
        return strong, weak
    text = unicodedata.normalize("NFKC", text)
    amounts, days, partial = amounts_in(text), dates_at(text), "일부" in text
    for debt in debts:
        won = won_of(debt)
        positions = [pos for pos, value in amounts if close(value, won)]
        if not positions:
            continue
        hit = None
        if debt.maturity_date is not None and not partial:
            for pos in positions:
                for day_pos, day in days:
                    if abs(day_pos - pos) <= PROXIMITY and abs((day - debt.maturity_date).days) <= DATE_TOLERANCE_DAYS:
                        hit = day
        if hit is not None:
            strong.append((debt, f"금액 {won / 1e8:,.0f}억과 만기 {hit}이 차환 대상 문장과 같다"))
        else:
            why = "일부만 갚는 것이라 직접 정해야 한다" if partial else "금액만 같다"
            weak.append((debt, f"금액 {won / 1e8:,.0f}억 일치, {why}"))
    return strong, weak


@dataclass
class TranchePlan:
    index: int
    tranche: dict[str, Any]
    instrument: str
    same: list[Debt] = field(default_factory=list)  # 정정이나 재공시로 이 덩어리가 대신하는 차입
    strong: list[tuple[Debt, str]] = field(default_factory=list)  # 자동 적용할 차환, 연장 대상
    weak: list[tuple[Debt, str]] = field(default_factory=list)  # 후보(직접 정해야 적용)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Plan:
    extraction: DebtExtraction
    disclosure: Disclosure
    reit: str
    tranches: list[TranchePlan]
    earlier_pending: list[DebtExtraction] = field(default_factory=list)  # 이 승인으로 함께 거절할(전부 겹치는) 앞선 대기 공시
    later_pending: list[DebtExtraction] = field(default_factory=list)  # 같은 차입을 다시 공시한 뒤의 대기 공시(그쪽을 승인하는 편이 낫다)
    earlier_other: list[DebtExtraction] = field(default_factory=list)  # 앞서 접수됐지만 겹치지 않는 대기 공시(먼저 처리해야 대체 관계가 맞는다)
    warnings: list[str] = field(default_factory=list)


def _order(row: tuple[DebtExtraction, Disclosure]) -> tuple[date, str]:
    return (row[1].filed_at or date.min, row[1].rcept_no)


def build_plan(session: Session, extraction_id: int, *, today: date | None = None) -> Plan:
    extraction = session.get(DebtExtraction, extraction_id)
    if extraction is None:
        raise ApprovalError(f"추출 {extraction_id}번이 없다")
    disclosure = session.get(Disclosure, extraction.disclosure_id)
    reit = session.get(Reit, extraction.reit_id)
    tranches = (extraction.result or {}).get("tranches", [])
    view = load_debt_view(session, [extraction.reit_id])
    current = view.current.get(extraction.reit_id, [])
    today = today or date.today()

    plan = Plan(extraction, disclosure, reit.name, [])
    if extraction.status != "pending":
        plan.warnings.append(f"이미 {extraction.status} 상태다")
    if not tranches:
        plan.warnings.append("읽어 낸 차입이 없다")
    if not (extraction.checks or {}).get("ok"):
        plan.warnings.append("원문 대조에서 오류가 났다(확인 필요). 승인하려면 --force가 필요하다")
    snapshot = view.snapshot.get(extraction.reit_id)
    if snapshot is not None and disclosure.filed_at is not None and disclosure.filed_at <= snapshot:
        plan.warnings.append(f"접수일이 차입 목록 기준일({snapshot}) 이전이라 이미 목록에 들어 있을 수 있다. 승인하려면 --force가 필요하다")

    for index, tranche in enumerate(tranches):
        tp = TranchePlan(index, tranche, instrument_of(tranche))
        tp.same = [d for d in current if is_same_borrowing(d, tranche)]
        taken = {d.id for d in tp.same}
        strong, weak = replaced_by_text(tranche.get("replaces"), [d for d in current if d.id not in taken])
        # 만기 연장: 이름에 '연장'이 있고 같은 대주, 같은 금액이며 기존 만기가 더 이른 차입
        if "연장" in f"{tranche['label']}{tranche.get('replaces') or ''}" and tranche.get("maturity_date"):
            for debt in current:
                if debt.id in taken or any(debt.id == s.id for s, _ in strong):
                    continue
                if shared_lender(debt, tranche) and close(won_of(debt), tranche.get("amount_krw")) and debt.maturity_date and debt.maturity_date.isoformat() < tranche["maturity_date"]:
                    strong.append((debt, f"만기 연장: 같은 대주, 같은 금액 {won_of(debt) / 1e8:,.0f}억, 기존 만기 {debt.maturity_date}가 더 이르다"))
        shown = {s.id for s, _ in strong} | taken
        tp.strong = strong
        tp.weak = [(d, why) for d, why in weak if d.id not in shown]
        maturity = tranche.get("maturity_date")
        if maturity and maturity < today.isoformat():
            tp.warnings.append(f"만기 {maturity}가 이미 지났다(차환 후 배당 계산에는 쓰이지 않고 기록으로만 남는다)")
        if maturity is None:
            tp.warnings.append("만기를 알 수 없다(계산에서 빠진다)")
        if tranche["rate_type"] == "undetermined":
            tp.warnings.append("금리가 확정되지 않았다(계산에서 빠진다)")
        if tranche.get("benchmark") == "OTHER":
            tp.warnings.append("지원하지 않는 기준금리라 계산에서 빠진다")
        currency = tranche.get("currency")
        if currency not in (None, "KRW") and currency not in CURRENCY_BENCHMARK:
            tp.warnings.append(f"{currency} 차입은 환율과 기준금리를 아직 연결하지 않아 계산에서 빠진다")
        plan.tranches.append(tp)

    # 같은 리츠의 다른 대기 공시 중 같은 차입을 다시 공시한 것(정정, 재공시)과, 먼저 처리해야 할 것
    mine, mine_order = totals(tranches), _order((extraction, disclosure))
    others = session.execute(
        select(DebtExtraction, Disclosure)
        .join(Disclosure, Disclosure.id == DebtExtraction.disclosure_id)
        .where(DebtExtraction.reit_id == extraction.reit_id, DebtExtraction.status == "pending", DebtExtraction.id != extraction.id)
    ).all()
    for other, other_disclosure in sorted(others, key=_order):
        theirs = totals((other.result or {}).get("tranches", []))
        earlier = _order((other, other_disclosure)) < mine_order
        if earlier and covers(mine, theirs):
            plan.earlier_pending.append(other)
        elif not earlier and covers(theirs, mine):
            plan.later_pending.append(other)
        elif earlier:
            plan.earlier_other.append(other)
    return plan


def totals(tranches: Sequence[dict[str, Any]]) -> dict[tuple[str, str], int] | None:
    """(종류, 만기)별 금액 합(백만원). 만기나 금액을 모르는 덩어리가 있으면 같은 차입인지 가릴 수 없어 None.
    한 공시가 나눠 낸 덩어리(고정금리분과 변동금리분 등)를 합쳐서 비교하려는 것이다."""
    out: dict[tuple[str, str], int] = {}
    for t in tranches:
        if not t.get("maturity_date") or not t.get("amount_krw"):
            return None
        try:
            key = (instrument_of(t), t["maturity_date"])
        except ApprovalError:
            return None
        out[key] = out.get(key, 0) + round(t["amount_krw"] / 1e6)
    return out or None


def covers(big: dict[tuple[str, str], int] | None, small: dict[tuple[str, str], int] | None) -> bool:
    """small의 (종류, 만기)가 모두 big에 같은 금액으로 들어 있으면 같은 차입을 다시 공시한 것으로 본다."""
    return bool(big and small) and all(key in big and abs(big[key] - value) <= max(0.005 * value, 1) for key, value in small.items())


def debt_from_tranche(extraction: DebtExtraction, disclosure: Disclosure, index: int, tranche: dict[str, Any]) -> Debt:
    quotes = {}
    for evidence in tranche.get("evidence", []):
        quotes.setdefault(evidence["field"], []).append(evidence["quote"])
    rate_type = {"fixed": "fixed", "floating": "floating"}.get(tranche["rate_type"])  # mixed, undetermined는 비워 둔다
    notes = (extraction.result or {}).get("notes")
    amount = tranche.get("amount_krw")
    return Debt(
        reit_id=extraction.reit_id,
        instrument=instrument_of(tranche),
        lender=", ".join(tranche.get("lenders") or []) or None,
        bond_type=tranche.get("bond_type"),
        amount_million_krw=Decimal(amount) / Decimal(1_000_000) if amount else None,
        original_currency=tranche.get("currency") or "KRW",
        rate_pct=tranche.get("fixed_rate_pct") if rate_type == "fixed" else None,
        spread_pct=tranche.get("spread_pct"),
        benchmark_index=tranche.get("benchmark") if rate_type == "floating" else None,
        rate_type=rate_type,
        rate_type_raw=" / ".join(quotes.get("rate_type", [])) or None,
        drawdown_date=date.fromisoformat(tranche["drawdown_date"]) if tranche.get("drawdown_date") else None,
        maturity_date=date.fromisoformat(tranche["maturity_date"]) if tranche.get("maturity_date") else None,
        secured=tranche.get("secured"),
        collateral_label_raw=tranche.get("collateral"),
        evidence="\n".join(f"{name}: {quote}" for name, items in quotes.items() for quote in items),
        remarks=f"{tranche['label']} · 공시 {disclosure.rcept_no}({disclosure.report_name})를 {extraction.model}가 읽음" + (f" · {notes}" if notes else ""),
        source_section="자금차입 공시",
        snapshot_as_of=disclosure.filed_at,
        source_document=disclosure.url,
        disclosure_id=disclosure.id,
        extraction_id=extraction.id,
        extraction_tranche=index,
        import_source=f"extraction:{extraction.id}",
    )


def approve(
    session: Session,
    extraction_id: int,
    *,
    replace: dict[int, Sequence[int]] | None = None,
    auto: bool = True,
    force: bool = False,
    note: str | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """추출 하나를 승인해 debt에 덧붙인다. replace는 {덩어리번호: [대체할 차입 번호]}. 한 트랜잭션 안에서만 쓰고 커밋은 호출한 쪽이 한다."""
    plan = build_plan(session, extraction_id, today=today)
    extraction = plan.extraction
    if extraction.status != "pending":
        raise ApprovalError(f"추출 {extraction_id}번은 이미 {extraction.status} 상태다")
    if not plan.tranches:
        raise ApprovalError(f"추출 {extraction_id}번에는 읽어 낸 차입이 없다")
    blocking = [w for w in plan.warnings if "--force" in w]
    if blocking and not force:
        raise ApprovalError(f"추출 {extraction_id}번: {blocking[0]}")

    reit_current = {d.id: d for d in load_debt_view(session, [extraction.reit_id]).current.get(extraction.reit_id, [])}
    replace = replace or {}
    for index in replace:
        if not 0 <= index < len(plan.tranches):
            raise ApprovalError(f"덩어리 번호 {index}가 없다(0~{len(plan.tranches) - 1})")
    for debt_ids in replace.values():
        for debt_id in debt_ids:
            if debt_id not in reit_current:
                raise ApprovalError(f"차입 {debt_id}번은 이 리츠의 남아 있는 차입이 아니다")

    # 함께 거절하는 앞선 공시가 제안했던 대체도 이어받는다(뒤 공시가 차환 대상 문장을 줄였어도 앞 공시가 가리킨 차입은 여전히 갚은 것이다)
    inherited: dict[int, dict[int, str]] = {}
    if auto:
        for other in plan.earlier_pending:
            for other_tp in build_plan(session, other.id, today=today).tranches:
                slot = next((tp.index for tp in plan.tranches if (tp.instrument, tp.tranche.get("maturity_date")) == (other_tp.instrument, other_tp.tranche.get("maturity_date"))), None)
                if slot is None:
                    continue
                for debt in other_tp.same:
                    inherited.setdefault(slot, {})[debt.id] = f"앞선 공시 {other.id}번 기준: 같은 차입의 정정이나 재공시"
                for debt, why in other_tp.strong:
                    inherited.setdefault(slot, {}).setdefault(debt.id, f"앞선 공시 {other.id}번 기준: {why}")

    created: list[Debt] = []
    superseded: list[tuple[int, int, str]] = []  # (대체된 차입, 새 차입, 이유)
    for tp in plan.tranches:
        new = debt_from_tranche(extraction, plan.disclosure, tp.index, tp.tranche)
        session.add(new)
        session.flush()
        created.append(new)
        targets: dict[int, str] = {}
        if auto:
            for debt in tp.same:
                targets[debt.id] = "같은 차입의 정정이나 재공시"
            for debt, why in tp.strong:
                targets.setdefault(debt.id, why)
            for debt_id, why in inherited.get(tp.index, {}).items():
                targets.setdefault(debt_id, why)
        for debt_id in replace.get(tp.index, []):
            targets[debt_id] = "직접 지정"
        for debt_id, why in targets.items():
            old = session.get(Debt, debt_id)
            if old.superseded_by_id is None:  # 이미 다른 새 차입이 대체한 것은 처음 대체한 쪽을 유지한다
                old.superseded_by_id = new.id
                superseded.append((debt_id, new.id, why))

    now = datetime.now(timezone.utc)
    extraction.status, extraction.reviewed_at, extraction.review_note = "approved", now, note
    rejected = []
    for other in plan.earlier_pending:
        other.status, other.reviewed_at = "rejected", now
        other.review_note = f"추출 {extraction.id}번(공시 {plan.disclosure.rcept_no})이 같은 차입을 다시 공시해 대체"
        rejected.append(other.id)
    session.flush()
    return {"created": [d.id for d in created], "superseded": superseded, "rejected": rejected}


def reject(session: Session, extraction_id: int, *, note: str | None = None) -> None:
    extraction = session.get(DebtExtraction, extraction_id)
    if extraction is None:
        raise ApprovalError(f"추출 {extraction_id}번이 없다")
    if extraction.status not in ("pending", "failed"):
        raise ApprovalError(f"추출 {extraction_id}번은 {extraction.status} 상태라 거절할 수 없다(승인했다면 revert로 먼저 되돌려 달라)")
    extraction.status, extraction.reviewed_at, extraction.review_note = "rejected", datetime.now(timezone.utc), note
    session.flush()


def revert(session: Session, extraction_id: int) -> int:
    """승인을 되돌린다: 이 추출이 만든 debt 행을 지우고(그 행이 대체했던 차입은 다시 남아 있는 것이 된다) 확인 대기로 돌린다. 지운 행 수를 돌려준다."""
    extraction = session.get(DebtExtraction, extraction_id)
    if extraction is None:
        raise ApprovalError(f"추출 {extraction_id}번이 없다")
    if extraction.status != "approved":
        raise ApprovalError(f"추출 {extraction_id}번은 승인 상태가 아니다({extraction.status})")
    rows = session.scalars(select(Debt).where(Debt.extraction_id == extraction.id)).all()
    ids = [d.id for d in rows]
    if ids:  # 이 행들이 대체했던 차입을 먼저 되살린다(외래 키가 SET NULL이지만 명시해 두는 편이 읽기 쉽다)
        for old in session.scalars(select(Debt).where(Debt.superseded_by_id.in_(ids))):
            old.superseded_by_id = None
        session.flush()
    for row in rows:
        session.delete(row)
    extraction.status, extraction.reviewed_at, extraction.review_note = "pending", None, None
    session.flush()
    return len(rows)


def supersede(session: Session, old_id: int, new_id: int) -> tuple[Debt, Debt]:
    """코드가 못 찾은 대체 관계를 직접 잇는다(예: 잠정 공시의 2,400억 사채가 나중에 1,200억 두 회차로 나뉘어 확정된 경우).
    old는 지금 남아 있는 차입이어야 하고, 같은 리츠의 남아 있는 다른 차입 new가 대체한 것으로 표시한다."""
    old, new = session.get(Debt, old_id), session.get(Debt, new_id)
    if old is None or new is None:
        raise ApprovalError(f"차입 {old_id if old is None else new_id}번이 없다")
    if old.id == new.id or old.reit_id != new.reit_id:
        raise ApprovalError("같은 리츠의 서로 다른 차입이어야 한다")
    if old.superseded_by_id is not None:
        raise ApprovalError(f"차입 {old_id}번은 이미 차입 {old.superseded_by_id}번에 대체됐다(되살리려면 unsupersede)")
    if new.superseded_by_id is not None:
        raise ApprovalError(f"차입 {new_id}번은 이미 다른 차입에 대체돼 남아 있지 않다")
    # 갚은 표시(repaid_on)는 app.debt_corrections가 공시로 확인해 적는다. 갚은 차입은 대체할 수도, 대신할 수도 없다
    if old.repaid_on is not None:
        raise ApprovalError(f"차입 {old_id}번은 이미 {old.repaid_on}에 갚았다고 적혀 있다")
    if new.repaid_on is not None:
        raise ApprovalError(f"차입 {new_id}번은 이미 {new.repaid_on}에 갚아 남아 있지 않다")
    old.superseded_by_id = new.id
    session.flush()
    return old, new


def unsupersede(session: Session, old_id: int) -> Debt:
    old = session.get(Debt, old_id)
    if old is None:
        raise ApprovalError(f"차입 {old_id}번이 없다")
    if old.superseded_by_id is None:
        raise ApprovalError(f"차입 {old_id}번은 대체된 적이 없다")
    old.superseded_by_id = None
    session.flush()
    return old


# --- 화면 ---------------------------------------------------------------------


def _eok(value: float | None) -> str:
    return "금액 ?" if not value else f"{value / 1e8:,.0f}억"


def fmt_debt(debt: Debt) -> str:
    return f"차입 {debt.id}번 {label(debt)} {_eok(won_of(debt))} 만기 {debt.maturity_date or '?'}"


def describe_plan(plan: Plan) -> list[str]:
    extraction = plan.extraction
    lines = [f"[{extraction.id}] {plan.reit} {plan.disclosure.filed_at} {plan.disclosure.report_name} ({extraction.status})"]
    for w in plan.warnings:
        lines.append(f"    ! {w}")
    for tp in plan.tranches:
        t = tp.tranche
        if t["rate_type"] == "fixed":
            rate = f"고정 {t['fixed_rate_pct']}%"
        elif t["rate_type"] == "floating":
            rate = f"변동 {t['benchmark']}+{t['spread_pct']}%p"
        else:
            rate = t["rate_type"]
        lines.append(f"  덩어리 {tp.index}: {t['label']} | {_eok(t.get('amount_krw'))} | {rate} | 만기 {t.get('maturity_date') or '?'} | {', '.join(t.get('lenders') or []) or '기관 ?'}")
        if t.get("replaces"):
            lines.append(f"      차환 대상 문장: {t['replaces'][:120]}")
        for debt in tp.same:
            lines.append(f"      → 같은 차입의 정정으로 보고 대체: {fmt_debt(debt)}")
        for debt, why in tp.strong:
            lines.append(f"      → 대체(자동): {fmt_debt(debt)} — {why}")
        for debt, why in tp.weak[:MAX_SHOWN_CANDIDATES]:
            lines.append(f"      ? 후보: {fmt_debt(debt)} — {why} (적용하려면 --replace {tp.index}:{debt.id})")
        if len(tp.weak) > MAX_SHOWN_CANDIDATES:
            lines.append(f"      ? 금액만 같은 후보가 {len(tp.weak) - MAX_SHOWN_CANDIDATES}건 더 있다")
        for w in tp.warnings:
            lines.append(f"      ! {w}")
    if plan.earlier_pending:
        lines.append(f"    · 승인하면 같은 차입을 먼저 공시한 대기 {', '.join(str(o.id) for o in plan.earlier_pending)}번은 함께 거절된다")
    if plan.later_pending:
        lines.append(f"    · 같은 차입을 다시 공시한 대기 {', '.join(str(o.id) for o in plan.later_pending)}번이 더 늦다. 그쪽을 승인하는 편이 낫다")
    if plan.earlier_other:
        ids = [str(o.id) for o in plan.earlier_other]
        more = f" 외 {len(ids) - 5}건" if len(ids) > 5 else ""
        lines.append(f"    · 같은 리츠에 먼저 접수된 다른 대기 {', '.join(ids[-5:])}번{more}을 먼저 처리해야 대체 관계가 맞는다")
    return lines


def pending_ids(session: Session, names: Sequence[str] | None = None) -> list[int]:
    query = (
        select(DebtExtraction, Disclosure, Reit.name)
        .join(Disclosure, Disclosure.id == DebtExtraction.disclosure_id)
        .join(Reit, Reit.id == DebtExtraction.reit_id)
        .where(DebtExtraction.status == "pending")
    )
    if names:
        query = query.where(Reit.name.in_(names))
    rows = session.execute(query).all()
    return [row[0].id for row in sorted(rows, key=lambda r: (r[2], r[1].filed_at or date.min, r[1].rcept_no))]


def parse_replace(items: Sequence[str] | None) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for item in items or []:
        try:
            index, ids = item.split(":")
            out.setdefault(int(index), []).extend(int(x) for x in ids.split(",") if x)
        except ValueError as exc:
            raise ApprovalError(f"--replace는 덩어리번호:차입번호,차입번호 형식이다(받은 값: {item})") from exc
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="확인 대기 중인 차입 추출을 보고 승인하거나 거절한다")
    sub = parser.add_subparsers(dest="command", required=True)

    show = sub.add_parser("list", help="확인 대기 목록과 코드가 제안하는 대체 관계")
    show.add_argument("--reit", nargs="*", help="이 리츠만(이름)")
    show.add_argument("--today", type=date.fromisoformat, default=date.today())

    ok = sub.add_parser("approve", help="승인해 debt에 덧붙인다")
    ok.add_argument("ids", nargs="+", type=int)
    ok.add_argument("--replace", action="append", metavar="덩어리:차입,차입", help="이 덩어리가 대체하는 차입을 직접 정한다(추출 하나일 때만)")
    ok.add_argument("--no-auto", action="store_true", help="코드가 제안한 대체를 적용하지 않는다")
    ok.add_argument("--force", action="store_true", help="원문 대조 오류나 기준일 이전 접수 경고가 있어도 승인한다")
    ok.add_argument("--note")
    ok.add_argument("--dry-run", action="store_true", help="적용했다고 치고 결과만 보여 주고 되돌린다")
    ok.add_argument("--today", type=date.fromisoformat, default=date.today())

    no = sub.add_parser("reject", help="거절한다")
    no.add_argument("ids", nargs="+", type=int)
    no.add_argument("--note", required=True)

    back = sub.add_parser("revert", help="승인을 되돌린다")
    back.add_argument("ids", nargs="+", type=int)

    link = sub.add_parser("supersede", help="코드가 못 찾은 대체 관계를 직접 잇는다: 차입 OLD를 차입 NEW가 대체했다")
    link.add_argument("old", type=int)
    link.add_argument("new", type=int)

    unlink = sub.add_parser("unsupersede", help="대체 표시를 지워 차입을 되살린다")
    unlink.add_argument("old", type=int)

    args = parser.parse_args(argv)
    engine = make_engine()
    with Session(engine) as session:
        try:
            if args.command == "list":
                ids = pending_ids(session, args.reit)
                print(f"확인 대기 {len(ids)}건")
                for extraction_id in ids:
                    print("\n".join(describe_plan(build_plan(session, extraction_id, today=args.today))))
                return 0
            if args.command == "approve":
                replace = parse_replace(args.replace)
                if replace and len(args.ids) != 1:
                    raise ApprovalError("--replace는 추출 하나를 승인할 때만 쓴다")
                ordered = sorted(
                    args.ids,
                    key=lambda i: _order((session.get(DebtExtraction, i), session.get(Disclosure, session.get(DebtExtraction, i).disclosure_id))),
                )
                for extraction_id in ordered:
                    result = approve(session, extraction_id, replace=replace, auto=not args.no_auto, force=args.force, note=args.note, today=args.today)
                    print(f"추출 {extraction_id}번 승인: 새 차입 {result['created']}, 대체 {[(old, why) for old, _, why in result['superseded']]}, 함께 거절 {result['rejected']}")
                    if args.dry_run:
                        continue
                    session.commit()
                if args.dry_run:
                    session.rollback()
                    print("(--dry-run: 저장하지 않았다)")
                return 0
            if args.command == "reject":
                for extraction_id in args.ids:
                    reject(session, extraction_id, note=args.note)
                session.commit()
                print(f"거절 {len(args.ids)}건")
                return 0
            if args.command == "revert":
                for extraction_id in args.ids:
                    print(f"추출 {extraction_id}번: debt 행 {revert(session, extraction_id)}개를 지우고 확인 대기로 되돌렸다")
                session.commit()
                return 0
            if args.command == "supersede":
                old, new = supersede(session, args.old, args.new)
                session.commit()
                print(f"{fmt_debt(old)} → {fmt_debt(new)}가 대체")
                return 0
            if args.command == "unsupersede":
                old = unsupersede(session, args.old)
                session.commit()
                print(f"{fmt_debt(old)} 되살렸다")
                return 0
        except ApprovalError as exc:
            session.rollback()
            print(f"멈춤: {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

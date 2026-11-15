"""Postgres에 쌓인 점과 연결에 차입(debt 표)을 붙여 Neo4j에 옮길 Node, Edge 목록을 만든다.

차입을 점에 붙이는 규칙:
- 상장 리츠 점: 그 리츠의 현재 차입 가운데 비연결 look-through가 아닌 것(리츠 자신이 갚을 차입).
- 그 밖의 점: debt_match(debt.matched_assets에 적힌 이름)와 겹치는 비연결 look-through 차입. 펀드나 해외 법인의 차입이 공시에서 이렇게 나온다.
  한 차입이 두 점에 걸리면 어느 쪽에도 붙이지 않고 알린다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Mapping, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.current_debts import load_debt_view
from app.models import Debt, OwnershipEdge, OwnershipEntity
from app.ownership.graph import Edge, Node, assert_acyclic, longest_path, MAX_DEPTH
from app.refi_inputs import HORIZON_DAYS, is_lookthrough


@dataclass
class Built:
    nodes: list[Node]
    edges: list[Edge]
    unmapped: list[str] = field(default_factory=list)  # 구조를 적은 리츠에서 어느 점에도 붙지 못한 look-through 차입의 설명
    without_structure: int = 0  # 구조를 적지 않은 리츠의 look-through 차입 수(붙일 점이 없어 그래프에 나오지 않는다)


def lookthrough_claims(entities: Sequence[OwnershipEntity], lookthrough: Mapping[int, Sequence[Debt]]) -> dict[int, list[int]]:
    """look-through 차입(debt.id)이 붙고 싶어 하는 점(entity.id)들. 점의 debt_match가 차입의 matched_assets와 겹치면 붙고 싶어 한다."""
    claims: dict[int, list[int]] = {}
    for entity in entities:
        if entity.reit_id is None and entity.debt_match and entity.debt_reit_id is not None:
            wanted = set(entity.debt_match)
            for debt in lookthrough.get(entity.debt_reit_id, []):
                if wanted & set(debt.matched_assets or []):
                    claims.setdefault(debt.id, []).append(entity.id)
    return claims


def _won(debt: Debt) -> int | None:
    return None if debt.amount_million_krw is None else int(debt.amount_million_krw * 1_000_000)


def _summary(debts: list[Debt], today: date) -> tuple[int | None, int | None]:
    """(차입 합계, 그중 1년 안에 만기가 오는 합계). 금액을 아는 차입이 없으면 (None, None)."""
    horizon = today + timedelta(days=HORIZON_DAYS)
    amounts = [(d, _won(d)) for d in debts]
    amounts = [(d, a) for d, a in amounts if a is not None]
    if not amounts:
        return None, None
    total = sum(a for _, a in amounts)
    due = sum(a for d, a in amounts if d.maturity_date is not None and today <= d.maturity_date <= horizon)
    return total, due


def build_graph(session: Session, *, today: date | None = None) -> Built:
    today = today or date.today()
    entities = session.scalars(select(OwnershipEntity).order_by(OwnershipEntity.id)).all()
    by_id = {e.id: e for e in entities}
    view = load_debt_view(session)

    # look-through 차입이 어느 점에 붙는지
    lookthrough = {r: [d for d in rows if is_lookthrough(d)] for r, rows in view.current.items()}
    claims = lookthrough_claims(entities, lookthrough)  # debt.id -> 붙고 싶어 하는 점 id들

    structured = {e.debt_reit_id for e in entities if e.debt_reit_id is not None}
    unmapped = []
    without_structure = 0
    for reit_id, rows in lookthrough.items():
        if reit_id not in structured:
            without_structure += len(rows)
            continue
        for debt in rows:
            owners = claims.get(debt.id, [])
            if len(owners) != 1:
                reason = "붙을 점이 없다" if not owners else "점 둘 이상에 걸린다"
                unmapped.append(f"리츠 {reit_id} 차입 {debt.id} {debt.matched_assets}: {reason}")

    nodes = []
    for entity in entities:
        if entity.reit_id is not None:
            debts = [d for d in view.current.get(entity.reit_id, []) if not is_lookthrough(d)]
        else:
            debts = [d for rows in lookthrough.values() for d in rows if claims.get(d.id) == [entity.id]]
        total, due = _summary(debts, today)
        nodes.append(
            Node(
                key=entity.key,
                name=entity.name,
                kind=entity.kind,
                label=entity.label,
                reit_id=entity.reit_id,
                total_assets_krw=entity.total_assets_krw,
                liabilities_krw=entity.liabilities_krw,
                financials_as_of=entity.financials_as_of.isoformat() if entity.financials_as_of else None,
                borrowings_krw=total,
                borrowings_due_1y_krw=due,
                rcept_no=entity.rcept_no,
                note=entity.note,
            )
        )

    rows = session.scalars(select(OwnershipEdge).order_by(OwnershipEdge.id)).all()
    edges = [
        Edge(
            owner=by_id[r.owner_id].key,
            owned=by_id[r.owned_id].key,
            share=float(r.share),
            basis=r.basis,
            as_of=r.as_of.isoformat() if r.as_of else None,
            origin=r.origin,
            rcept_no=r.rcept_no,
            evidence=r.evidence,
            note=r.note,
        )
        for r in rows
    ]
    assert_acyclic(edges)
    depth = longest_path(edges)
    if depth > MAX_DEPTH:
        raise ValueError(f"소유 사슬이 {depth}단계로, 질의가 따라가는 상한 {MAX_DEPTH}단계를 넘는다")
    return Built(nodes=nodes, edges=edges, unmapped=unmapped, without_structure=without_structure)

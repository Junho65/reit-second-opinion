"""지금 남아 있다고 보는 차입 목록. 차환 후 배당 계산(refi_batch)과 공시 승인(extraction.review)이 같은 기준을 쓰도록 한곳에 둔다.

차입 목록은 두 층이다.
1. 일괄 적재한 공시 기준일 목록(extraction_id가 비어 있는 행). 리츠마다 가장 최근 기준일의 행이 바탕이다.
2. 그 기준일 뒤에 나온 자금차입 공시를 사람이 승인해 덧붙인 행(extraction_id가 있는 행).
어느 층이든 다른 차입에게 대체된(갚았거나 정정으로 바뀐) 행(superseded_by_id가 있는 행)과, 대신한 차입 없이 갚은 행(repaid_on이 있는 행,
app.debt_corrections가 공시로 확인해 적는다)은 남아 있지 않다고 본다.
새로 일괄 적재한 기준일이 승인된 공시의 접수일보다 늦으면 그 공시는 이미 목록에 들어 있다고 보고 덧붙인 행을 쓰지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Sequence

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from app.models import Debt


@dataclass
class DebtView:
    snapshot: dict[int, date] = field(default_factory=dict)  # 리츠 -> 일괄 적재 목록의 가장 최근 기준일(목록이 없으면 키가 없다)
    base: list[Debt] = field(default_factory=list)  # 그 기준일의 일괄 적재 행 전부(대체되거나 갚은 것 포함). 가산금리 표본은 이것으로 만든다
    current: dict[int, list[Debt]] = field(default_factory=dict)  # 리츠 -> 지금 남아 있다고 보는 차입


def load_debt_view(session: Session, reit_ids: Sequence[int] | None = None) -> DebtView:
    view = DebtView()
    base_snapshot = (
        select(Debt.reit_id, func.max(Debt.snapshot_as_of).label("snapshot"))
        .where(Debt.extraction_id.is_(None))
        .group_by(Debt.reit_id)
        .subquery()
    )
    view.snapshot = {reit_id: snapshot for reit_id, snapshot in session.execute(select(base_snapshot.c.reit_id, base_snapshot.c.snapshot))}

    query = (
        select(Debt)
        .outerjoin(base_snapshot, Debt.reit_id == base_snapshot.c.reit_id)
        .where(
            or_(
                and_(Debt.extraction_id.is_(None), Debt.snapshot_as_of == base_snapshot.c.snapshot),
                and_(Debt.extraction_id.is_not(None), or_(base_snapshot.c.snapshot.is_(None), Debt.snapshot_as_of > base_snapshot.c.snapshot)),
            )
        )
        .order_by(Debt.id)
    )
    if reit_ids is not None:
        query = query.where(Debt.reit_id.in_(list(reit_ids)))
    for debt in session.scalars(query):
        if debt.extraction_id is None:
            view.base.append(debt)
        if debt.superseded_by_id is None and debt.repaid_on is None:
            view.current.setdefault(debt.reit_id, []).append(debt)
    return view

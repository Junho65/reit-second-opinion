"""ownership_entity, ownership_edge 쓰기. OpenDART 수집(dart.py)과 사람이 적은 구조(curated.py)가 같은 규칙으로 합쳐지게 한곳에 둔다.

규칙: 사람이 확인해 적은 것(origin='curated')은 OpenDART 수집이 덮어쓰지 않는다. 수집은 리츠마다 최신 표로 자기 origin의 연결을 통째로 바꾼다.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.models import OwnershipEdge, OwnershipEntity, Reit
from app.ownership.names import reit_key


def reit_entity(session: Session, reit: Reit) -> OwnershipEntity:
    """상장 리츠 자신의 점. 고유번호가 없는 리츠는 그래프에 넣지 못한다."""
    if not reit.corp_code:
        raise ValueError(f"{reit.name}의 고유번호(corp_code)가 없다")
    entity = session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == reit_key(reit.corp_code)))
    if entity is None:
        entity = OwnershipEntity(key=reit_key(reit.corp_code), name=reit.name, label=reit.name, kind="reit", reit_id=reit.id, origin="dart")
        session.add(entity)
        session.flush()
    return entity


def upsert_entity(session: Session, *, key: str, name: str, kind: str, origin: str, **fields: Any) -> OwnershipEntity:
    """같은 key의 점을 만들거나 고친다. 사람이 적은 점은 수집(origin='dart')이 건드리지 않는다."""
    entity = session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == key))
    if entity is None:
        entity = OwnershipEntity(key=key, name=name, kind=kind, origin=origin, **fields)
        session.add(entity)
        session.flush()
        return entity
    if entity.origin == "curated" and origin != "curated":
        return entity
    entity.name, entity.kind, entity.origin = name, kind, origin
    for field, value in fields.items():
        setattr(entity, field, value)
    return entity


def upsert_edge(
    session: Session,
    owner: OwnershipEntity,
    owned: OwnershipEntity,
    *,
    share: Decimal,
    basis: str,
    origin: str,
    as_of: date | None = None,
    rcept_no: str | None = None,
    evidence: str | None = None,
    note: str | None = None,
) -> OwnershipEdge | None:
    """연결을 만들거나 고친다. 이미 사람이 적은 연결이 있으면 수집은 건너뛴다(None)."""
    edge = session.scalar(select(OwnershipEdge).where(OwnershipEdge.owner_id == owner.id, OwnershipEdge.owned_id == owned.id))
    if edge is None:
        edge = OwnershipEdge(owner_id=owner.id, owned_id=owned.id, share=share, basis=basis, origin=origin)
        session.add(edge)
    elif edge.origin == "curated" and origin != "curated":
        return None
    edge.share, edge.basis, edge.origin = share, basis, origin
    edge.as_of, edge.rcept_no, edge.evidence, edge.note = as_of, rcept_no, evidence, note
    session.flush()
    return edge


def delete_edges_around(session: Session, entity_ids: list[int], *, origin: str, keep: set[tuple[int, int]]) -> int:
    """entity_ids 중 하나가 한쪽 끝인 origin의 연결 가운데 keep에 없는 것을 지운다(이번 표에 더는 나오지 않는 연결)."""
    if not entity_ids:
        return 0
    rows = session.scalars(
        select(OwnershipEdge).where(
            OwnershipEdge.origin == origin,
            or_(OwnershipEdge.owner_id.in_(entity_ids), OwnershipEdge.owned_id.in_(entity_ids)),
        )
    ).all()
    stale = [r.id for r in rows if (r.owner_id, r.owned_id) not in keep]
    if stale:
        session.execute(delete(OwnershipEdge).where(OwnershipEdge.id.in_(stale)))
    return len(stale)

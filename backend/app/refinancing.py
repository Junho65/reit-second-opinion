"""refi_cache에서 리츠별 차환 후 배당 범위를 읽는다(API가 쓴다). SQLAlchemy만 쓰며 계산은 하지 않는다."""
from __future__ import annotations

from typing import Any

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from app.models import RefiCache, Reit
from app.valuation import to_float


def latest_refinancing(session: Session, *, reit_name: str | None = None, reit_id: int | None = None) -> list[dict[str, Any]]:
    """리츠마다 가장 최근 기준일의 시나리오(금리 충격별 한 줄)를 모아 돌려준다."""
    latest = select(RefiCache.reit_id, func.max(RefiCache.as_of).label("as_of")).group_by(RefiCache.reit_id).subquery()
    query = (
        select(RefiCache, Reit)
        .join(Reit, RefiCache.reit_id == Reit.id)
        .join(latest, and_(RefiCache.reit_id == latest.c.reit_id, RefiCache.as_of == latest.c.as_of))
        .order_by(Reit.name, RefiCache.shift_pct)
    )
    if reit_name is not None:
        query = query.where(Reit.name == reit_name)
    if reit_id is not None:
        query = query.where(Reit.id == reit_id)

    grouped: dict[int, dict[str, Any]] = {}
    for cache, reit in session.execute(query):
        item = grouped.get(reit.id)
        if item is None:
            assumptions = cache.assumptions or {}
            market = assumptions.get("market", {})
            item = grouped[reit.id] = {
                "reit_id": reit.id,
                "reit": reit.name,
                "as_of": cache.as_of,
                "computed_at": cache.computed_at,
                "snapshot_as_of": assumptions.get("snapshot_as_of"),
                "horizon_from": assumptions.get("horizon", {}).get("from"),
                "horizon_to": assumptions.get("horizon", {}).get("to"),
                "benchmarks": assumptions.get("benchmarks", {}),
                "fx": assumptions.get("fx", {}),
                "newer_borrowings": assumptions.get("newer_borrowings", []),
                "applied": assumptions.get("applied", {"added": [], "replaced": []}),
                "corrected": assumptions.get("corrected", []),
                "loans": assumptions.get("loans", []),
                "excluded": assumptions.get("excluded", []),
                "not_due": assumptions.get("not_due", 0),
                "already_matured": assumptions.get("already_matured", 0),
                "notes": assumptions.get("notes", []),
                "current_dps": market.get("dps"),
                "dps_period_end": market.get("dps_period_end"),
                "periods_per_year": market.get("periods_per_year"),
                "price": market.get("price"),
                "shares": market.get("shares"),
                "price_as_of": market.get("price_as_of"),
                "scenarios": [],
            }
        item["scenarios"].append(
            {
                "shift_pct": float(cache.shift_pct),
                "extra_interest_low": float(cache.extra_interest_low),
                "extra_interest_high": float(cache.extra_interest_high),
                "dps_low": to_float(cache.dps_low),
                "dps_high": to_float(cache.dps_high),
                "price_low": to_float(cache.price_low),
                "price_high": to_float(cache.price_high),
            }
        )
    return list(grouped.values())

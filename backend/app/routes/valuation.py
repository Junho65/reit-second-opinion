"""GET /valuation: 편입가 검증. valuation_cache에 미리 계산해 둔 값만 읽는다(모델은 돌리지 않는다)."""
from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_session
from app.valuation import latest_valuations

router = APIRouter(prefix="/valuation", tags=["valuation"])

NEEDS_REVIEW_NOTE = "추가 확인 필요: 편입가가 추정 범위보다 {direction}"  # 높다 | 낮다. 비싸게 샀다는 판정이 아니라 비교 결과다


class Valuation(BaseModel):
    asset_id: int
    asset_name: str
    reit: str
    address: str | None
    property_type: str | None
    acquired_at: date | None
    currency: str | None
    acquisition_price: float | None  # 편입가
    appraisal_value: float | None
    estimated_value: float
    land_value: float | None
    building_value: float | None
    range_low: float  # 추정 x exp(-FSD)
    range_high: float  # 추정 x exp(+FSD)
    fsd: float
    purchase_percentile: float | None  # 편입가가 이 추정에서 상위 몇 %에 해당하는지
    within_range: bool | None  # 편입가가 추정 범위 안인지(편입가가 없으면 null)
    needs_review: bool
    note: str | None
    model_version: str
    computed_at: datetime


def _present(row: dict) -> Valuation:
    outside = row["within_range"] is False
    note = None
    if outside:
        note = NEEDS_REVIEW_NOTE.format(direction="높다" if row["acquisition_price"] > row["range_high"] else "낮다")
    return Valuation(**row, needs_review=outside, note=note)


@router.get("", response_model=list[Valuation])
def list_valuations(reit: str | None = None, session: Session = Depends(get_session)) -> list[Valuation]:
    return [_present(row) for row in latest_valuations(session, reit_name=reit)]


@router.get("/{asset_id}", response_model=Valuation)
def get_valuation(asset_id: int, session: Session = Depends(get_session)) -> Valuation:
    rows = latest_valuations(session, asset_id=asset_id)
    if not rows:
        raise HTTPException(status_code=404, detail="이 자산의 추정 가치가 아직 계산되지 않았다")
    return _present(rows[0])

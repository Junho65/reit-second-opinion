"""GET /valuation: 편입가 검증. valuation_cache에 미리 계산해 둔 값만 읽는다(모델은 돌리지 않는다).

이 서비스가 계산한 값은 화면이 보여 주는 자릿수로만 내보낸다(app.precision). 판정은 줄이기 전의 값으로 한다.
"""
from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_session
from app.precision import public_valuation
from app.valuation import latest_valuations

router = APIRouter(prefix="/valuation", tags=["valuation"])

NEEDS_REVIEW_NOTE = "추가 확인 필요: 편입가가 추정 범위보다 {direction}"  # 높다 | 낮다. 비싸게 샀다는 판정이 아니라 비교 결과다


class AppraisalOpinion(BaseModel):
    firm: str  # 감정평가법인
    value: float  # 원
    as_of: date  # 가격 기준일
    side: str | None  # 매수자 측 | 매도자 측


class AppraisalSource(BaseModel):
    title: str
    rcept_no: str
    filed_at: date
    url: str  # DART 원문
    asset_name: str | None = None  # 원문에 적힌 자산 이름
    evidence: list[str] = []  # 원문에서 그대로 가져온 근거 줄(표의 칸은 '|')


class AcquisitionSource(BaseModel):
    title: str  # 공시 제목(부동산 취득 결정 등)
    rcept_no: str
    filed_at: date | None
    url: str  # DART 원문


class AppraisalDetail(BaseModel):
    method: str  # mean(평가가 여럿이라 평균) | single
    opinions: list[AppraisalOpinion]
    source: AppraisalSource
    note: str | None


class Valuation(BaseModel):
    asset_id: int
    asset_name: str
    reit: str
    address: str | None
    property_type: str | None
    acquired_at: date | None
    currency: str | None
    acquisition_price: float | None  # 편입가
    acquisition_source: AcquisitionSource | None = None  # 편입가의 근거 공시(부동산 취득). 공시와 연결되지 않은 자산은 null
    appraisal_value: float | None  # 감정가. 평가가 여럿이면 평균
    appraisal_detail: AppraisalDetail | None  # 기관별 값과 출처
    # 추정과 범위는 원화 1억 원(외화는 백만) 단위, FSD는 소수 둘째 자리, 분위는 정수로 반올림해 내보낸다
    estimated_value: float
    land_value: float | None
    building_value: float | None
    range_low: float  # 추정 x exp(-FSD)
    range_high: float  # 추정 x exp(+FSD)
    fsd: float
    purchase_percentile: int | None  # 편입가가 이 추정에서 상위 몇 %에 해당하는지
    within_range: bool | None  # 편입가가 추정 범위 안인지(편입가가 없으면 null). 반올림 전의 범위로 정한다
    price_side: str | None  # 편입가가 범위 위(above)인지 아래(below)인지. 범위 안이거나 편입가가 없으면 null
    appraisal_percentile: int | None  # 감정가가 이 추정에서 상위 몇 %에 해당하는지
    appraisal_within_range: bool | None  # 감정가가 추정 범위 안인지(감정가가 없으면 null)
    appraisal_side: str | None  # 감정가가 범위 위(above)인지 아래(below)인지
    needs_review: bool
    note: str | None
    model_version: str
    computed_at: datetime


def _present(row: dict) -> Valuation:
    """검토 표시와 방향은 정밀한 값으로 정하고, 그다음에 자릿수를 줄인다."""
    outside = row["within_range"] is False
    note = None
    if outside:
        note = NEEDS_REVIEW_NOTE.format(direction="높다" if row["acquisition_price"] > row["range_high"] else "낮다")
    return Valuation(**public_valuation(row), needs_review=outside, note=note)


@router.get("", response_model=list[Valuation])
def list_valuations(reit: str | None = None, session: Session = Depends(get_session)) -> list[Valuation]:
    return [_present(row) for row in latest_valuations(session, reit_name=reit)]


@router.get("/{asset_id}", response_model=Valuation)
def get_valuation(asset_id: int, session: Session = Depends(get_session)) -> Valuation:
    rows = latest_valuations(session, asset_id=asset_id)
    if not rows:
        raise HTTPException(status_code=404, detail="이 자산의 추정 가치가 아직 계산되지 않았다")
    return _present(rows[0])

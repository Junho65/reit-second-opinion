"""GET /refinancing: 차환 후 배당 전망. refi_cache에 미리 계산해 둔 값만 읽는다(계산과 외부 호출은 하지 않는다).

이 서비스가 계산한 값은 화면이 보여 주는 자릿수로만 내보낸다(app.precision). 공시 값과 근거는 그대로 둔다.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_session
from app.precision import public_refinancing
from app.refinancing import latest_refinancing

router = APIRouter(prefix="/refinancing", tags=["refinancing"])


class Scenario(BaseModel):
    shift_pct: float  # 기준금리가 더 움직이는 폭(%p). 0이 현재 금리 기준
    extra_interest_low: float  # 연간 이자 증가(원). 음수면 이자 감소. 화면처럼 1억 원 단위
    extra_interest_high: float
    dps_low: float | None  # 차환 후 1회 주당 배당(원 단위). 배당 환산을 못 하면 null
    dps_high: float | None
    dps_change_low: float | None = None  # 현재 배당 대비 변화율(비율, 0.1%까지). 반올림 전의 배당으로 계산한다
    dps_change_high: float | None = None
    price_low: float | None  # 배당을 주가로 환산한 값(원 단위)
    price_high: float | None


class Refinancing(BaseModel):
    reit_id: int
    reit: str
    as_of: date  # 기준금리를 읽은 날
    computed_at: datetime
    snapshot_as_of: str | None  # 차입 목록의 공시 기준일
    horizon_from: str | None
    horizon_to: str | None
    benchmarks: dict[str, Any]  # 코드 -> {value_pct, as_of, monthly_average(월평균 값이면 true)}
    fx: dict[str, Any]  # 통화 -> {krw_per_unit, as_of}. 외화 차입 원금을 원화로 바꿀 때 쓴 환율
    newer_borrowings: list[dict[str, Any]]  # 차입 목록의 공시 기준일 이후 나왔고 아직 사람이 확인하지 않은 자금차입 공시(계산에는 반영하지 못함)
    applied: dict[str, list[dict[str, Any]]]  # 확인해 반영한 공시: added(덧붙인 차입), replaced(그 때문에 뺀 기존 차입)
    # 공시 원문을 다시 읽어 고친 차입(app.debt_corrections): name, principal_krw, maturity_date, state(current|replaced|repaid), corrections
    corrected: list[dict[str, Any]] = []
    # 계산에 넣은 차입과 근거(통화, 환율, 리츠 귀속 지분 포함). share는 정수 %(share_bound: below, above), attributed_krw는 리츠 귀속 원금(1억 원 단위),
    # 가정한 가산금리(spread_disclosed가 false)는 소수 둘째 자리까지
    loans: list[dict[str, Any]]
    excluded: list[dict[str, Any]]  # 뺀 차입과 이유
    not_due: int
    already_matured: int
    notes: list[str]
    current_dps: float | None
    dps_period_end: str | None
    periods_per_year: int | None
    price: float | None
    shares: int | None
    price_as_of: str | None
    scenarios: list[Scenario]


@router.get("", response_model=list[Refinancing])
def list_refinancing(reit: str | None = None, session: Session = Depends(get_session)) -> list[dict[str, Any]]:
    return [public_refinancing(item) for item in latest_refinancing(session, reit_name=reit)]


@router.get("/{reit_id}", response_model=Refinancing)
def get_refinancing(reit_id: int, session: Session = Depends(get_session)) -> dict[str, Any]:
    rows = latest_refinancing(session, reit_id=reit_id)
    if not rows:
        raise HTTPException(status_code=404, detail="이 리츠의 차환 후 배당이 아직 계산되지 않았다")
    return public_refinancing(rows[0])

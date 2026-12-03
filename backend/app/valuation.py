"""valuation_cache에서 편입 자산별 추정 가치를 읽는다(API가 쓴다).

이 모듈은 SQLAlchemy만 쓴다. 번들로 추정해 캐시를 채우는 쪽은 app.valuation_batch이고, 거기는 numpy, pandas, scipy가
필요해서 API 이미지에는 넣지 않는다(tests/test_api_dependencies.py가 지킨다).
"""
from __future__ import annotations

import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from app.models import Asset, Disclosure, Reit, ValuationCache

DART_VIEW = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo={}"


def acquisition_source(disclosure: Disclosure | None) -> dict[str, Any] | None:
    """편입가의 근거: 이 자산을 만든 부동산 취득 공시(app.filings.derive_assets가 asset.disclosure_id에 넣는다). 공시를 모르면 None."""
    if disclosure is None:
        return None
    return {
        "title": disclosure.report_name,
        "rcept_no": disclosure.rcept_no,
        "filed_at": disclosure.filed_at,
        "url": disclosure.url or DART_VIEW.format(disclosure.rcept_no),
    }


def to_float(value: Any) -> float | None:
    """None, NaN, 무한대는 None으로, 나머지는 float으로(Decimal 포함)."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def latest_valuations(session: Session, *, reit_name: str | None = None, asset_id: int | None = None) -> list[dict[str, Any]]:
    """자산별로 가장 최근에 계산한 추정을 편입가, 감정가와 함께 돌려준다."""
    query = (
        select(ValuationCache, Asset, Reit, Disclosure)
        .join(Asset, ValuationCache.asset_id == Asset.id)
        .join(Reit, Asset.reit_id == Reit.id)
        .outerjoin(Disclosure, Asset.disclosure_id == Disclosure.id)
        .ext(distinct_on(ValuationCache.asset_id))
        .order_by(ValuationCache.asset_id, ValuationCache.computed_at.desc(), ValuationCache.id.desc())
    )
    if reit_name is not None:
        query = query.where(Reit.name == reit_name)
    if asset_id is not None:
        query = query.where(Asset.id == asset_id)

    rows = []
    for cache, asset, reit, disclosure in session.execute(query):
        appraisal = to_float(asset.appraisal_value)
        appraisal_percentile = to_float(cache.appraisal_percentile)
        rows.append(
            {
                "asset_id": asset.id,
                "asset_name": asset.name,
                "reit": reit.name,
                "address": asset.address,
                "property_type": asset.property_type,
                "acquired_at": asset.acquired_at,
                "currency": asset.currency,
                "acquisition_price": to_float(asset.acquisition_price),
                "acquisition_source": acquisition_source(disclosure),
                "appraisal_value": appraisal,
                "appraisal_detail": asset.appraisal_detail,
                "estimated_value": float(cache.estimated_value),
                "land_value": to_float(cache.land_value),
                "building_value": to_float(cache.building_value),
                "range_low": float(cache.range_low),
                "range_high": float(cache.range_high),
                "fsd": float(cache.fsd),
                "purchase_percentile": to_float(cache.purchase_percentile),
                "within_range": cache.within_range,
                "appraisal_percentile": appraisal_percentile,
                # 감정가가 추정 범위 안인지. 배치가 감정가의 위치를 계산했을 때만(감정가가 있고 통화가 같을 때) 판단한다
                "appraisal_within_range": (
                    bool(float(cache.range_low) <= appraisal <= float(cache.range_high))
                    if appraisal is not None and appraisal_percentile is not None
                    else None
                ),
                "model_version": cache.model_version,
                "computed_at": cache.computed_at,
            }
        )
    return rows

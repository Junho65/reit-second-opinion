"""편입 자산의 추정 가치를 미리 계산해 valuation_cache에 넣고, API가 읽을 형태로 꺼낸다.

계산은 `python -m app.valuation --bundle <번들.json>`으로 한다(학습은 철도 데이터가 있는 PC에서 tools/train_bundle.py가
번들을 만든다). 대상은 학습 표본에도 있는 자산(asset.sample_id)이고, 번들이 그 행을 학습에서 뺀 경우에만 추정한다.
학습에 들어간 행을 추정하면 표본 안 값이라 검증이 되지 않는다.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import distinct_on, insert
from sqlalchemy.orm import Session

from app.model import bundle as model_bundle
from app.model.bundle import Bundle
from app.models import Asset, Reit, Sample, ValuationCache

# sample의 전용 열 이름 -> 모델이 읽는 원본 열 이름(app/ingest/samples.py의 반대 방향).
TYPED_TO_SOURCE = {
    "source_id": "id",
    "name": "name",
    "address": "address",
    "country": "country",
    "property_type": "type",
    "subtype": "subtype",
    "currency": "currency",
    "price": "price",
    "contract_date": "contract_date",
    "gross_floor_area": "gross_floor_area",
    "land_area": "land_area",
    "completion_year": "completion_year",
    "latitude": "latitude",
    "longitude": "longitude",
    "is_strata": "is_strata",
}
NUMERIC_TYPED = ("price", "gross_floor_area", "land_area", "completion_year", "latitude", "longitude", "is_strata")


def sample_frame(samples: Sequence[Sample]) -> pd.DataFrame:
    """sample 행 -> 모델 입력 표(적재 전 parquet 행과 같은 열 이름과 값)."""
    records = []
    for sample in samples:
        record: dict[str, Any] = {}
        for attr, column in TYPED_TO_SOURCE.items():
            value = getattr(sample, attr)
            if attr in NUMERIC_TYPED:
                value = math.nan if value is None else float(value)
            record[column] = value
        record.update(sample.features)
        records.append(record)
    frame = pd.DataFrame(records)
    # 한 행짜리 표에서 값이 전부 비면 object(None)가 된다. 원본 표에서는 결측이 NaN이었다.
    for column in frame.columns[frame.isna().all()]:
        frame[column] = np.nan
    return frame


@dataclass
class Run:
    stored: list[int] = field(default_factory=list)
    skipped: dict[int, str] = field(default_factory=dict)  # asset id -> 이유


def _decimal(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def compute_valuations(session: Session, bundle: Bundle, asset_ids: Sequence[int] | None = None) -> Run:
    """번들로 추정 가능한 자산의 추정 가치와 범위, 편입가의 위치를 valuation_cache에 넣는다(같은 번들 버전은 덮어쓴다)."""
    run = Run()
    query = select(Asset, Sample).join(Sample, Asset.sample_id == Sample.id).order_by(Asset.id)
    if asset_ids is not None:
        query = query.where(Asset.id.in_(asset_ids))
    pairs = session.execute(query).all()

    if asset_ids is not None:
        for missing in set(asset_ids) - {asset.id for asset, _ in pairs}:
            run.skipped[missing] = "학습 표본과 연결되지 않은 자산(특성 자료가 없다)"

    ready: list[tuple[Asset, Sample]] = []
    for asset, sample in pairs:
        if sample.country != bundle.country:
            run.skipped[asset.id] = f"번들은 {bundle.country} 모델이다"
        elif sample.source_id not in bundle.excluded_source_ids:
            run.skipped[asset.id] = "번들의 학습 표본에 들어 있어 표본 안 추정이 된다"
        else:
            ready.append((asset, sample))
    if not ready:
        return run

    estimates = model_bundle.estimate(bundle, sample_frame([sample for _, sample in ready]))
    for (asset, sample), (_, parts) in zip(ready, estimates.iterrows()):
        total = parts["total"]
        if not math.isfinite(total) or total <= 0:
            run.skipped[asset.id] = "추정할 수 없다(번들에 이 행의 철도 접근도가 없다)"
            continue
        low, high = model_bundle.value_range(total, bundle.fsd)
        price = float(asset.acquisition_price) if asset.acquisition_price is not None else None
        comparable = price is not None and price > 0 and (asset.currency or sample.currency) == sample.currency
        values = {
            "asset_id": asset.id,
            "model_version": bundle.version,
            "estimated_value": total,
            "land_value": _decimal(parts["land_value"]),
            "building_value": _decimal(parts["building_value"]),
            "fsd": bundle.fsd,
            "range_low": low,
            "range_high": high,
            "purchase_percentile": model_bundle.upper_share_pct(bundle, price, total) if comparable else None,
            "within_range": bool(low <= price <= high) if comparable else None,
        }
        statement = insert(ValuationCache).values(**values)
        update = {key: statement.excluded[key] for key in values if key not in ("asset_id", "model_version")}
        update["computed_at"] = func.now()
        session.execute(statement.on_conflict_do_update(index_elements=["asset_id", "model_version"], set_=update))
        run.stored.append(asset.id)
    return run


def latest_valuations(session: Session, *, reit_name: str | None = None, asset_id: int | None = None) -> list[dict[str, Any]]:
    """자산별로 가장 최근에 계산한 추정을 편입가와 함께 돌려준다."""
    query = (
        select(ValuationCache, Asset, Reit)
        .join(Asset, ValuationCache.asset_id == Asset.id)
        .join(Reit, Asset.reit_id == Reit.id)
        .ext(distinct_on(ValuationCache.asset_id))
        .order_by(ValuationCache.asset_id, ValuationCache.computed_at.desc(), ValuationCache.id.desc())
    )
    if reit_name is not None:
        query = query.where(Reit.name == reit_name)
    if asset_id is not None:
        query = query.where(Asset.id == asset_id)

    rows = []
    for cache, asset, reit in session.execute(query):
        rows.append(
            {
                "asset_id": asset.id,
                "asset_name": asset.name,
                "reit": reit.name,
                "address": asset.address,
                "property_type": asset.property_type,
                "acquired_at": asset.acquired_at,
                "currency": asset.currency,
                "acquisition_price": _decimal(None if asset.acquisition_price is None else float(asset.acquisition_price)),
                "appraisal_value": _decimal(None if asset.appraisal_value is None else float(asset.appraisal_value)),
                "estimated_value": float(cache.estimated_value),
                "land_value": _decimal(None if cache.land_value is None else float(cache.land_value)),
                "building_value": _decimal(None if cache.building_value is None else float(cache.building_value)),
                "range_low": float(cache.range_low),
                "range_high": float(cache.range_high),
                "fsd": float(cache.fsd),
                "purchase_percentile": None if cache.purchase_percentile is None else float(cache.purchase_percentile),
                "within_range": cache.within_range,
                "model_version": cache.model_version,
                "computed_at": cache.computed_at,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    parser = argparse.ArgumentParser(description="번들로 편입 자산의 추정 가치를 계산해 valuation_cache에 넣는다")
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--asset-id", type=int, nargs="*", help="이 자산만 계산한다")
    parser.add_argument("--allow-stack-mismatch", action="store_true", help="번들을 학습한 numpy, pandas, scipy 버전과 달라도 계산한다")
    args = parser.parse_args(argv)

    bundle = model_bundle.load_bundle(args.bundle)
    mismatch = model_bundle.stack_mismatch(bundle)
    if mismatch and not args.allow_stack_mismatch:
        print("번들을 학습한 환경과 라이브러리 버전이 다르다(같은 값이 나온다고 확인되지 않음):", ", ".join(mismatch))
        print("그래도 계산하려면 --allow-stack-mismatch")
        return 1

    engine = make_engine()
    with Session(engine) as session, session.begin():
        run = compute_valuations(session, bundle, args.asset_id)
    print(f"번들 {bundle.version}: 저장 {len(run.stored)}건, 건너뜀 {len(run.skipped)}건")
    for asset_id, reason in run.skipped.items():
        print(f"  자산 {asset_id}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

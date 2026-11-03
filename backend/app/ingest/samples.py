"""학습 표본(parquet) -> sample 테이블.

한 행은 거래, 감정평가, 매물 호가 중 하나다. 원본의 appraisal, listing 표시를 deal_type 하나로 합치고,
자주 쓰는 열만 전용 열로 옮기며 나머지 모델 변수는 원본 열 이름 그대로 features(JSONB)에 둔다.

다시 적재하면 source_id가 같은 행을 갱신한다. 원본에서 사라진 행은 지우지 않는다.
"""
from __future__ import annotations

import datetime as dt
import math
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import Sample

# 기획서의 가치 모델 범위: 국내와 미국. 그 밖의 나라 표본은 원본에 있어도 적재하지 않는다.
DEFAULT_COUNTRIES = ("Republic of Korea", "United States")

# sample의 전용 열로 옮기는 원본 열. 나머지는 모두 features에 들어간다.
TYPED_SOURCE_COLUMNS = frozenset(
    {
        "id",
        "name",
        "address",
        "country",
        "type",
        "subtype",
        "currency",
        "price",
        "contract_date",
        "gross_floor_area",
        "land_area",
        "completion_year",
        "latitude",
        "longitude",
        "is_strata",
    }
)

CHUNK = 200


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # 리스트처럼 pd.isna가 배열을 돌려주는 값
        return False


def _decimal(value: Any) -> Decimal | None:
    return None if _missing(value) else Decimal(str(value))


def _float(value: Any) -> float | None:
    return None if _missing(value) else float(value)


def _int(value: Any) -> int | None:
    return None if _missing(value) else int(value)


def _bool(value: Any) -> bool | None:
    return None if _missing(value) else bool(float(value))


def _date(value: Any) -> dt.date | None:
    if _missing(value):
        return None
    if isinstance(value, dt.datetime):  # pd.Timestamp 포함
        return value.date()
    if isinstance(value, dt.date):
        return value
    return pd.to_datetime(value).date()


def _flag(value: Any) -> bool:
    return not _missing(value) and float(value) == 1.0


def json_safe(value: Any) -> Any:
    """JSONB에 넣을 수 있는 값으로 바꾼다(결측은 null, 날짜는 ISO 문자열)."""
    if _missing(value):
        return None
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):  # numpy 스칼라
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    return str(value)


def deal_type(record: dict[str, Any]) -> str:
    if _flag(record.get("appraisal")):
        return "appraisal"
    if _flag(record.get("listing")):
        return "listing"
    return "transaction"


def currency_by_country(frame: pd.DataFrame) -> dict[str, str]:
    """나라 -> 그 나라 행들이 쓰는 통화. 통화가 하나로 정해지는 나라만 담는다."""
    known = frame.dropna(subset=["currency"]).groupby("country")["currency"].unique()
    return {country: str(values[0]) for country, values in known.items() if len(values) == 1}


def sample_rows(frame: pd.DataFrame, countries: Iterable[str] = DEFAULT_COUNTRIES) -> list[dict[str, Any]]:
    """원본 표 -> sample 열 이름으로 된 dict 목록(DB 없이 확인할 수 있는 순수 변환).

    원본에 통화가 비어 있는 행이 있다(한국 8건, 가격은 원화). 빈 값을 그대로 넘기면 pandas 버전에 따라 NULL이나
    문자열 'NaN'이 들어가므로, 그 나라의 행이 모두 쓰는 통화로 채우고 정할 수 없으면 멈춘다.
    """
    wanted = set(countries)
    currencies = currency_by_country(frame)
    rows = []
    for record in frame[frame["country"].isin(wanted)].to_dict("records"):
        currency = None if _missing(record.get("currency")) else str(record["currency"])
        if currency is None:
            currency = currencies.get(record["country"])
        if currency is None:
            raise ValueError(f"표본 {record['id']}: 통화가 비어 있고 {record['country']}의 통화도 하나로 정해지지 않는다")
        rows.append(
            {
                "source_id": int(record["id"]),
                "name": None if _missing(record.get("name")) else str(record["name"]),
                "address": None if _missing(record.get("address")) else str(record["address"]),
                "country": record["country"],
                "property_type": None if _missing(record.get("type")) else str(record["type"]),
                "subtype": None if _missing(record.get("subtype")) else str(record["subtype"]),
                "deal_type": deal_type(record),
                "currency": currency,
                "price": _decimal(record.get("price")),
                "contract_date": _date(record.get("contract_date")),
                "gross_floor_area": _float(record.get("gross_floor_area")),
                "land_area": _float(record.get("land_area")),
                "completion_year": _int(record.get("completion_year")),
                "latitude": _float(record.get("latitude")),
                "longitude": _float(record.get("longitude")),
                "is_strata": _bool(record.get("is_strata")),
                "features": {
                    key: json_safe(value)
                    for key, value in record.items()
                    if key not in TYPED_SOURCE_COLUMNS
                },
            }
        )
    return rows


def load_samples(
    session: Session, parquet_path: Path, countries: Iterable[str] = DEFAULT_COUNTRIES
) -> list[dict[str, Any]]:
    rows = sample_rows(pd.read_parquet(parquet_path), countries)
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start : start + CHUNK]
        stmt = insert(Sample).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Sample.source_id],
            set_={column: stmt.excluded[column] for column in chunk[0] if column != "source_id"},
        )
        session.execute(stmt)
    return rows

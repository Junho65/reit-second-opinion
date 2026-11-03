import datetime as dt
import json
from decimal import Decimal

import pandas as pd
import pytest

from app.ingest.samples import deal_type, json_safe, sample_rows


def by_id(rows):
    return {row["source_id"]: row for row in rows}


def test_only_requested_countries_are_kept(sample_frame):
    rows = sample_rows(sample_frame)
    assert sorted(row["source_id"] for row in rows) == [1, 2, 3]  # 프랑스 행(4)은 빠진다
    assert len(sample_rows(sample_frame, countries=["France"])) == 1


def test_blank_currency_takes_the_countrys_one_currency(sample_frame):
    blank = sample_frame.copy()
    blank["currency"] = blank["currency"].astype(object)
    blank.loc[blank["id"] == 1, "currency"] = None  # 같은 나라의 다른 행(2번)은 KRW
    rows = by_id(sample_rows(blank))

    assert rows[1]["currency"] == "KRW"
    assert all(isinstance(row["currency"], str) for row in rows.values())

    blank.loc[blank["id"] == 2, "currency"] = float("nan")  # 이제 한국 행 모두 비었다
    with pytest.raises(ValueError, match="통화"):
        sample_rows(blank)


def test_blank_currency_in_a_country_without_a_single_currency_stops_the_load(sample_frame):
    mixed = sample_frame.copy()
    mixed["currency"] = mixed["currency"].astype(object)
    mixed.loc[mixed["id"] == 2, "currency"] = "USD"  # 한국에 통화가 둘(KRW, USD)
    extra = mixed[mixed["id"] == 1].copy()
    extra["id"] = 9
    extra["currency"] = None
    with pytest.raises(ValueError, match="통화"):
        sample_rows(pd.concat([mixed, extra], ignore_index=True))


def test_deal_type_merges_appraisal_and_listing_flags(sample_frame):
    rows = by_id(sample_rows(sample_frame))
    assert rows[1]["deal_type"] == "transaction"
    assert rows[2]["deal_type"] == "appraisal"
    assert rows[3]["deal_type"] == "listing"
    assert deal_type({"appraisal": float("nan"), "listing": float("nan")}) == "transaction"


def test_typed_columns_convert_and_missing_becomes_none(sample_frame):
    rows = by_id(sample_rows(sample_frame))

    full = rows[1]
    assert full["price"] == Decimal("207900000000.0")
    assert full["contract_date"] == dt.date(2026, 3, 5)
    assert full["completion_year"] == 2001 and isinstance(full["completion_year"], int)
    assert full["is_strata"] is False
    assert full["property_type"] == "Office"
    assert full["gross_floor_area"] == 1000.5 and isinstance(full["gross_floor_area"], float)

    sparse = rows[3]
    assert sparse["contract_date"] is None
    assert sparse["completion_year"] is None
    assert sparse["is_strata"] is None
    assert sparse["subtype"] is None


def test_features_keep_the_other_columns_under_their_original_names(sample_frame):
    rows = by_id(sample_rows(sample_frame))
    features = rows[3]["features"]

    assert features["zoning_max_far"] == 800.0
    assert features["listing"] == 1.0
    assert features["appraisal"] is None  # NaN은 null
    assert features["closing_date"] == "2026-03-10"
    assert features["rent_restriction_end"] == "2030-01-01"  # 날짜는 ISO 문자열
    assert not {"id", "price", "country", "type"} & features.keys()  # 전용 열은 중복 저장하지 않는다
    json.dumps(features)  # JSON으로 직렬화할 수 있어야 한다


def test_json_safe_handles_numpy_and_special_floats():
    import numpy as np

    assert json_safe(np.float64(1.5)) == 1.5
    assert json_safe(np.int64(3)) == 3
    assert json_safe(np.bool_(True)) is True
    assert json_safe(float("inf")) is None
    assert json_safe(float("nan")) is None
    assert json_safe([1, float("nan")]) == [1, None]

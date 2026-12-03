"""편입가 검증: 번들 -> valuation_cache -> GET /valuation.

한화빌딩 행을 임시 Postgres의 sample에 넣고(적재 경로 그대로), 번들로 추정해 milleans의 값과 비교한다.
번들은 fixtures/hanwha_loo의 spec과 철도 접근도로 만들고, 보정 오차(residuals)는 값을 알 수 있게 직접 정한다.
"""
import json
import math
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.appraisals import APPRAISALS, apply_appraisals
from app.db import get_session
from app.ingest.samples import load_samples
from app.main import app
from app.model import bundle as model_bundle
from app.model import builders_model as bm
from app.model.bundle import Bundle
from app.models import Asset, Disclosure, Reit, Sample, ValuationCache
from app.valuation import latest_valuations
from app.valuation_batch import compute_valuations, sample_frame

FIXTURES = Path(__file__).parent / "fixtures" / "hanwha_loo"
SOURCE_ID = 624
ESTIMATE = 663836101904.6378  # milleans의 한화빌딩 제외 추정(원)


@pytest.fixture(scope="module")
def target() -> pd.DataFrame:
    return pd.read_parquet(FIXTURES / "target.parquet")


def make_bundle(target, *, residuals=None, fsd=0.3858688, excluded=(SOURCE_ID,), country="Republic of Korea") -> Bundle:
    spec = bm.BuildersModelSpec.from_dict(json.loads((FIXTURES / "spec.json").read_text(encoding="utf-8")))
    row = target.iloc[0]
    return Bundle(
        version="kr-test",
        country=country,
        trained_at="2026-11-05T00:00:00+00:00",
        milleans_head="test",
        stack={},
        n_train=434,
        excluded_source_ids=frozenset(excluded),
        spec=spec,
        residuals=np.asarray(residuals if residuals is not None else np.linspace(-0.5, 0.5, 101)),
        fsd=fsd,
        mdape_pct=24.5,
        rail_access={SOURCE_ID: (float(row["rail_access"]), str(row["rail_access_month"]))},
    )


def sample_parquet(tmp_path, target) -> Path:
    path = tmp_path / "samples.parquet"
    target.drop(columns=["rail_access", "rail_access_tau", "rail_access_month"]).assign(
        rail_access=1007116.4, rail_access_tau=13.446316981806339, rail_access_month="2024-08"
    ).to_parquet(path)
    return path


@pytest.fixture
def seeded(migrated_engine, tmp_path, target):
    """sample에 한화빌딩, reit와 asset에 한화리츠의 한화빌딩(편입가 8,080억)을 넣는다."""
    with Session(migrated_engine) as session, session.begin():
        load_samples(session, sample_parquet(tmp_path, target), ("Republic of Korea",))
        reit = Reit(name="한화리츠")
        session.add(reit)
        session.flush()
        sample = session.scalar(select(Sample).where(Sample.source_id == SOURCE_ID))
        session.add(
            Asset(
                reit_id=reit.id,
                name="장교동 한화빌딩",
                address="서울특별시 중구 청계천로 86",
                country="Republic of Korea",
                property_type="Office",
                acquisition_price=Decimal("808000000000"),
                appraisal_value=Decimal("808200000000"),
                currency="KRW",
                acquired_at=date(2024, 8, 12),
                sample_id=sample.id,
            )
        )
    return migrated_engine


def test_sample_frame_rebuilds_the_training_row(seeded, target):
    with Session(seeded) as session:
        frame = sample_frame([session.scalar(select(Sample).where(Sample.source_id == SOURCE_ID))])
    original = target.drop(columns=["rail_access", "rail_access_tau", "rail_access_month"])
    rebuilt = frame.drop(columns=["rail_access", "rail_access_tau", "rail_access_month"])
    assert set(rebuilt.columns) == set(original.columns)  # JSONB는 키 순서를 보존하지 않는다
    for column in original.columns:
        a, b = original[column].iloc[0], rebuilt[column].iloc[0]
        assert (pd.isna(a) and pd.isna(b)) or a == b, column


def test_a_row_rebuilt_from_the_database_is_priced_like_milleans(seeded, target):
    with Session(seeded) as session:
        frame = sample_frame([session.scalar(select(Sample).where(Sample.source_id == SOURCE_ID))])
    parts = model_bundle.estimate(make_bundle(target), frame).iloc[0]
    assert parts["total"] == pytest.approx(ESTIMATE, rel=1e-9)
    assert parts["land_value"] + parts["building_value"] == pytest.approx(parts["total"], rel=1e-12)


def test_compute_valuations_stores_estimate_range_and_place_of_the_purchase_price(seeded, target):
    bundle = make_bundle(target)
    with Session(seeded) as session, session.begin():
        run = compute_valuations(session, bundle)
    assert len(run.stored) == 1 and not run.skipped

    with Session(seeded) as session:
        cache = session.scalar(select(ValuationCache))
        assert float(cache.estimated_value) == pytest.approx(ESTIMATE, rel=1e-9)
        assert float(cache.range_low) == pytest.approx(ESTIMATE * math.exp(-0.3858688), rel=1e-9)
        assert float(cache.range_high) == pytest.approx(ESTIMATE * math.exp(0.3858688), rel=1e-9)
        assert cache.model_version == "kr-test"
        # 편입가 8,080억 = 추정의 1.217배, log 0.197. 오차 101개가 -0.5~0.5에 고르게 퍼져 있으니 그보다 큰 것은 약 30%.
        assert float(cache.purchase_percentile) == pytest.approx(30.0, abs=1.0)
        assert cache.within_range is True
        # 감정가 8,082억도 같은 계산으로 위치를 낸다(log 0.197, 편입가와 같은 칸)
        assert float(cache.appraisal_percentile) == pytest.approx(30.0, abs=1.0)


def test_an_asset_without_appraisal_has_no_appraisal_position(seeded, target):
    with Session(seeded) as session, session.begin():
        session.scalar(select(Asset)).appraisal_value = None
        compute_valuations(session, make_bundle(target))
    with Session(seeded) as session:
        cache = session.scalar(select(ValuationCache))
        assert cache.appraisal_percentile is None and cache.purchase_percentile is not None
        row = latest_valuations(session)[0]
    assert row["appraisal_value"] is None and row["appraisal_within_range"] is None


def test_an_appraisal_in_another_currency_is_not_placed(seeded, target):
    with Session(seeded) as session, session.begin():
        session.scalar(select(Asset)).currency = "USD"
        compute_valuations(session, make_bundle(target))
    with Session(seeded) as session:
        cache = session.scalar(select(ValuationCache))
        assert cache.appraisal_percentile is None and cache.purchase_percentile is None
        assert latest_valuations(session)[0]["appraisal_within_range"] is None


def test_a_purchase_price_outside_the_range_is_flagged(seeded, target):
    with Session(seeded) as session, session.begin():
        session.scalar(select(Asset)).acquisition_price = Decimal("1500000000000")  # 1.5조
        compute_valuations(session, make_bundle(target))
    with Session(seeded) as session:
        cache = session.scalar(select(ValuationCache))
        assert cache.within_range is False
        assert float(cache.purchase_percentile) == 0.0  # 이보다 큰 오차는 한 번도 없었다


def test_recomputing_the_same_bundle_replaces_the_row(seeded, target):
    for fsd in (0.2, 0.4):
        with Session(seeded) as session, session.begin():
            compute_valuations(session, make_bundle(target, fsd=fsd))
    with Session(seeded) as session:
        rows = session.scalars(select(ValuationCache)).all()
        assert len(rows) == 1 and float(rows[0].fsd) == 0.4


@pytest.mark.parametrize(
    "bundle_args, reason",
    [
        ({"excluded": ()}, "학습 표본에 들어 있어"),
        ({"country": "United States"}, "United States"),
    ],
)
def test_assets_the_bundle_cannot_validate_are_skipped_with_a_reason(seeded, target, bundle_args, reason):
    with Session(seeded) as session, session.begin():
        run = compute_valuations(session, make_bundle(target, **bundle_args))
    assert not run.stored
    assert reason in next(iter(run.skipped.values()))
    with Session(seeded) as session:
        assert session.scalar(select(ValuationCache)) is None


def test_an_asset_without_stored_rail_access_cannot_be_priced(seeded, target):
    bundle = make_bundle(target)
    bundle = Bundle(**{**bundle.__dict__, "rail_access": {}})
    with Session(seeded) as session, session.begin():
        run = compute_valuations(session, bundle)
    assert not run.stored and "철도 접근도" in next(iter(run.skipped.values()))


def test_sample_frame_moves_only_the_date_of_an_as_of_row(seeded):
    with Session(seeded) as session:
        row = session.scalar(select(Sample).where(Sample.source_id == SOURCE_ID))
        plain = sample_frame([row])
        moved = sample_frame([row], {SOURCE_ID: "2026-08-12", 999: "2000-01-01"})
    assert plain["contract_date"].iloc[0] == date(2024, 8, 12)
    assert moved["contract_date"].iloc[0] == date(2026, 8, 12)
    assert plain.drop(columns="contract_date").equals(moved.drop(columns="contract_date"))


def test_an_as_of_date_prices_the_row_at_that_date(seeded, target):
    """당산처럼 표본 행이 옛 거래뿐인 건물은 편입일로 추정한다. 날짜는 시간 요인과 건물 나이로 들어가고, 번들의 철도 접근도는 그 달 것이다."""
    bundle = make_bundle(target)
    rail = bundle.rail_access[SOURCE_ID]
    moved = Bundle(**{**bundle.__dict__, "as_of": {SOURCE_ID: "2026-08-12"}, "rail_access": {SOURCE_ID: (rail[0], "2026-08")}})
    with Session(seeded) as session, session.begin():
        sample = session.scalar(select(Sample).where(Sample.source_id == SOURCE_ID))
        frame = sample_frame([sample])
        # 이 spec은 한국에 시간 기울기가 있다. 없으면 아래 비교가 날짜를 보지 못한다.
        assert bm.build_time_factor(sample_frame([sample], moved.as_of), bundle.spec)[0] != pytest.approx(
            bm.build_time_factor(frame, bundle.spec)[0]
        )
        run = compute_valuations(session, moved)
    assert run.stored and not run.skipped

    frame["contract_date"] = date(2026, 8, 12)  # 같은 일을 손으로 한 값과 같아야 한다
    by_hand = model_bundle.estimate(moved, frame).iloc[0]["total"]
    with Session(seeded) as session:
        stored = float(session.scalar(select(ValuationCache)).estimated_value)
    assert stored == pytest.approx(by_hand, rel=1e-12)
    assert stored != pytest.approx(ESTIMATE, rel=1e-3)  # 날짜가 추정을 실제로 움직였다


def test_an_as_of_row_needs_rail_access_of_the_same_month(seeded, target):
    """번들의 철도 접근도가 표본 행의 옛 달 것이면(날짜만 바꿨다면) 가격을 내지 않는다. 다른 달의 값을 조용히 쓰지 않는다."""
    bundle = make_bundle(target)
    stale = Bundle(**{**bundle.__dict__, "as_of": {SOURCE_ID: "2026-08-12"}})  # 철도 접근도는 2024-08 것 그대로
    with Session(seeded) as session, session.begin():
        run = compute_valuations(session, stale)
    assert not run.stored and "철도 접근도" in next(iter(run.skipped.values()))


def test_an_asset_not_linked_to_a_sample_is_reported(seeded, target):
    with Session(seeded) as session, session.begin():
        reit = session.scalar(select(Reit))
        other = Asset(reit_id=reit.id, name="다른 자산")
        session.add(other)
        session.flush()
        other_id = other.id
        run = compute_valuations(session, make_bundle(target), [other_id])
    assert run.skipped == {other_id: "학습 표본과 연결되지 않은 자산(특성 자료가 없다)"}


# --- API ---------------------------------------------------------------------------------------------------


@pytest.fixture
def client(seeded, target):
    with Session(seeded) as session, session.begin():
        compute_valuations(session, make_bundle(target))

    def override():
        with Session(seeded) as session:
            yield session

    app.dependency_overrides[get_session] = override
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_get_valuation_lists_the_asset_with_its_range(client):
    body = client.get("/valuation").json()
    assert len(body) == 1
    item = body[0]
    assert item["asset_name"] == "장교동 한화빌딩" and item["reit"] == "한화리츠"
    assert round(item["estimated_value"] / 1e8) == 6638
    assert item["acquisition_price"] == 808000000000.0
    assert item["range_low"] < item["acquisition_price"] < item["range_high"]
    assert item["within_range"] is True and item["needs_review"] is False and item["note"] is None
    assert item["model_version"] == "kr-test"
    assert item["acquisition_source"] is None  # 취득 공시와 연결하지 않은 자산


def test_get_valuation_links_the_purchase_price_to_its_acquisition_filing(seeded, target, client):
    url = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20240812000123"
    with Session(seeded) as session, session.begin():
        asset = session.scalar(select(Asset))
        disclosure = Disclosure(
            rcept_no="20240812000123", reit_id=asset.reit_id, report_name="부동산취득결정", kind="acquisition", filed_at=date(2024, 8, 12), url=url
        )
        session.add(disclosure)
        session.flush()
        asset.disclosure_id = disclosure.id
    item = client.get("/valuation").json()[0]
    assert item["acquisition_source"] == {"title": "부동산취득결정", "rcept_no": "20240812000123", "filed_at": "2024-08-12", "url": url}


def test_get_valuation_shows_the_appraisal_with_its_position_and_basis(seeded, target, client):
    with Session(seeded) as session, session.begin():
        apply_appraisals(session, [item for item in APPRAISALS if item.asset == "장교동 한화빌딩"])
        compute_valuations(session, make_bundle(target))
    item = client.get("/valuation").json()[0]
    assert item["appraisal_value"] == 808100000000.0  # 경일 8,080억과 대일 8,082억의 평균
    assert item["appraisal_within_range"] is True
    assert item["appraisal_percentile"] == pytest.approx(30.0, abs=1.0)
    detail = item["appraisal_detail"]
    assert detail["method"] == "mean"
    assert [(o["firm"], o["value"], o["as_of"]) for o in detail["opinions"]] == [
        ("경일감정평가법인", 808000000000.0, "2024-05-02"),
        ("대일감정평가법인", 808200000000.0, "2024-05-02"),
    ]
    assert detail["source"]["rcept_no"] == "20240924000004" and detail["source"]["filed_at"] == "2024-09-24"
    assert detail["source"]["url"].endswith("rcpNo=20240924000004")


def test_an_appraisal_outside_the_range_is_shown_but_does_not_flag_the_asset(seeded, target, client):
    """검토 표시는 편입가로만 한다. 감정가는 범위 밖이라도 위치만 보인다."""
    with Session(seeded) as session, session.begin():
        session.scalar(select(Asset)).appraisal_value = Decimal("1500000000000")
        compute_valuations(session, make_bundle(target))
    item = client.get("/valuation").json()[0]
    assert item["appraisal_within_range"] is False and item["appraisal_percentile"] == 0.0
    assert item["within_range"] is True and item["needs_review"] is False and item["note"] is None
    assert item["appraisal_detail"] is None  # 근거를 채우지 않은 값


def test_get_valuation_filters_by_reit_and_finds_one_asset(client):
    assert len(client.get("/valuation", params={"reit": "한화리츠"}).json()) == 1
    assert client.get("/valuation", params={"reit": "없는리츠"}).json() == []
    asset_id = client.get("/valuation").json()[0]["asset_id"]
    assert client.get(f"/valuation/{asset_id}").json()["asset_id"] == asset_id


def test_get_valuation_of_an_asset_without_estimate_is_404(client):
    response = client.get("/valuation/999999")
    assert response.status_code == 404


@pytest.mark.parametrize("price, direction", [("1500000000000", "높다"), ("200000000000", "낮다")])
def test_an_outside_price_gets_the_review_note_with_its_direction(seeded, target, client, price, direction):
    with Session(seeded) as session, session.begin():
        session.scalar(select(Asset)).acquisition_price = Decimal(price)
        compute_valuations(session, make_bundle(target))
    item = client.get("/valuation").json()[0]
    assert item["within_range"] is False and item["needs_review"] is True
    assert item["note"] == f"추가 확인 필요: 편입가가 추정 범위보다 {direction}"


def test_latest_valuation_wins_when_a_newer_bundle_exists(seeded, target):
    with Session(seeded) as session, session.begin():
        compute_valuations(session, make_bundle(target, fsd=0.2))
    newer = make_bundle(target, fsd=0.3)
    newer = Bundle(**{**newer.__dict__, "version": "kr-test-2"})
    with Session(seeded) as session, session.begin():
        compute_valuations(session, newer)
    with Session(seeded) as session:
        rows = latest_valuations(session)
    assert [row["model_version"] for row in rows] == ["kr-test-2"]

import datetime as dt
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.db import get_database_url

BACKEND_DIR = Path(__file__).resolve().parents[1]


def alembic_config(url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


@pytest.fixture
def make_alembic_config():
    return alembic_config


@pytest.fixture
def scratch_db_url():
    """테스트마다 임시 데이터베이스를 만들어 쓰고 지운다.

    Postgres에 연결할 수 없으면 건너뛰며, CI처럼 반드시 돌아야 하는 곳에서는
    REQUIRE_DB=1로 연결 실패를 오류로 만든다.
    """
    base = make_url(get_database_url())
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    name = f"reit_test_{uuid.uuid4().hex[:8]}"
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    except Exception as exc:
        admin.dispose()
        if os.environ.get("REQUIRE_DB"):
            raise
        pytest.skip(f"Postgres에 연결할 수 없음({type(exc).__name__})")
    try:
        yield base.set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture
def migrated_engine(scratch_db_url):
    command.upgrade(alembic_config(scratch_db_url), "head")
    engine = create_engine(scratch_db_url)
    yield engine
    engine.dispose()


# --- 적재 테스트용 가짜 원본 -------------------------------------------------


def _sample_record(**overrides):
    record = dict(
        id=1,
        name="가빌딩",
        address="서울 중구",
        country="Republic of Korea",
        type="Office",
        subtype=None,
        currency="KRW",
        price=2.079e11,
        contract_date=dt.date(2026, 3, 5),
        gross_floor_area=1000.5,
        land_area=300.0,
        completion_year=2001.0,
        latitude=37.5,
        longitude=127.0,
        is_strata=0.0,
        appraisal=0.0,
        listing=np.nan,
        lending_purpose=0.0,
        closing_date="2026-03-10",
        rent_restriction_end=None,
        zoning_max_far=800.0,
    )
    record.update(overrides)
    return record


@pytest.fixture
def sample_frame():
    return pd.DataFrame(
        [
            _sample_record(id=1),  # 한국 거래
            _sample_record(id=2, name="나빌딩", appraisal=1.0, price=1.9e11),  # 한국 감정평가
            _sample_record(  # 미국 매물 호가, 결측이 많은 행
                id=3,
                name="Tower C",
                country="United States",
                currency="USD",
                price=5.0e7,
                contract_date=None,
                completion_year=np.nan,
                is_strata=np.nan,
                appraisal=np.nan,
                listing=1.0,
                rent_restriction_end=dt.date(2030, 1, 1),
            ),
            _sample_record(id=4, name="Tour D", country="France", currency="EUR"),  # 범위 밖 나라
        ]
    )


def _loan(**overrides):
    item = dict(
        lender="A은행",
        amount_million_krw=50000.0,
        rate_pct=5.2,
        all_in_rate_pct=None,
        fee_pct=None,
        spread_pct=2.4,
        benchmark_index="CD_91D",
        benchmark_value_pct=None,
        drawdown_date="2025-04-01",
        maturity_date="2027-04-01",
        rate_type="CD금리(변동)",
        secured=True,
        collateral_type="real_estate_lien",
        consolidation_scope="consolidated",
        lookthrough_only=False,
        matched_assets=["가빌딩"],
        remarks="비고",
    )
    item.update(overrides)
    return item


@pytest.fixture
def source_dir(tmp_path, sample_frame):
    """milleans data 폴더를 흉내 낸 임시 폴더."""
    root = tmp_path / "milleans_data"
    (root / "datasets").mkdir(parents=True)
    sample_frame.to_parquet(root / "datasets" / "price_pooled_training_dataset.parquet")

    debt_dir = root / "reits_info" / "liabilities" / "debt"
    debt_dir.mkdir(parents=True)

    def write(name, payload):
        (debt_dir / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    meta = dict(as_of="2026-06-30", fiscal_period="제 10 기", source_document=None)
    write(
        "가리츠_secured_loan.json",
        dict(reit="가리츠", source_pages={"loans": "10:20"}, loans=[_loan(), _loan(lender="B은행", rate_type="고정")], **meta),
    )
    write(
        "가리츠_secured_bond.json",
        dict(
            reit="가리츠",
            source_pages=None,
            bonds=[dict(type="담보부사채", lender_or_arranger="C증권", amount_million_krw=30000, rate_pct=4.1,
                        issue_date="2024-06-10", maturity_date="2027-06-10", rate_type="fixed", secured=True,
                        matched_assets=[])],
            collateral_trust_groups=[],
            **meta,
        ),
    )
    write(
        "가리츠_unsecured_bond.json",
        dict(
            reit="가리츠",
            source_pages=None,
            bonds=[dict(type="회사채", lender_or_arranger="D증권", amount_million_krw=20000, rate_pct=3.9,
                        issue_date="2025-01-15", maturity_date="2028-01-15", rate_type="할인", secured=False)],
            collateral_trust_groups=[],
            **meta,
        ),
    )
    write("나리츠_secured_loan.json", dict(reit="나리츠", source_pages=None, loans=[], **meta))  # 차입이 없는 리츠
    return root

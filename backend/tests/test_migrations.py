"""마이그레이션이 실제 Postgres에서 적용되는지 확인한다.

테스트마다 임시 데이터베이스를 만들어 쓰고 지운다. Postgres에 연결할 수 없으면 건너뛰며,
CI처럼 반드시 돌아야 하는 곳에서는 REQUIRE_DB=1로 연결 실패를 오류로 만든다.
"""
import os
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from app import models  # noqa: F401  (Base.metadata에 테이블 등록)
from app.db import Base, get_database_url

BACKEND_DIR = Path(__file__).resolve().parents[1]
EXPECTED_TABLES = {
    "reit",
    "disclosure",
    "sample",
    "asset",
    "debt",
    "valuation_cache",
    "refi_cache",
}


@pytest.fixture
def scratch_db_url():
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


def alembic_config(url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def test_upgrade_creates_every_table(scratch_db_url):
    command.upgrade(alembic_config(scratch_db_url), "head")

    engine = create_engine(scratch_db_url)
    try:
        assert set(inspect(engine).get_table_names()) == EXPECTED_TABLES | {"alembic_version"}
    finally:
        engine.dispose()


def test_models_and_migration_agree(scratch_db_url):
    """모델을 고치고 마이그레이션을 빼먹으면 여기서 걸린다(alembic check와 같은 검사)."""
    command.upgrade(alembic_config(scratch_db_url), "head")

    engine = create_engine(scratch_db_url)
    try:
        with engine.connect() as conn:
            diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
        assert diff == []
    finally:
        engine.dispose()


def test_downgrade_removes_every_table(scratch_db_url):
    cfg = alembic_config(scratch_db_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")

    engine = create_engine(scratch_db_url)
    try:
        assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    finally:
        engine.dispose()


def test_check_constraints_reject_unknown_values(scratch_db_url):
    command.upgrade(alembic_config(scratch_db_url), "head")

    engine = create_engine(scratch_db_url)
    try:
        with pytest.raises(IntegrityError):
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO sample (source_id, country, deal_type, currency) "
                        "VALUES (1, 'Republic of Korea', 'rumor', 'KRW')"
                    )
                )
        with pytest.raises(IntegrityError):
            with engine.begin() as conn:
                conn.execute(text("INSERT INTO reit (name) VALUES ('테스트리츠')"))
                conn.execute(
                    text(
                        "INSERT INTO debt (reit_id, instrument, snapshot_as_of) "
                        "SELECT id, 'swap', '2026-06-30' FROM reit"
                    )
                )
    finally:
        engine.dispose()

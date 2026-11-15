"""마이그레이션이 실제 Postgres에서 적용되는지 확인한다. 임시 DB 준비는 conftest.py의 scratch_db_url."""
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from app import models  # noqa: F401  (Base.metadata에 테이블 등록)
from app.db import Base

EXPECTED_TABLES = {
    "reit",
    "disclosure",
    "sample",
    "asset",
    "debt",
    "valuation_cache",
    "refi_cache",
    "benchmark_rate",
    "fx_rate",
    "reit_market",
    "debt_extraction",
    "ownership_entity",
    "ownership_edge",
    "chunk",
    "qa_log",
}


def test_upgrade_creates_every_table(migrated_engine):
    assert set(inspect(migrated_engine).get_table_names()) == EXPECTED_TABLES | {"alembic_version"}


def test_models_and_migration_agree(migrated_engine):
    """모델을 고치고 마이그레이션을 빼먹으면 여기서 걸린다(alembic check와 같은 검사)."""
    with migrated_engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def test_downgrade_removes_every_table(scratch_db_url, make_alembic_config):
    cfg = make_alembic_config(scratch_db_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")

    engine = create_engine(scratch_db_url)
    try:
        assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    finally:
        engine.dispose()


def test_migration_0010_renames_only_the_usd_benchmarks_that_say_sofr(scratch_db_url, make_alembic_config):
    """공시 추출이 SOFR를 OTHER로 적은 달러 차입만 이름을 고치고, LIBOR나 다른 통화의 OTHER는 그대로 둔다."""
    cfg = make_alembic_config(scratch_db_url)
    command.upgrade(cfg, "0009")
    engine = create_engine(scratch_db_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO reit (name) VALUES ('테스트리츠')"))
            for currency, benchmark, raw in [
                ("USD", "OTHER", "3) 리파이낸싱 금리(변동): 1개월물SOFR금리 + 2.4%"),
                ("USD", "OTHER", "변동금리(LIBOR+1.60%p)"),
                ("EUR", "OTHER", "SOFR 기준이라고 잘못 적힌 유로 차입"),
                ("USD", "CD_91D", "SOFR"),
            ]:
                conn.execute(
                    text(
                        "INSERT INTO debt (reit_id, instrument, snapshot_as_of, original_currency, benchmark_index, rate_type_raw) "
                        "VALUES ((SELECT id FROM reit LIMIT 1), 'loan', '2026-06-30', :currency, :benchmark, :raw)"
                    ),
                    {"currency": currency, "benchmark": benchmark, "raw": raw},
                )
        command.upgrade(cfg, "head")
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT original_currency, benchmark_index FROM debt ORDER BY id")).all()
        assert [tuple(r) for r in rows] == [("USD", "SOFR"), ("USD", "OTHER"), ("EUR", "OTHER"), ("USD", "CD_91D")]
    finally:
        engine.dispose()


def test_check_constraints_reject_unknown_values(migrated_engine):
    with pytest.raises(IntegrityError):
        with migrated_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO sample (source_id, country, deal_type, currency) "
                    "VALUES (1, 'Republic of Korea', 'rumor', 'KRW')"
                )
            )
    with pytest.raises(IntegrityError):
        with migrated_engine.begin() as conn:
            conn.execute(text("INSERT INTO reit (name) VALUES ('테스트리츠')"))
            conn.execute(
                text(
                    "INSERT INTO debt (reit_id, instrument, snapshot_as_of) "
                    "SELECT id, 'swap', '2026-06-30' FROM reit"
                )
            )

"""적재를 임시 Postgres에 실제로 실행해 확인한다(conftest.py의 migrated_engine)."""
import json

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ingest import load_all
from app.models import Debt, Reit, Sample


def count(session, model, *where):
    return session.scalar(select(func.count()).select_from(model).where(*where))


def test_load_all_fills_reit_sample_and_debt(migrated_engine, source_dir):
    loaded = load_all(migrated_engine, source_dir)
    assert loaded == {"samples": 3, "debts": 4}

    with Session(migrated_engine) as session:
        # 차입이 없는 리츠(나리츠)도 reit 행은 만든다.
        assert set(session.scalars(select(Reit.name))) == {"가리츠", "나리츠"}

        kinds = dict(session.execute(select(Sample.deal_type, func.count()).group_by(Sample.deal_type)).all())
        assert kinds == {"transaction": 1, "appraisal": 1, "listing": 1}
        assert count(session, Sample, Sample.country == "France") == 0

        instruments = dict(session.execute(select(Debt.instrument, func.count()).group_by(Debt.instrument)).all())
        assert instruments == {"loan": 2, "secured_bond": 1, "unsecured_bond": 1}


def test_values_survive_the_round_trip(migrated_engine, source_dir):
    load_all(migrated_engine, source_dir)

    with Session(migrated_engine) as session:
        listing = session.scalar(select(Sample).where(Sample.source_id == 3))
        assert listing.features["appraisal"] is None
        assert listing.features["rent_restriction_end"] == "2030-01-01"
        assert listing.contract_date is None and listing.is_strata is None

        loan = session.scalar(select(Debt).where(Debt.lender == "A은행"))
        assert float(loan.rate_pct) == 5.2
        assert loan.rate_type == "floating" and loan.rate_type_raw == "CD금리(변동)"
        assert loan.matched_assets == ["가빌딩"]
        assert loan.source_pages == {"loans": "10:20"}

        # 원본에 source_pages가 없으면 JSON null이 아니라 SQL NULL이어야 한다.
        assert count(session, Debt, Debt.source_pages.is_(None)) == 2


def test_loading_twice_does_not_duplicate_rows(migrated_engine, source_dir):
    load_all(migrated_engine, source_dir)
    load_all(migrated_engine, source_dir)

    with Session(migrated_engine) as session:
        assert count(session, Sample) == 3
        assert count(session, Debt) == 4
        assert count(session, Reit) == 2


def test_blank_currency_in_the_source_is_stored_as_the_countrys_currency(migrated_engine, source_dir, sample_frame):
    blank = sample_frame.copy()
    blank["currency"] = blank["currency"].astype(object)
    blank.loc[blank["id"] == 1, "currency"] = None
    blank.to_parquet(source_dir / "datasets" / "price_pooled_training_dataset.parquet")

    load_all(migrated_engine, source_dir)

    with Session(migrated_engine) as session:
        assert session.scalar(select(Sample.currency).where(Sample.source_id == 1)) == "KRW"
        assert set(session.scalars(select(Sample.currency))) == {"KRW", "USD"}  # 'NaN' 같은 값이 없다


def test_reload_picks_up_changed_source_rows(migrated_engine, source_dir, sample_frame):
    load_all(migrated_engine, source_dir)

    changed = sample_frame.copy()
    changed.loc[changed["id"] == 1, "price"] = 1.0e11
    changed.to_parquet(source_dir / "datasets" / "price_pooled_training_dataset.parquet")

    loan_file = source_dir / "reits_info" / "liabilities" / "debt" / "가리츠_secured_loan.json"
    payload = json.loads(loan_file.read_text(encoding="utf-8"))
    payload["loans"] = payload["loans"][:1]  # 대출 2건 중 1건이 사라진다
    loan_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    load_all(migrated_engine, source_dir)

    with Session(migrated_engine) as session:
        assert float(session.scalar(select(Sample.price).where(Sample.source_id == 1))) == 1.0e11
        assert count(session, Sample) == 3
        assert count(session, Debt, Debt.instrument == "loan") == 1


def test_reload_keeps_debt_rows_that_did_not_come_from_the_import(migrated_engine, source_dir):
    load_all(migrated_engine, source_dir)
    with Session(migrated_engine) as session, session.begin():
        reit_id = session.scalar(select(Reit.id).where(Reit.name == "가리츠"))
        session.add(Debt(reit_id=reit_id, instrument="loan", snapshot_as_of=pd.Timestamp("2026-09-30").date()))

    load_all(migrated_engine, source_dir)

    with Session(migrated_engine) as session:
        assert count(session, Debt) == 5  # 적재분 4건 + 수동으로 넣은 1건
        assert count(session, Debt, Debt.import_source.is_(None)) == 1

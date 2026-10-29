import json
from datetime import date
from decimal import Decimal

import pytest

from app.ingest.debts import debt_rows, normalize_rate_type


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("고정", "fixed"),
        ("fixed", "fixed"),
        ("12개월 금융채(고정)", "fixed"),
        ("변동", "floating"),
        ("CD금리(변동)", "floating"),
        ("floating", "floating"),
        ("floating (CD 91일물 + 1.7%)", "floating"),
        ("할인", "discount"),
        (None, None),
        ("", None),
        ("기타", None),
    ],
)
def test_rate_type_normalization(raw, expected):
    assert normalize_rate_type(raw) == expected


def test_loan_file_is_mapped_to_debt_columns(source_dir):
    path = source_dir / "reits_info" / "liabilities" / "debt" / "가리츠_secured_loan.json"
    reit, rows = debt_rows(path)

    assert reit == "가리츠"
    assert len(rows) == 2
    first = rows[0]
    assert first["instrument"] == "loan"
    assert first["lender"] == "A은행"
    assert first["amount_million_krw"] == Decimal("50000.0")
    assert first["rate_pct"] == Decimal("5.2")
    assert first["spread_pct"] == Decimal("2.4")
    assert first["all_in_rate_pct"] is None
    assert first["rate_type"] == "floating" and first["rate_type_raw"] == "CD금리(변동)"
    assert first["drawdown_date"] == date(2025, 4, 1)
    assert first["maturity_date"] == date(2027, 4, 1)
    assert first["snapshot_as_of"] == date(2026, 6, 30)
    assert first["source_pages"] == {"loans": "10:20"}
    assert first["import_source"] == "milleans:가리츠_secured_loan.json"
    assert rows[1]["rate_type"] == "fixed"


def test_bond_files_tell_secured_from_unsecured(source_dir):
    debt_dir = source_dir / "reits_info" / "liabilities" / "debt"

    _, secured = debt_rows(debt_dir / "가리츠_secured_bond.json")
    _, unsecured = debt_rows(debt_dir / "가리츠_unsecured_bond.json")

    assert secured[0]["instrument"] == "secured_bond"
    assert unsecured[0]["instrument"] == "unsecured_bond"  # 이름이 secured_bond로 끝나는 검사에 걸리면 안 된다
    assert secured[0]["lender"] == "C증권"  # lender_or_arranger
    assert secured[0]["bond_type"] == "담보부사채"
    assert secured[0]["drawdown_date"] == date(2024, 6, 10)  # 사채의 issue_date
    assert secured[0]["matched_assets"] == []
    assert secured[0]["source_pages"] is None
    assert unsecured[0]["rate_type"] == "discount"


def test_reit_without_debt_still_reports_its_name(source_dir):
    reit, rows = debt_rows(source_dir / "reits_info" / "liabilities" / "debt" / "나리츠_secured_loan.json")
    assert reit == "나리츠" and rows == []


def test_unknown_bond_file_name_is_rejected(tmp_path):
    path = tmp_path / "가리츠_convertible.json"
    path.write_text(json.dumps({"reit": "가리츠", "as_of": "2026-06-30", "bonds": [{"rate_pct": 1}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="종류"):
        debt_rows(path)

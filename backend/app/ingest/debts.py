"""리츠 차입 JSON -> reit, debt 테이블.

원본은 리츠마다 `<리츠>_secured_loan.json`, `<리츠>_secured_bond.json`, `<리츠>_unsecured_bond.json`
세 파일이고, 한 파일이 공시 스냅샷 하나(기준일 as_of)다. 대출은 loans, 사채는 bonds 목록에 있다.
담보 신탁 묶음(collateral_trust_groups)과 원화 환산 메모(original_currency_note)는 적재하지 않는다.

다시 적재하면 import_source가 "milleans:"로 시작하는 행을 모두 지우고 다시 넣는다.
"""
from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import Debt, Reit

IMPORT_PREFIX = "milleans:"


def normalize_rate_type(raw: Any) -> str | None:
    """공시에 적힌 금리 유형을 fixed, floating, discount 중 하나로 맞춘다. 알 수 없으면 None."""
    if not raw:
        return None
    text = str(raw).lower()
    if "변동" in text or "floating" in text:
        return "floating"
    if "고정" in text or "fixed" in text:
        return "fixed"
    if "할인" in text:
        return "discount"
    return None


def _decimal(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def _date(value: Any) -> dt.date | None:
    return None if not value else dt.date.fromisoformat(str(value))


def _instrument(path: Path, key: str) -> str:
    if key == "loans":
        return "loan"
    if path.stem.endswith("unsecured_bond"):  # "secured_bond"로 끝나는 검사보다 먼저
        return "unsecured_bond"
    if path.stem.endswith("secured_bond"):
        return "secured_bond"
    raise ValueError(f"사채 파일 이름에서 종류를 알 수 없습니다: {path.name}")


def debt_rows(path: Path) -> tuple[str, list[dict[str, Any]]]:
    """JSON 파일 하나 -> (리츠 이름, debt 열 이름으로 된 dict 목록). reit_id는 적재할 때 채운다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for key in ("loans", "bonds"):
        for item in data.get(key) or []:
            rows.append(
                {
                    "instrument": _instrument(path, key),
                    "lender": item.get("lender") or item.get("lender_or_arranger"),
                    "fund_or_trust_name": item.get("fund_or_trust_name"),
                    "bond_type": item.get("type"),
                    "amount_million_krw": _decimal(item.get("amount_million_krw")),
                    "amount_original": _decimal(item.get("amount_original")),
                    "original_currency": item.get("original_currency"),
                    "rate_pct": _decimal(item.get("rate_pct")),
                    "all_in_rate_pct": _decimal(item.get("all_in_rate_pct")),
                    "fee_pct": _decimal(item.get("fee_pct")),
                    "spread_pct": _decimal(item.get("spread_pct")),
                    "benchmark_index": item.get("benchmark_index"),
                    "benchmark_value_pct": _decimal(item.get("benchmark_value_pct")),
                    "benchmark_as_of": _date(item.get("benchmark_as_of")),
                    "rate_as_of": _date(item.get("rate_as_of")),
                    "rate_type": normalize_rate_type(item.get("rate_type")),
                    "rate_type_raw": item.get("rate_type"),
                    # 사채는 issue_date가 차입 시점이다.
                    "drawdown_date": _date(item.get("drawdown_date") or item.get("issue_date")),
                    "maturity_date": _date(item.get("maturity_date")),
                    "secured": item.get("secured"),
                    "collateral_type": item.get("collateral_type"),
                    "collateral_label_raw": item.get("collateral_label_raw"),
                    "consolidation_scope": item.get("consolidation_scope"),
                    "lookthrough_only": item.get("lookthrough_only"),
                    "matched_assets": item.get("matched_assets") or [],
                    "match_type": item.get("match_type"),
                    "match_evidence": item.get("match_evidence"),
                    "evidence": item.get("evidence"),
                    "remarks": item.get("remarks"),
                    "source_section": item.get("source_section"),
                    "snapshot_as_of": _date(data["as_of"]),
                    "fiscal_period": data.get("fiscal_period"),
                    "source_document": data.get("source_document"),
                    "source_pages": data.get("source_pages") or None,
                    "import_source": f"{IMPORT_PREFIX}{path.name}",
                }
            )
    return data["reit"], rows


def ensure_reits(session: Session, names: Iterable[str]) -> dict[str, int]:
    """이름으로 reit 행을 만들거나 찾아 {이름: id}를 돌려준다. 종목코드와 고유번호는 따로 채운다."""
    names = sorted(set(names))
    for name in names:
        session.execute(insert(Reit).values(name=name).on_conflict_do_nothing(index_elements=[Reit.name]))
    return dict(session.execute(select(Reit.name, Reit.id).where(Reit.name.in_(names))).all())


def load_debts(session: Session, directory: Path) -> list[dict[str, Any]]:
    parsed = [debt_rows(path) for path in sorted(directory.glob("*.json"))]
    reit_ids = ensure_reits(session, (name for name, _ in parsed))

    session.execute(delete(Debt).where(Debt.import_source.like(f"{IMPORT_PREFIX}%")))
    rows = [{**row, "reit_id": reit_ids[name]} for name, items in parsed for row in items]
    if rows:
        session.execute(insert(Debt), rows)
    return rows

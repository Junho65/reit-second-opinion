"""사람이 공시 원문에서 확인해 적은 지분 구조(data/*.json)를 DB에 넣고, 근거 줄이 원문에 있는지 다시 대조한다.

DART의 타법인 출자 현황 표는 리츠 바로 아래 한 단계만 보여 준다. 펀드 아래의 펀드나 자산, 재간접 펀드를 거치는 지분은 사업보고서 주석과
투자설명서를 읽어 적어야 하고, 적은 값마다 원문에서 그대로 가져온 근거 줄을 붙인다(`verify`가 그 줄을 원문에서 다시 찾는다).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import OwnershipEntity, Reit
from app.ownership import repo
from app.ownership.names import entity_key
from app.sources import opendart
from app.sources.http import Fetch, fetch

DATA_DIR = Path(__file__).parent / "data"


@dataclass
class CuratedResult:
    reit: str
    entities: int = 0
    edges: int = 0
    removed: int = 0


def data_files() -> list[Path]:
    return sorted(DATA_DIR.glob("*.json"))


def _percent(value: Any) -> Decimal:
    """share_pct는 숫자 하나이거나, 종류별 지분을 더해야 하는 숫자 목록이다. 부동소수점 오차 없이 비율로 바꾼다."""
    parts = value if isinstance(value, list) else [value]
    return sum((Decimal(str(p)) for p in parts), Decimal(0)) / Decimal(100)


def _won(thousand: int | None) -> int | None:
    return None if thousand is None else int(thousand) * 1000


def load_file(session: Session, path: Path) -> CuratedResult:
    data = json.loads(path.read_text(encoding="utf-8"))
    reit = session.scalar(select(Reit).where(Reit.name == data["reit"]))
    if reit is None:
        raise ValueError(f"리츠 {data['reit']}이(가) reit 표에 없다")
    root = repo.reit_entity(session, reit)
    sources = data["sources"]

    entities: dict[str, OwnershipEntity] = {"@reit": root}
    for item in data["entities"]:
        financials = item.get("financials") or {}
        fields: dict[str, Any] = dict(
            label=item.get("label"),
            debt_match=item.get("debt_match", []),
            debt_reit_id=reit.id if item.get("debt_match") else None,
            total_assets_krw=_won(financials.get("total_assets_thousand_krw")),
            liabilities_krw=_won(financials.get("liabilities_thousand_krw")),
            financials_as_of=date.fromisoformat(financials["as_of"]) if financials.get("as_of") else None,
            financials_evidence=financials.get("evidence"),
            rcept_no=sources[item["source"]]["rcept_no"] if item.get("source") else None,
            note=item.get("note"),
        )
        entities[item["id"]] = repo.upsert_entity(session, key=entity_key(item["name"]), name=item["name"], kind=item["kind"], origin="curated", **fields)

    # 이 파일이 다루는 점들 주변의 예전 curated 연결 가운데 파일에서 빠진 것은 지운다.
    keep: set[tuple[int, int]] = set()
    result = CuratedResult(reit=reit.name, entities=len(data["entities"]))
    for item in data["edges"]:
        owner, owned = entities[item["owner"]], entities[item["owned"]]
        source = sources[item["source"]]
        edge = repo.upsert_edge(
            session,
            owner,
            owned,
            share=_percent(item["share_pct"]),
            basis=item["basis"],
            origin="curated",
            as_of=date.fromisoformat(item["as_of"]) if item.get("as_of") else None,
            rcept_no=source["rcept_no"],
            evidence="\n".join(item.get("evidence", [])) or None,
            note=item.get("note"),
        )
        keep.add((owner.id, owned.id))
        result.edges += 1 if edge is not None else 0
    result.removed = repo.delete_edges_around(session, [e.id for e in entities.values()], origin="curated", keep=keep)
    return result


def load_all(session: Session) -> list[CuratedResult]:
    return [load_file(session, path) for path in data_files()]


# --- 원문 대조 --------------------------------------------------------------------------------------------------


def normalized_text(lines: list[str]) -> str:
    """공시 줄 목록을 표의 칸 구분을 '|' 하나로 맞춘 한 덩어리 글로 바꾼다. 근거 줄은 이 글에서 그대로 찾는다."""
    parts = []
    for line in lines:
        text = line.replace(" | ", "|").strip(" |")
        if text:
            parts.append(text)
    return "|".join(parts)


def evidence_items(data: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(설명, 공시 접수번호, 근거 줄) 목록."""
    out = []
    for item in data["entities"]:
        financials = item.get("financials")
        if financials and financials.get("evidence"):
            out.append((f"점 {item['id']} 재무", data["sources"][item["source"]]["rcept_no"], financials["evidence"]))
    for item in data["edges"]:
        for line in item.get("evidence", []):
            out.append((f"연결 {item['owner']}→{item['owned']}", data["sources"][item["source"]]["rcept_no"], line))
    return out


def verify_file(path: Path, *, key: str | None = None, fetcher: Fetch = fetch) -> list[str]:
    """근거 줄 가운데 공시 원문에서 찾지 못한 것의 설명. 비어 있으면 모두 원문에 있다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    texts: dict[str, str] = {}
    problems = []
    for what, rcept_no, line in evidence_items(data):
        if rcept_no not in texts:
            texts[rcept_no] = normalized_text(opendart.document_lines(rcept_no, key=key, fetcher=fetcher))
        if line not in texts[rcept_no]:
            problems.append(f"{what}: 공시 {rcept_no}에서 찾지 못함: {line}")
    return problems

"""OpenDART에서 리츠의 주주(최대주주 현황)와 출자처(타법인 출자 현황)를 받아 ownership_entity, ownership_edge에 쌓는다.

두 표 모두 사업보고서(정기보고서) 안의 표다. 결산기가 6개월인 리츠는 해마다 보고서가 둘이라, 가장 최근 결산일의 행만 쓴다.
최대주주 현황은 최대주주와 특수관계인만 보여 주므로 주주 전체가 아니다. 타법인 출자 현황은 리츠 바로 아래 한 단계(자리츠 등)까지다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import OwnershipEntity, Reit
from app.ownership import repo
from app.ownership.names import clean_name, display_label, entity_key, kind_of
from app.sources import opendart
from app.sources.http import Fetch, SourceError, fetch, fetch_json

HOLDERS = "hyslrSttus"
INVESTEES = "otrCprInvstmntSttus"
_TOTALS = {"계", "합계", "소계", "-", ""}


@dataclass(frozen=True)
class Stake:
    name: str
    share: Decimal  # 비율(0.1581 = 15.81%)
    stlm_dt: date
    rcept_no: str
    note: str | None = None


@dataclass
class CollectResult:
    reit: str
    holders: int = 0
    investees: int = 0
    removed: int = 0
    skipped: int = 0
    error: str | None = None
    rcept_nos: set[str] = field(default_factory=set)


def _percent(text: str | None) -> Decimal | None:
    text = (text or "").replace(",", "").replace("%", "").strip()
    if text in ("", "-"):
        return None
    try:
        return Decimal(text) / Decimal(100)
    except InvalidOperation:
        return None


def _readable_share(text: str | None) -> Decimal | None:
    """0 이상 100% 이하의 비율. 비어 있거나 읽지 못하거나 범위를 벗어나면 None."""
    share = _percent(text)
    return share if share is not None and 0 <= share <= 1 else None


def _latest(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """가장 최근 결산일의 행만."""
    dated = [r for r in rows if r.get("stlm_dt")]
    if not dated:
        return []
    newest = max(r["stlm_dt"] for r in dated)
    return [r for r in dated if r["stlm_dt"] == newest]


def holder_stakes(rows: Sequence[dict[str, Any]]) -> tuple[list[Stake], int]:
    """최대주주 현황 표에서 (주주별 기말 지분, 읽지 못해 건너뛴 행 수). 보통주 행이 있으면 그것을 쓴다."""
    chosen: dict[str, tuple[bool, Stake]] = {}
    skipped = 0
    for row in _latest(rows):
        name = clean_name(row.get("nm", ""))
        if name in _TOTALS or row.get("stock_knd", "-") in ("-", ""):
            continue
        share = _readable_share(row.get("trmend_posesn_stock_qota_rt"))
        if share is None:
            skipped += 1
            continue
        if share == 0:  # 임원 등 0.00%는 주주로 보여 줄 값이 없다
            continue
        common = "보통" in row.get("stock_knd", "")
        stake = Stake(name, share, date.fromisoformat(row["stlm_dt"]), row["rcept_no"], clean_name(row.get("relate", "")) or None)
        if name not in chosen or (common and not chosen[name][0]):
            chosen[name] = (common, stake)
    return [s for _, s in chosen.values()], skipped


def investee_stakes(rows: Sequence[dict[str, Any]]) -> tuple[list[Stake], int]:
    """타법인 출자 현황 표에서 (출자처별 기말 지분, 읽지 못해 건너뛴 행 수)."""
    out: dict[str, Stake] = {}
    skipped = 0
    for row in _latest(rows):
        name = clean_name(row.get("inv_prm", ""))
        if name in _TOTALS:
            continue
        share = _readable_share(row.get("trmend_blce_qota_rt"))
        if share is None:
            skipped += 1
            continue
        if share == 0:
            continue
        out[name] = Stake(name, share, date.fromisoformat(row["stlm_dt"]), row["rcept_no"], clean_name(row.get("invstmnt_purps", "")) or None)
    return list(out.values()), skipped


def fetch_table(corp_code: str, endpoint: str, years: Sequence[int], *, key: str | None, fetcher: Fetch) -> list[dict[str, Any]]:
    """가장 최근 사업연도부터 내려가며 처음으로 자료가 있는 해의 표."""
    for year in years:
        body = fetch_json(
            fetcher,
            f"{opendart.BASE}/{endpoint}.json",
            {"crtfc_key": key or opendart.get_key("OPENDART_API_KEY"), "corp_code": corp_code, "bsns_year": year, "reprt_code": opendart.ANNUAL_REPORT},
        )
        status = body.get("status")
        if status == opendart.NO_DATA:
            continue
        if status != opendart.OK:
            raise SourceError(f"OpenDART 오류 {status}: {body.get('message', '')}")
        if body.get("list"):
            return body["list"]
    return []


def collect_reit(session: Session, reit: Reit, *, years: Sequence[int], key: str | None = None, fetcher: Fetch = fetch) -> CollectResult:
    result = CollectResult(reit=reit.name)
    holders, skipped_h = holder_stakes(fetch_table(reit.corp_code, HOLDERS, years, key=key, fetcher=fetcher))
    investees, skipped_i = investee_stakes(fetch_table(reit.corp_code, INVESTEES, years, key=key, fetcher=fetcher))
    result.skipped = skipped_h + skipped_i

    root = repo.reit_entity(session, reit)
    keep: set[tuple[int, int]] = set()
    for stake in holders:
        owner = repo.upsert_entity(session, key=entity_key(stake.name), name=stake.name, kind="holder", origin="dart", label=display_label(stake.name))
        edge = repo.upsert_edge(session, owner, root, share=stake.share, basis="shares", origin="dart", as_of=stake.stlm_dt, rcept_no=stake.rcept_no, note=stake.note)
        keep.add((owner.id, root.id))
        result.holders += 1 if edge is not None else 0
        result.rcept_nos.add(stake.rcept_no)
    for stake in investees:
        owned = repo.upsert_entity(
            session, key=entity_key(stake.name), name=stake.name, kind=kind_of(stake.name), origin="dart", label=display_label(stake.name), rcept_no=stake.rcept_no
        )
        edge = repo.upsert_edge(session, root, owned, share=stake.share, basis="shares", origin="dart", as_of=stake.stlm_dt, rcept_no=stake.rcept_no, note=stake.note)
        keep.add((root.id, owned.id))
        result.investees += 1 if edge is not None else 0
        result.rcept_nos.add(stake.rcept_no)
    # 이번 표에 더는 나오지 않는 이 리츠의 DART 연결(지분을 팔았거나 최대주주가 바뀜)은 지운다.
    result.removed = repo.delete_edges_around(session, [root.id], origin="dart", keep=keep)
    return result


def collect(
    session: Session,
    *,
    reit_names: Sequence[str] | None = None,
    key: str | None = None,
    fetcher: Fetch = fetch,
    today: date | None = None,
    pause: float = 0.1,
) -> list[CollectResult]:
    """고유번호가 있는 리츠(또는 reit_names)의 주주와 출자처를 받아 쌓는다. 한 리츠가 실패해도 나머지는 계속한다."""
    today = today or date.today()
    years = (today.year, today.year - 1)
    query = select(Reit).where(Reit.corp_code.is_not(None)).order_by(Reit.id)
    if reit_names:
        query = query.where(Reit.name.in_(list(reit_names)))
    results = []
    for reit in session.scalars(query).all():
        try:
            with session.begin_nested():
                results.append(collect_reit(session, reit, years=years, key=key, fetcher=fetcher))
        except SourceError as exc:
            results.append(CollectResult(reit=reit.name, error=str(exc)))
        time.sleep(pause)
    return results

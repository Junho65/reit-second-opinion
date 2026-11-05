"""OpenDART: 종목코드 -> 고유번호, 주당 현금배당금."""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import date

from app.config import get_key
from app.sources.http import Fetch, SourceError, fetch, fetch_json

BASE = "https://opendart.fss.or.kr/api"
OK = "000"
NO_DATA = "013"
ANNUAL_REPORT = "11011"  # 사업보고서. 결산기가 6개월인 리츠는 기마다 한 번씩 낸다


def corp_codes(*, key: str | None = None, fetcher: Fetch = fetch) -> dict[str, str]:
    """상장사의 종목코드 -> 고유번호(8자리)."""
    raw = fetcher(f"{BASE}/corpCode.xml", {"crtfc_key": key or get_key("OPENDART_API_KEY")})
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
        root = ET.fromstring(archive.read(archive.namelist()[0]))
    except (zipfile.BadZipFile, ET.ParseError, IndexError):
        raise SourceError("OpenDART 고유번호 파일을 읽지 못했다(키 오류일 수 있다)") from None
    codes = {}
    for item in root.iter("list"):
        stock = (item.findtext("stock_code") or "").strip()
        corp = (item.findtext("corp_code") or "").strip()
        if stock and corp:
            codes[stock] = corp
    return codes


def alot_matter(corp_code: str, year: int, *, key: str | None = None, fetcher: Fetch = fetch) -> list[dict]:
    """"배당에 관한 사항"의 행들. 공시가 없으면 빈 목록."""
    body = fetch_json(
        fetcher,
        f"{BASE}/alotMatter.json",
        {
            "crtfc_key": key or get_key("OPENDART_API_KEY"),
            "corp_code": corp_code,
            "bsns_year": year,
            "reprt_code": ANNUAL_REPORT,
        },
    )
    status = body.get("status")
    if status == NO_DATA:
        return []
    if status != OK:
        raise SourceError(f"OpenDART 오류 {status}: {body.get('message', '')}")
    return body.get("list", [])


def _number(text: str | None) -> float | None:
    text = (text or "").replace(",", "").strip()
    return float(text) if re.fullmatch(r"-?\d+(\.\d+)?", text) else None


def dividends_per_share(rows: list[dict]) -> dict[date, float | None]:
    """결산일 -> 보통주 1주당 현금배당금(원). 배당이 없거나 비어 있으면 None.

    보통주 행을 먼저 보고, 주식 종류가 '-'로만 적힌 리츠는 그 행을 쓴다. 우선주와 종류주 행은 쓰지 않는다.
    """
    best: dict[date, tuple[int, float | None]] = {}
    for row in rows:
        if not row.get("se", "").startswith("주당 현금배당금"):
            continue
        kind = row.get("stock_knd", "")
        if "우선" in kind or "종류" in kind:
            continue
        rank = 0 if "보통" in kind else 1
        try:
            day = date.fromisoformat(row["stlm_dt"])
        except (KeyError, ValueError):
            continue
        value = _number(row.get("thstrm"))
        current = best.get(day)
        # 같은 결산일에 보통주 행이 있으면 그 행을 따르고(값이 비어 있어도), 없을 때만 '-' 행을 본다.
        if current is None or rank < current[0] or (rank == current[0] and current[1] is None and value is not None):
            best[day] = (rank, value)
    return {day: value for day, (_, value) in best.items()}


@dataclass(frozen=True)
class DividendInfo:
    period_end: date
    dps: float | None  # 최근 1회 배당. 그 기에 배당이 없거나 미정이면 None
    periods_per_year: int | None
    history: dict[date, float | None]


def periods_between(newer: date, older: date) -> int:
    months = (newer.year - older.year) * 12 + newer.month - older.month
    return 4 if months <= 4 else 2 if months <= 8 else 1


def latest_dividend(
    corp_code: str, this_year: int, *, key: str | None = None, fetcher: Fetch = fetch
) -> DividendInfo | None:
    """가장 최근 결산 기의 주당 배당과 연간 배당 횟수. 결산일 두 개로 주기를 추정하므로 필요하면 전전해까지 본다."""
    history: dict[date, float | None] = {}
    for year in (this_year, this_year - 1, this_year - 2):
        history.update(dividends_per_share(alot_matter(corp_code, year, key=key, fetcher=fetcher)))
        if len(history) >= 2:
            break
    if not history:
        return None
    days = sorted(history, reverse=True)
    periods = periods_between(days[0], days[1]) if len(days) >= 2 else None
    return DividendInfo(period_end=days[0], dps=history[days[0]], periods_per_year=periods, history=history)

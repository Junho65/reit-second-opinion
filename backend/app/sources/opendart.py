"""OpenDART: 종목코드 -> 고유번호, 주당 현금배당금."""
from __future__ import annotations

import html
import io
import json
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


def list_filings(
    corp_code: str, begin: date, end: date, *, key: str | None = None, fetcher: Fetch = fetch
) -> list[dict]:
    """begin~end에 접수된 공시 전부(정기, 주요사항, 거래소 공시 포함). 접수번호(rcept_no), 보고서명(report_nm), 접수일(rcept_dt) 등."""
    key = key or get_key("OPENDART_API_KEY")
    rows: list[dict] = []
    page = 1
    while True:
        body = fetch_json(
            fetcher,
            f"{BASE}/list.json",
            {
                "crtfc_key": key,
                "corp_code": corp_code,
                "bgn_de": f"{begin:%Y%m%d}",
                "end_de": f"{end:%Y%m%d}",
                "page_no": page,
                "page_count": 100,
            },
        )
        status = body.get("status")
        if status == NO_DATA:
            break
        if status != OK:
            raise SourceError(f"OpenDART 오류 {status}: {body.get('message', '')}")
        rows.extend(body.get("list", []))
        if page >= int(body.get("total_page", 1)):
            break
        page += 1
    return rows


_FORM_TITLE = re.compile(r".+/.+/\(\d{4}\.\d{2}\.\d{2}\)")


def _archive(rcept_no: str, key: str | None, fetcher: Fetch) -> zipfile.ZipFile:
    raw = fetcher(f"{BASE}/document.xml", {"crtfc_key": key or get_key("OPENDART_API_KEY"), "rcept_no": rcept_no})
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
        if not archive.namelist():
            raise IndexError
        return archive
    except (zipfile.BadZipFile, IndexError):
        try:
            message = json.loads(raw).get("message", "")
        except ValueError:
            message = ""
        raise SourceError(f"OpenDART 원문을 받지 못했다 {message}".strip()) from None


def _lines(body: bytes) -> list[str]:
    try:
        xml = body.decode("utf-8")
    except UnicodeDecodeError:
        # 2021년 이전 공시 일부는 머리에 utf-8이라 적혀 있어도 실제로는 cp949다. utf-8로 읽으면 한글이 모두 깨진다.
        xml = body.decode("cp949", "ignore")
    xml = re.sub(r"</(TD|TH|TE|TU)>", " | ", xml)
    xml = re.sub(r"</(TR|P|TITLE|SECTION-\d)>", "\n", xml)
    text = html.unescape(re.sub(r"<[^>]+>", "", xml))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    start = next((i for i, line in enumerate(lines) if _FORM_TITLE.match(line)), 0)
    return lines[start:]


def document_lines(rcept_no: str, *, key: str | None = None, fetcher: Fetch = fetch) -> list[str]:
    """공시 원문을 한 줄씩의 글로 바꾼다. 표의 칸은 ' | '로, 행과 문단은 줄바꿈으로 나눈다.

    표준 서식(거래소 공시)은 서식 머리의 스타일 문구가 앞에 붙어 있어 제목 줄(회사/서식명/(날짜)) 앞은 버린다.
    """
    archive = _archive(rcept_no, key, fetcher)
    return _lines(archive.read(archive.namelist()[0]))


def filing_lines(rcept_no: str, *, key: str | None = None, fetcher: Fetch = fetch) -> list[str]:
    """document_lines와 같되 zip 안의 모든 파일(본문, 첨부 감사보고서·연결감사보고서)을 차례로 잇는다.

    정기보고서의 차입금 주석은 본문이 아니라 첨부 감사보고서에만 있는 경우가 많다.
    """
    archive = _archive(rcept_no, key, fetcher)
    return [line for name in archive.namelist() for line in _lines(archive.read(name))]

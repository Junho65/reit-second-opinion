"""해외 기준금리: 미국 SOFR(뉴욕 연준), 유로 EURIBOR 3개월(유럽중앙은행), 영국 SONIA(영란은행). 외화 차입을 차환할 때의 기준금리로 쓴다.

세 곳 모두 키가 필요 없는 공개 자료다. SOFR와 SONIA는 영업일마다 값이 하나 있다. EURIBOR의 일별 값은 한 곳(EMMI)이 유료로 내고,
유럽중앙은행은 한 달 평균만 공개하므로 그 평균을 월말 날짜의 값으로 돌려준다(그 달이 끝나야 알 수 있는 값이라 날짜를 앞당기지 않는다).
"""
from __future__ import annotations

import calendar
import csv
import io
from datetime import date

from app.sources.http import Fetch, SourceError, fetch, fetch_json

NYFED_URL = "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"
ECB_URL = "https://data-api.ecb.europa.eu/service/data/FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"
BOE_URL = "https://www.bankofengland.co.uk/boeapps/database/_iadb-FromShowColumns.asp"
BOE_SERIES = "IUDSOIA"  # SONIA 일별
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")  # 로캘과 무관하게 영어 약어를 쓴다


def sofr(start: date, end: date, *, fetcher: Fetch = fetch) -> list[tuple[date, float]]:
    """start~end의 SOFR(%). 휴장일은 빠진다."""
    body = fetch_json(fetcher, NYFED_URL, {"startDate": start.isoformat(), "endDate": end.isoformat()})
    if not isinstance(body, dict) or "refRates" not in body:
        raise SourceError("markets.newyorkfed.org 응답 형식이 다르다")
    rows = []
    for item in body["refRates"]:
        value = item.get("percentRate")
        if value is not None and item.get("type", "SOFR") == "SOFR":
            rows.append((date.fromisoformat(item["effectiveDate"]), float(value)))
    return sorted(rows)


def euribor_3m(start: date, end: date, *, fetcher: Fetch = fetch) -> list[tuple[date, float]]:
    """start~end에 걸친 달의 EURIBOR 3개월 월평균(%). 날짜는 그 달의 마지막 날이다."""
    params = {"format": "csvdata", "detail": "dataonly", "startPeriod": f"{start:%Y-%m}", "endPeriod": f"{end:%Y-%m}"}
    try:
        raw = fetcher(ECB_URL, params)
    except SourceError as exc:
        if exc.status == 404:  # 이 기간에 값이 아직 없다
            return []
        raise
    text = raw.decode("utf-8-sig")
    if not text.strip():  # 값이 없는 기간은 빈 응답으로 온다
        return []
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "TIME_PERIOD" not in reader.fieldnames or "OBS_VALUE" not in reader.fieldnames:
        raise SourceError("data-api.ecb.europa.eu 응답 형식이 다르다")
    rows = []
    for record in reader:
        period, value = (record.get("TIME_PERIOD") or "").strip(), (record.get("OBS_VALUE") or "").strip()
        if value and len(period) == 7:
            year, month = int(period[:4]), int(period[5:7])
            rows.append((date(year, month, calendar.monthrange(year, month)[1]), float(value)))
    return sorted(rows)


def _boe_date(day: date) -> str:
    return f"{day.day:02d}/{MONTHS[day.month - 1]}/{day.year}"


def _parse_boe_date(text: str) -> date:
    day, month, year = text.split()
    return date(int(year), MONTHS.index(month) + 1, int(day))


def sonia(start: date, end: date, *, fetcher: Fetch = fetch) -> list[tuple[date, float]]:
    """start~end의 SONIA(%). 휴장일은 빠진다."""
    params = {
        "csv.x": "yes", "Datefrom": _boe_date(start), "Dateto": _boe_date(end), "SeriesCodes": BOE_SERIES,
        "CSVF": "TN", "UsingCodes": "Y", "VPD": "Y", "VFD": "N",
    }
    lines = fetcher(BOE_URL, params).decode("utf-8-sig").strip().splitlines()
    if not lines or lines[0].replace(" ", "") != f"DATE,{BOE_SERIES}":
        raise SourceError("www.bankofengland.co.uk 응답 형식이 다르다")
    rows = []
    for line in lines[1:]:
        day_text, _, value = line.partition(",")
        if value.strip():
            try:
                rows.append((_parse_boe_date(day_text.strip()), float(value)))
            except (ValueError, IndexError):
                raise SourceError("www.bankofengland.co.uk 응답의 날짜나 값을 읽지 못했다") from None
    return sorted(rows)

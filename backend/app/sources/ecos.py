"""한국은행 ECOS: 시장금리와 원화 환율(일별). 차환 금리의 기준금리와, 외화 차입 원금을 원화로 바꿀 환율로 쓴다."""
from __future__ import annotations

from datetime import date

from app.config import get_key
from app.sources.http import Fetch, SourceError, fetch, fetch_json

URL = "https://ecos.bok.or.kr/api/StatisticSearch"

# 우리 쪽 이름 -> (통계표 코드, 항목 코드). 817Y002는 "시장금리(일별)".
SERIES = {
    "CD_91D": ("817Y002", "010502000"),  # CD(91일)
    "KTB_3Y": ("817Y002", "010200000"),  # 국고채(3년)
    "KTB_5Y": ("817Y002", "010200001"),  # 국고채(5년)
}
# 731Y001은 "주요국 통화의 대원화환율(일별)". 값은 1단위당 원이다(매매기준율). 엔은 100엔 기준이라 차입이 있어도 아직 연결하지 않는다.
FX_TABLE = "731Y001"
FX_ITEMS = {"USD": "0000001", "EUR": "0000003", "GBP": "0000012"}
NO_DATA = "INFO-200"


def daily_rates(
    code: str, start: date, end: date, *, key: str | None = None, fetcher: Fetch = fetch
) -> list[tuple[date, float]]:
    """start~end의 일별 금리(%). 값이 없는 날은 빠진다."""
    stat, item = SERIES[code]
    return _daily(stat, item, start, end, key, fetcher)


def daily_fx(
    currency: str, start: date, end: date, *, key: str | None = None, fetcher: Fetch = fetch
) -> list[tuple[date, float]]:
    """start~end의 일별 환율(원, 1단위당). 값이 없는 날은 빠진다."""
    return _daily(FX_TABLE, FX_ITEMS[currency], start, end, key, fetcher)


def _daily(stat: str, item: str, start: date, end: date, key: str | None, fetcher: Fetch) -> list[tuple[date, float]]:
    key = key or get_key("ECOS_KEY")
    url = f"{URL}/{key}/json/kr/1/100000/{stat}/D/{start:%Y%m%d}/{end:%Y%m%d}/{item}"
    body = fetch_json(fetcher, url)
    if "StatisticSearch" not in body:
        result = body.get("RESULT", {})
        if result.get("CODE") == NO_DATA:
            return []
        raise SourceError(f"ECOS 오류 {result.get('CODE', '?')}: {result.get('MESSAGE', '')}")
    rows = []
    for row in body["StatisticSearch"].get("row", []):
        value = (row.get("DATA_VALUE") or "").strip()
        if value:
            day = row["TIME"]
            rows.append((date(int(day[:4]), int(day[4:6]), int(day[6:8])), float(value)))
    return rows

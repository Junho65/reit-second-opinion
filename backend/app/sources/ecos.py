"""한국은행 ECOS: 시장금리(일별). 차환 금리의 기준금리로 쓴다."""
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
NO_DATA = "INFO-200"


def daily_rates(
    code: str, start: date, end: date, *, key: str | None = None, fetcher: Fetch = fetch
) -> list[tuple[date, float]]:
    """start~end의 일별 금리(%). 값이 없는 날은 빠진다."""
    stat, item = SERIES[code]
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

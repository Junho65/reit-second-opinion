"""공공데이터포털 금융위원회 주식시세정보: 종가와 상장주식수."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from app.config import get_key
from app.sources.http import Fetch, SourceError, fetch, fetch_json

# 2026-12 기준 예전 주소(service/GetStockSecuritiesInfoService/getStockPriceInfo)는 "서비스 없음(12)"으로 막히고
# 같은 키로 V2 주소만 응답한다. 요청 변수와 응답 필드는 같다.
URL = "https://apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V2/getStockPriceInfo_V2"


@dataclass(frozen=True)
class Quote:
    as_of: date
    close: float
    listed_shares: int
    name: str


def _items(body: dict) -> list[dict]:
    items = body.get("items")
    if not isinstance(items, dict):  # 결과가 없으면 빈 문자열이 온다
        return []
    item = items.get("item", [])
    return [item] if isinstance(item, dict) else list(item)


def latest_quote(
    stock_code: str, today: date, *, key: str | None = None, fetcher: Fetch = fetch, lookback_days: int = 14
) -> Quote | None:
    """오늘 이전 lookback_days 안에서 가장 최근 거래일의 종가. 거래 자료가 없으면 None."""
    params = {
        "serviceKey": key or get_key("DATA_GO_KR_KEY"),
        "resultType": "json",
        "numOfRows": 60,
        "pageNo": 1,
        "likeSrtnCd": stock_code,
        "beginBasDt": f"{today - timedelta(days=lookback_days):%Y%m%d}",
        "endBasDt": f"{today:%Y%m%d}",
    }
    response = fetch_json(fetcher, URL, params).get("response", {})
    header = response.get("header", {})
    if header.get("resultCode") != "00":
        raise SourceError(f"주식시세 오류 {header.get('resultCode', '?')}: {header.get('resultMsg', '')}")
    rows = [row for row in _items(response.get("body", {})) if row.get("srtnCd") == stock_code]
    if not rows:
        return None
    row = max(rows, key=lambda r: r["basDt"])
    day = row["basDt"]
    return Quote(
        as_of=date(int(day[:4]), int(day[4:6]), int(day[6:8])),
        close=float(row["clpr"]),
        listed_shares=int(row["lstgStCnt"]),
        name=row.get("itmsNm", ""),
    )

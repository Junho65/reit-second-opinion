"""거래소 표준 서식 공시(부동산투자회사 금전배당 결정, 부동산 취득, 자금차입)에서 항목을 읽는다.

입력은 opendart.document_lines()가 만든 글 줄 목록이다. 서식은 번호가 붙은 항목 이름 줄 바로 다음 줄에 값이 오는 모양이라
정규식과 줄 위치만으로 읽는다(LLM 없이 같은 입력이면 같은 결과). 정정 공시는 정정 내용(전, 후) 뒤에 서식 본문이 다시 한 번
나오므로 서식 제목이 마지막으로 나온 곳부터 읽는다. 읽지 못하면 ParseError로 이유를 알린다(조용히 틀린 값을 내지 않는다).
자유 문장(차입 금리, 차입기관 등)은 읽지 않는다. 금리 문구는 원문 그대로 힌트로만 남긴다.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Sequence

DIVIDEND_TITLE = "부동산투자회사 금전배당 결정"
ACQUISITION_TITLE = "부동산투자회사 부동산 취득"
BORROWING_TITLE = "부동산투자회사 자금차입"

_NUMBER = re.compile(r"^-?[\d,]+(\.\d+)?$")
_DATE = re.compile(r"(\d{4})[-.](\d{1,2})[-.](\d{1,2})")
_HEADING = re.compile(r"^\d+\.\s")


class ParseError(ValueError):
    pass


def to_number(text: str | None) -> float | None:
    text = (text or "").strip()
    return float(text.replace(",", "")) if _NUMBER.match(text) else None


def to_date(text: str | None) -> date | None:
    match = _DATE.search(text or "")
    if not match:
        return None
    try:
        return date(*(int(g) for g in match.groups()))
    except ValueError:
        return None


def body(lines: Sequence[str], title: str) -> list[str]:
    """서식 제목 줄이 마지막으로 나온 다음부터. 제목이 없으면 전체."""
    index = None
    for i, line in enumerate(lines):
        if line.replace(" ", "") == title.replace(" ", ""):
            index = i
    return list(lines[index + 1 :]) if index is not None else list(lines)


def _find(rows: Sequence[str], pattern: str, start: int = 0) -> int | None:
    regex = re.compile(pattern)
    return next((i for i in range(start, len(rows)) if regex.search(rows[i])), None)


def _value_after(rows: Sequence[str], pattern: str, convert, *, window: int = 4):
    """pattern에 맞는 줄 다음 window줄 안에서 convert가 값을 돌려주는 첫 줄의 값."""
    at = _find(rows, pattern)
    if at is None:
        return None
    for line in rows[at + 1 : at + 1 + window]:
        value = convert(line)
        if value is not None:
            return value
    return None


def _section(rows: Sequence[str], heading: str) -> list[str]:
    """번호 붙은 항목 제목 줄(정규식) 다음부터 다음 번호 항목 전까지."""
    at = _find(rows, heading)
    if at is None:
        return []
    out = []
    for line in rows[at + 1 :]:
        if _HEADING.match(line):
            break
        out.append(line)
    return out


def _periods_from(text: str) -> int | None:
    match = re.search(r"연\s*(\d)\s*회", text)
    if match and match.group(1) in "124":
        return int(match.group(1))
    if re.search(r"분기\s*(결산|배당)", text):
        return 4
    if re.search(r"반기\s*(결산|배당)", text):
        return 2
    return None


def parse_dividend_decision(lines: Sequence[str]) -> dict[str, Any]:
    rows = body(lines, DIVIDEND_TITLE)
    at = _find(rows, r"1주당\s*배당금")
    if at is None:
        raise ParseError("1주당 배당금 항목을 찾지 못했다")
    common = None
    found = False
    for j in range(at + 1, min(at + 14, len(rows))):
        if _HEADING.match(rows[j]) and j > at + 1:
            break
        if "보통" in rows[j]:
            found = True
            common = to_number(rows[j + 1]) if j + 1 < len(rows) else None
            break
    if not found:  # 주식 종류 구분이 없는 서식
        common = next((n for n in (to_number(r) for r in rows[at + 1 : at + 4]) if n is not None), None)
        found = common is not None or any(r.strip() == "-" for r in rows[at + 1 : at + 3])
    if not found:
        raise ParseError("보통주 배당금을 찾지 못했다")

    record_date = _value_after(rows, r"배당기준일", to_date)
    if record_date is None:
        raise ParseError("배당기준일을 찾지 못했다")

    yield_pct = None
    y = _find(rows, r"시가배당률")
    if y is not None:
        for k in range(y + 1, min(y + 6, len(rows))):
            if "보통" in rows[k]:
                yield_pct = to_number(rows[k + 1]) if k + 1 < len(rows) else None
                break
    return {
        "form": "dividend_decision",
        "dps_common": common,
        "record_date": record_date.isoformat(),
        "decided_date": (lambda d: d.isoformat() if d else None)(_value_after(rows, r"이사회결의일", to_date)),
        "total_krw": _value_after(rows, r"배당금총액", to_number),
        "yield_pct": yield_pct,
        "periods_per_year": _periods_from("\n".join(rows)),
    }


_ADDRESS = re.compile(r"특별시|광역시|특별자치|[가-힣]+(?:시|군|구|읍|면)\s|[가-힣]+(?:동|로|길|가)\s*\d")


def looks_like_address(text: str) -> bool:
    return bool(re.search(r"\d", text) and _ADDRESS.search(text))


def split_asset(item: str) -> dict[str, str | None]:
    """'물건명(주소)' 한 줄에서 이름과 주소를 나눈다. 공시마다 괄호 안이 주소일 때도, 별칭일 때도, 앞이 주소일 때도 있다.

    앞부분이 주소면(물건명 없이 주소만 적은 공시) 줄 전체를 이름으로 쓰고, 괄호 안이 주소가 아니면(별칭) 주소를 비운다.
    """
    match = re.match(r"^(?P<head>.*?)\s*\((?P<extra>[^()]*)\)\s*(?P<rest>.*)$", item)
    head, extra = (match["head"].strip(), match["extra"].strip()) if match else (item.strip(), None)
    if looks_like_address(head):
        return {"name": item.strip(), "address": head}
    if extra and looks_like_address(extra):
        return {"name": head, "address": extra}
    return {"name": head, "address": None}


def parse_acquisition(lines: Sequence[str]) -> dict[str, Any]:
    rows = body(lines, ACQUISITION_TITLE)
    items = _section(rows, r"^\d+\.\s*취득물건\s*$")
    if not items:
        raise ParseError("취득물건 항목을 찾지 못했다")
    assets = [split_asset(item) for item in items]

    scale = "\n".join(_section(rows, r"^\d+\.\s*취득물건\s*규모"))
    land = re.search(r"대지면적\s*[:：]?\s*([\d,\.]+)\s*㎡", scale)
    floor = re.search(r"(?:연면적|건물면적)\s*[:：]?\s*([\d,\.]+)\s*㎡", scale)
    usage = re.search(r"용도\s*[:：]\s*([^\n,]+?)\s*$", scale, flags=re.M)
    price = _value_after(rows, r"취득가액\(백만원\)", to_number)
    if price is None:
        raise ParseError("취득가액을 찾지 못했다")
    planned = _value_after(rows, r"취득예정일자", to_date)
    decided = _value_after(rows, r"이사회결의일", to_date)
    return {
        "form": "acquisition",
        "assets": assets,
        "multiple": len(assets) > 1,  # 한 공시에 여러 물건이면 취득가액을 물건별로 나눌 수 없다
        "price_million_krw": price,
        "land_area_m2": to_number(land.group(1)) if land else None,
        "floor_area_m2": to_number(floor.group(1)) if floor else None,
        "usage": usage.group(1).strip() if usage else None,
        "planned_date": planned.isoformat() if planned else None,
        "decided_date": decided.isoformat() if decided else None,
    }


def parse_borrowing(lines: Sequence[str]) -> dict[str, Any]:
    """차입금액, 차입일, 상환일, 목적. 금리와 차입기관은 자유 문장이라 읽지 않고 금리·기간 문구만 원문 그대로 남긴다."""
    corrected = any(line.startswith("정정신고") for line in lines[:8])
    rows = body(lines, BORROWING_TITLE)
    amount = _value_after(rows, r"^차입금액\(원\)", to_number)
    if amount is None:
        raise ParseError("차입금액을 찾지 못했다")
    drawdown = _value_after(rows, r"^차입일$", to_date, window=2)
    if _find(rows, r"^상환일$") is None:
        raise ParseError("상환일 항목이 없다")
    # 차입일·상환일을 '-'로 비워 두고 기타 사항에만 기간을 쓰는 공시가 있어, 값이 없으면 None으로 둔다.
    maturity = _value_after(rows, r"^상환일$", to_date, window=2)
    purpose_at = _find(rows, r"자금차입목적")
    purpose = rows[purpose_at + 1] if purpose_at is not None and purpose_at + 1 < len(rows) else None

    rate_hint = term_hint = None
    notes_at = _find(rows, r"기타\s*투자판단")
    if notes_at is not None:
        notes = "\n".join(rows[notes_at:])
        match = re.search(r"(?:발행금리|차입이자율|이자율|금리)[^\n]{0,70}", notes)
        rate_hint = match.group(0).strip() if match else None
        match = re.search(r"(?:대출기간|차입기간|발행기간)\s*:[^\n]{0,50}", notes)
        term_hint = match.group(0).strip() if match else None
    return {
        "form": "borrowing",
        "amount_krw": amount,
        "drawdown_date": drawdown.isoformat() if drawdown else None,
        "maturity_date": maturity.isoformat() if maturity else None,
        "purpose": purpose,
        "rate_hint": rate_hint,
        "term_hint": term_hint,
        "correction": corrected,
    }

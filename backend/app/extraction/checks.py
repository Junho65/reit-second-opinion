"""모델이 읽어 낸 값을 원문과 맞춰 본다. LLM을 다시 부르지 않고 글자와 숫자만 비교한다.

세 가지를 확인한다.
1. 근거 문장이 원문에 글자 그대로 있는가(공백과 전각 문자 차이는 무시).
2. 값(금액, 금리, 가산금리, 날짜, 기간)의 숫자가 근거 문장 안에 있는가.
3. 값마다 근거가 붙어 있는가, 금리 종류와 금리 값이 서로 맞는가.
오류(error)가 하나라도 있으면 ok가 false가 되어 사람이 먼저 봐야 한다. 경고(warn)는 알려 주기만 한다.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Any

from app.extraction.schema import Extraction, Tranche

_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def normalize(text: str) -> str:
    """전각/호환 문자를 맞추고(㈜ -> (주)) 모든 공백을 없앤다. 줄바꿈 위치가 달라도 같은 글로 본다."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def numbers(text: str) -> list[float]:
    return [float(token.replace(",", "")) for token in _NUMBER.findall(unicodedata.normalize("NFKC", text))]


def _has(values: list[float], target: float, tol: float = 1e-6) -> bool:
    return any(abs(v - target) <= tol * max(1.0, abs(target)) for v in values)


def _issue(level: str, tranche: int | None, field: str, message: str) -> dict[str, Any]:
    return {"level": level, "tranche": tranche, "field": field, "message": message}


# 값 -> 그 값을 뒷받침해야 하는 근거 이름
_VALUE_EVIDENCE = (
    ("amount_krw", "amount"),
    ("drawdown_date", "drawdown_date"),
    ("maturity_date", "maturity_date"),
    ("term_months", "term"),
    ("fixed_rate_pct", "fixed_rate"),
    ("benchmark", "benchmark"),
    ("spread_pct", "spread"),
    ("collateral", "collateral"),
    ("replaces", "replaces"),
)


def _quote_supports(field: str, tranche: Tranche, quote_numbers: list[float]) -> str | None:
    """근거 문장 숫자가 값과 맞으면 None, 안 맞으면 이유."""
    if field == "amount" and tranche.amount_krw is not None:
        # 원, 만원, 백만원, 억원, 조원으로 쓴 숫자 어느 것이든 맞으면 된다
        if not any(_has(quote_numbers, tranche.amount_krw / unit) for unit in (1, 1e4, 1e6, 1e8, 1e12)):
            return f"금액 {tranche.amount_krw:,}원에 해당하는 숫자가 근거 문장에 없다"
    elif field == "fixed_rate" and tranche.fixed_rate_pct is not None:
        if not _has(quote_numbers, tranche.fixed_rate_pct):
            return f"고정금리 {tranche.fixed_rate_pct}%가 근거 문장에 없다"
    elif field == "spread" and tranche.spread_pct is not None:
        # 0.9%p로 쓰거나 90bp로 쓸 수 있다
        if not (_has(quote_numbers, tranche.spread_pct) or _has(quote_numbers, tranche.spread_pct * 100)):
            return f"가산금리 {tranche.spread_pct}%p가 근거 문장에 없다"
    elif field in ("drawdown_date", "maturity_date"):
        value = getattr(tranche, field)
        if value is not None:
            try:
                day = date.fromisoformat(value)
            except ValueError:
                return f"날짜 형식이 올바르지 않다({value})"
            has_year = _has(quote_numbers, day.year) or _has(quote_numbers, day.year % 100)
            if not (has_year and _has(quote_numbers, day.month) and _has(quote_numbers, day.day)):
                return f"날짜 {value}의 연, 월, 일이 근거 문장에 없다"
    elif field == "term" and tranche.term_months is not None:
        months = tranche.term_months
        if not (_has(quote_numbers, months) or (months % 12 == 0 and _has(quote_numbers, months // 12))):
            return f"기간 {months}개월에 해당하는 숫자가 근거 문장에 없다"
    return None


def check_tranche(index: int, tranche: Tranche, source: str) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    by_field: dict[str, list[str]] = {}
    for evidence in tranche.evidence:
        by_field.setdefault(evidence.field, []).append(evidence.quote)
        if normalize(evidence.quote) not in source:
            issues.append(_issue("error", index, evidence.field, f"근거 문장을 원문에서 찾지 못했다: {evidence.quote[:60]}"))

    # 값이 있으면 근거가 있어야 하고, 근거 문장의 숫자가 값과 맞아야 한다
    required = [name for attr, name in _VALUE_EVIDENCE if getattr(tranche, attr) is not None]
    required.append("rate_type")
    if tranche.lenders:
        required.append("lender")
    for name in required:
        if name not in by_field:
            issues.append(_issue("error", index, name, "값은 있는데 근거 문장이 없다"))
    for name, quotes in by_field.items():
        quote_numbers = [n for quote in quotes for n in numbers(quote)]
        reason = _quote_supports(name, tranche, quote_numbers)
        if reason:
            issues.append(_issue("error", index, name, reason))
    for lender in tranche.lenders:
        if normalize(lender) not in source:
            issues.append(_issue("error", index, "lender", f"기관명이 원문에 없다: {lender}"))

    # 금리 종류와 값이 서로 맞는가
    if tranche.rate_type == "undetermined" and any(v is not None for v in (tranche.fixed_rate_pct, tranche.spread_pct, tranche.benchmark)):
        issues.append(_issue("error", index, "rate_type", "금리가 확정되지 않았다면서 금리 값이 들어 있다"))
    if tranche.rate_type == "fixed" and tranche.fixed_rate_pct is None:
        issues.append(_issue("warn", index, "fixed_rate", "고정금리인데 금리 값이 없다"))
    if tranche.rate_type == "floating" and (tranche.benchmark is None or tranche.spread_pct is None):
        issues.append(_issue("warn", index, "spread", "변동금리인데 기준금리나 가산금리가 없다"))
    if tranche.drawdown_date and tranche.maturity_date and tranche.maturity_date <= tranche.drawdown_date:
        issues.append(_issue("error", index, "maturity_date", "만기일이 차입일보다 늦지 않다"))
    return issues


def verify(extraction: Extraction, source_text: str, form: dict[str, Any] | None = None) -> dict[str, Any]:
    """읽어 낸 결과를 원문(source_text)과 표준 서식에서 읽은 값(form, 있으면)에 맞춰 본다."""
    source = normalize(source_text)
    issues: list[dict[str, Any]] = []
    if not extraction.tranches:
        issues.append(_issue("error", None, "tranches", "읽어 낸 차입이 하나도 없다"))
    for index, tranche in enumerate(extraction.tranches):
        issues.extend(check_tranche(index, tranche, source))

    # 서식의 차입금액 칸과 덩어리 금액의 합이 크게 다르면 알린다
    form_amount = (form or {}).get("amount_krw")
    amounts = [t.amount_krw for t in extraction.tranches if t.amount_krw is not None]
    if form_amount and amounts and len(amounts) == len(extraction.tranches):
        total = sum(amounts)
        if abs(total - form_amount) > 0.005 * form_amount:
            issues.append(_issue("warn", None, "amount", f"덩어리 금액의 합 {total:,}원이 서식의 차입금액 {form_amount:,.0f}원과 다르다"))
    form_maturity = (form or {}).get("maturity_date")
    maturities = {t.maturity_date for t in extraction.tranches if t.maturity_date}
    if form_maturity and maturities and form_maturity not in maturities:
        issues.append(_issue("warn", None, "maturity_date", f"서식의 상환일 {form_maturity}이 읽어 낸 만기일과 다르다"))
    return {"ok": not any(i["level"] == "error" for i in issues), "issues": issues}

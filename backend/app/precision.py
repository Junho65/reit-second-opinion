"""서버 밖으로 나가는 값의 자릿수. 계산은 서버 안에서 정밀하게 하고, 내보낼 때만 화면이 보여 주는 자릿수로 줄인다.

이 서비스가 계산한 값(추정 가치, 추정 범위, 분위, 차환 후 배당, 이자 증감, 귀속 지분, 가정한 가산금리)은 화면에 보이는 것보다
더 정밀하게 내보내지 않는다. API 응답과 근거 Q&A 도구가 모델에게 주는 글이 모두 이 모듈을 거친다.
공시와 공개 자료에서 온 값(편입가, 감정가와 그 근거 줄, 공시된 금리와 가산금리, 기준금리, 환율)은 이 서비스의 인용이라 그대로 둔다.

판정(within_range, appraisal_within_range, needs_review, 범위 위아래)은 반올림하기 전의 값으로 정한다.
반올림은 화면(JavaScript Math.round)과 같게 .5를 위로 올린다. 파이썬 round()는 .5를 짝수 쪽으로 보내 화면과 1씩 어긋난다.
"""
from __future__ import annotations

import re
from decimal import ROUND_FLOOR, Decimal
from typing import Any

from app.refi_inputs import DISCLOSED_RATE, DISCLOSED_SPREAD

EOK = 1e8  # 억 원
FOREIGN_UNIT = 1e6  # 외화 금액은 화면이 백만 단위(USD 1,234M)로 쓴다
PCT_DIGITS = 2  # 이 서비스가 가정한 금리(%)는 화면의 pct()처럼 소수 둘째 자리까지
FSD_DIGITS = 2
CHANGE_DIGITS = 3  # 배당 변화율(비율)은 화면처럼 0.1%까지

# 이전 배치가 refi_cache에 적은 소수 지분율('실질 지분 99.98%'). 지금 배치는 정수 %로 적으므로('99% 초과') 소수만 고친다
_SHARE_IN_TEXT = re.compile(r"(실질 지분 )\d+\.\d+%")


def round_half_up(value: float | None, step: float = 1.0) -> float | None:
    """step 단위로 반올림한다. .5는 위로(+무한대 쪽) 올린다(JavaScript Math.round와 같다)."""
    if value is None:
        return None
    unit = Decimal(repr(step))
    count = (Decimal(repr(float(value))) / unit + Decimal("0.5")).to_integral_value(rounding=ROUND_FLOOR)
    result = float(count * unit)
    return 0.0 if result == 0 else result  # -0.0을 내보내지 않는다


def round_digits(value: float | None, digits: int) -> float | None:
    return round_half_up(value, 10.0**-digits)


def round_money(value: float | None, currency: str | None) -> float | None:
    """추정 가치처럼 큰 금액. 원화는 1억 원, 외화는 백만 단위."""
    return round_half_up(value, EOK if currency in (None, "KRW") else FOREIGN_UNIT)


def round_eok(value: float | None) -> float | None:
    """이 서비스가 계산한 원화 금액(이자 증감, 리츠 귀속 원금). 1억 원 단위로 줄인다.

    화면(format.js eok, Refinancing.jsx toEok)은 금액을 억 원 정수로만 쓴다(Math.round(v / 1e8)). 작은 값도 0.1억으로 내보내지 않는다.
    이미 1억 단위라 화면이 다시 반올림해도 값이 바뀌지 않는다(29.46억을 29.5억으로 보내면 화면이 30억으로 한 번 더 올린다).
    """
    return round_half_up(value, EOK)


def coarse_share(value: float | None) -> tuple[float | None, str | None]:
    """지분율을 정수 %(소수 둘째 자리 비율)로 반올림해 내보낸다. 정밀한 값은 공시 원문 링크로 확인한다.

    0%와 100% 사이의 끝값은 반올림이 뜻을 바꾼다(0.3%가 0%, 99.98%가 100%). 그래서 0 초과 1% 미만은 0으로 두고 "below"를,
    99% 초과 100% 미만은 0.99로 두고 "above"를 함께 돌려준다. 화면은 이것을 "1% 미만", "99% 초과"로 쓴다.
    """
    if value is None:
        return None, None
    if 0 < value < 0.01:
        return 0.0, "below"
    if 0.99 < value < 1:
        return 0.99, "above"
    return round_digits(value, 2), None


def share_text(value: float | None, bound: str | None = None) -> str:
    """coarse_share로 반올림한 지분율을 글로 쓴다. 끝값은 범위('1% 미만', '99% 초과')로 쓰고 소수는 내보내지 않는다."""
    if bound == "below":
        return "1% 미만"
    if bound == "above":
        return "99% 초과"
    if value is None:
        return "알 수 없음"
    return f"{round(value * 100)}%"  # int()는 0.29 * 100 = 28.999...를 28로 내린다


def exact_share_text(value: float) -> str:
    """반올림하기 전의 지분율을 정수 % 글로 쓴다."""
    return share_text(*coarse_share(value))


_DECIMAL_PERCENT = re.compile(r"(?<![\d.])(\d+\.\d+)\s*%")


def whole_percent_text(text: str | None) -> str | None:
    """사람이 적은 메모 속 소수 지분율(예: 38.34%)을 정수 %로 바꾼다. 끝값은 exact_share_text와 같이 '1% 미만', '99% 초과'로 쓴다."""
    if not text:
        return text
    return _DECIMAL_PERCENT.sub(lambda m: exact_share_text(float(m.group(1)) / 100), text)


def _side(value: float | None, low: float, high: float) -> str | None:
    if value is None:
        return None
    if value > high:
        return "above"
    if value < low:
        return "below"
    return None


# --- 편입가 검증 --------------------------------------------------------------------------------------------


def public_valuation(row: dict[str, Any]) -> dict[str, Any]:
    """latest_valuations의 한 줄을 내보낼 자릿수로 줄인다. 범위 안팎과 위아래는 줄이기 전의 값으로 정한다."""
    currency = row.get("currency")
    low, high = row["range_low"], row["range_high"]
    out = dict(row)
    # 배치가 편입가를 견주지 않았으면(편입가가 없거나 통화가 다름) 방향도 정하지 않는다
    out["price_side"] = _side(row.get("acquisition_price"), low, high) if row.get("within_range") is False else None
    out["appraisal_side"] = _side(row.get("appraisal_value"), low, high) if row.get("appraisal_within_range") is False else None
    for name in ("estimated_value", "land_value", "building_value", "range_low", "range_high"):
        out[name] = round_money(row.get(name), currency)
    for name in ("purchase_percentile", "appraisal_percentile"):
        value = round_half_up(row.get(name))
        out[name] = None if value is None else int(value)
    out["fsd"] = round_digits(row["fsd"], FSD_DIGITS)
    return out


# --- 차환 후 배당 -------------------------------------------------------------------------------------------


def _change(dps: float | None, current: float | None) -> float | None:
    if dps is None or current is None or current <= 0:
        return None
    return round_digits((dps - current) / current, CHANGE_DIGITS)


def public_scenario(scenario: dict[str, Any], current_dps: float | None) -> dict[str, Any]:
    """시나리오 하나. 이자 증감은 1억 원, 배당과 주가 환산은 원, 배당 변화율은 0.1%까지."""
    out = dict(scenario)
    out["dps_change_low"] = _change(scenario.get("dps_low"), current_dps)
    out["dps_change_high"] = _change(scenario.get("dps_high"), current_dps)
    for name in ("extra_interest_low", "extra_interest_high"):
        out[name] = round_eok(scenario.get(name))
    for name in ("dps_low", "dps_high", "price_low", "price_high"):
        out[name] = round_half_up(scenario.get(name))
    return out


def is_disclosed_spread(loan: dict[str, Any]) -> bool:
    """가산금리가 이 차입의 공시 값인가(아니면 같은 유형 분위 같은 이 서비스의 가정)."""
    flag = loan.get("spread_disclosed")
    return bool(flag) if flag is not None else loan.get("spread_basis") == DISCLOSED_SPREAD


def public_loan(loan: dict[str, Any]) -> dict[str, Any]:
    """계산에 넣은 차입 하나. 공시 값(원금, 공시된 금리와 가산금리, 근거)은 그대로 두고 이 서비스의 값만 줄인다.

    리츠 귀속 원금(attributed_krw)은 정밀한 지분으로 곱한 뒤 줄인다. 화면이 반올림한 지분으로 다시 곱하지 않게 함께 내보낸다.
    """
    out = dict(loan)
    exact = loan.get("share")
    exact = 1.0 if exact is None else float(exact)
    share, bound = coarse_share(exact)
    out["share"], out["share_bound"] = share, bound
    principal = loan.get("principal_krw")
    out["attributed_krw"] = round_eok(float(principal) * exact) if principal is not None else None
    if loan.get("share_basis"):
        out["share_basis"] = _SHARE_IN_TEXT.sub(lambda m: m.group(1) + share_text(share, bound), loan["share_basis"])
    disclosed = is_disclosed_spread(loan)
    out["spread_disclosed"] = disclosed
    if not disclosed:
        for name in ("spread_low_pct", "spread_high_pct"):
            out[name] = round_digits(loan.get(name), PCT_DIGITS)
    if loan.get("rate_basis") != DISCLOSED_RATE:  # 공시 기준일 기준금리 + 공시 가산금리로 이 서비스가 맞춘 금리
        out["current_rate_pct"] = round_digits(loan.get("current_rate_pct"), PCT_DIGITS)
    return out


def public_refinancing(item: dict[str, Any]) -> dict[str, Any]:
    """latest_refinancing의 리츠 하나를 내보낼 자릿수로 줄인다. 배당 변화율은 줄이기 전의 배당으로 계산한다."""
    out = dict(item)
    out["scenarios"] = [public_scenario(s, item.get("current_dps")) for s in item.get("scenarios", [])]
    out["loans"] = [public_loan(loan) for loan in item.get("loans", [])]
    return out

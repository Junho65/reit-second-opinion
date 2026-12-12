"""에이전트가 부르는 도구 5개: 가치 조회(편입가 검증), 배당 계산(차환 후 배당), 지분 구조, 리츠 비교(차환 후 배당 순위), 공시 검색(RAG).

모든 도구는 미리 계산해 둔 표(valuation_cache, refi_cache)나 Postgres에 저장된 지분 구조, 색인(chunk)을 읽기만 한다. LLM이 직접 계산하지 않게 하려는 것이 기획서의 이유다
(같은 입력에도 결과가 달라질 수 있음). 도구 결과마다 근거(Source)에 S1, S2... 번호를 붙이고, 모델은 답에 [S1]처럼 그 번호를 쓴다.
지분 구조는 Neo4j가 꺼져 있어도 답하도록 GET /graph와 같은 계산(build_graph, neighborhood, to_response)을 Postgres에서 바로 한다.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Asset, Disclosure, Reit
from app.ownership.build import build_graph
from app.ownership.graph import neighborhood
from app.ownership.names import reit_key
from app.precision import EOK, public_refinancing, public_valuation, round_eok, round_half_up, share_text
from app.refinancing import latest_refinancing
from app.routes.graph import to_response
from app.valuation import latest_valuations

log = logging.getLogger(__name__)

MAX_RESULT_CHARS = 14000
QUOTE_CHARS = 360
HIT_CHARS = 1500

# 검색 도구의 kind -> disclosure.kind
KIND_GROUPS: dict[str, list[str]] = {
    "borrowing": ["borrowing"],
    "acquisition": ["acquisition", "tangible_asset_decision"],
    "disposal": ["disposal", "tangible_asset_decision"],
    "dividend": ["dividend_decision"],
    "equity_offering": ["equity_offering"],
    "periodic_report": ["annual", "semiannual", "quarterly"],
}

# 지분 구조
KIND_LABELS = {"reit": "리츠", "holder": "주주", "subsidiary": "자리츠", "fund": "펀드", "company": "회사", "asset": "자산"}
BASIS_LABELS = {"shares": "주식 수 기준", "units": "펀드 전체 좌수 기준", "asset": "자산 전체 보유"}
MAX_PATHS = 4  # 한 점까지 보여 줄 경로 수
MAX_OWNERSHIP_SOURCES = 6  # 지분 구조 근거 수의 상한(공시 문서 하나에 근거 하나)
NOTE_CHARS = 240
_PRECISE_SHARE = re.compile(r"\d+\.\d+\s*%")  # 소수 지분율. 공시 원문 대신 반올림한 값만 내보내므로 이런 비고는 넣지 않는다

# 리츠 비교: 지표 -> (설명, 기본 정렬)
METRICS: dict[str, tuple[str, str]] = {
    "debt_due_1y": ("1년 안에 만기가 오는 차입(리츠 귀속 원금)", "desc"),
    "extra_interest": ("차환으로 늘어나는 연 이자(범위의 가운데 값)", "desc"),
    "dividend_change": ("차환 후 1주 배당의 현재 대비 변화율(범위의 가운데 값)", "asc"),
}
METRIC_DEFINITIONS = {
    "debt_due_1y": (
        "값은 차환 후 배당 계산에 넣은 1년 안 만기 차입의 원금 합계다. 연결 대상이 아닌 차입은 지분 구조의 실질 지분만큼만 센다(리츠 귀속 몫). "
        "1년 안에 만기가 오는 차입이 없는 리츠는 0원이다. 계산에서 뺀 차입은 값에 들어 있지 않고, 줄마다 그 건수와 원금, 넣었을 때의 최대값을 적는다."
    ),
    "extra_interest": (
        "값은 1년 안 만기 차입을 현재 기준금리 + 가산금리로 다시 조달할 때 늘어나는 연 이자다. 가산금리가 범위라 낮은 값과 높은 값이 있고, "
        "순위는 두 값의 가운데(평균)로 매긴다. 음수는 이자 감소다."
    ),
    "dividend_change": (
        "값은 (차환 후 1주 배당 − 현재 1회 1주 배당) ÷ 현재 1회 1주 배당이다(현재 금리 시나리오). 차환 후 1주 배당이 범위라 변화율도 범위이고, "
        "순위는 범위의 가운데 값으로 매긴다. 음수는 배당 감소다."
    ),
}
METRIC_NAMES = {"debt_due_1y": "1년 안 만기 차입", "extra_interest": "연 이자 증가", "dividend_change": "배당 변화"}
ORDER_NAMES = {"desc": "큰 값부터", "asc": "작은 값부터"}
UNKNOWN_MATURITY = "만기를 알 수 없다"  # refi_inputs.plan_loans가 만기 없는 차입에 다는 이유. 이 차입만 1년 안 만기인지 모른다
UNSETTLED = "1위를 단정할 수 없다"  # 이 문구가 있으면 모델은 '가장'을 쓰지 않는다(agent.SYSTEM_TEMPLATE)
SETTLED = "'가장'이라고 말할 수 있다"  # 1위가 바뀌지 않을 때의 줄 머리


@dataclass
class Source:
    id: str
    kind: Literal["disclosure", "valuation", "refinancing", "ownership"]
    title: str
    quote: str
    section: str | None = None
    url: str | None = None
    rcept_no: str | None = None
    filed_at: str | None = None

    def as_event(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolResult:
    content: str
    ok: bool = True
    summary: str = ""


class ReitLookupError(LookupError):
    """리츠 이름을 못 찾았거나 여러 곳에 맞을 때. 모델에게 그대로 알려 다시 부르게 한다(다른 LookupError는 코드 오류라 이렇게 다루지 않는다)."""


class ReitInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reit: str | None = Field(default=None, max_length=60)


class ValuationInput(ReitInput):
    pass


class RefinancingInput(ReitInput):
    pass


class SearchInput(ReitInput):
    query: str = Field(min_length=1, max_length=300)
    kind: Literal["borrowing", "acquisition", "disposal", "dividend", "equity_offering", "periodic_report"] | None = None
    limit: int = Field(default=6, ge=1, le=8)


class OwnershipInput(ReitInput):
    pass


class CompareInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric: Literal["debt_due_1y", "extra_interest", "dividend_change"]
    order: Literal["desc", "asc"] | None = None
    limit: int = Field(default=10, ge=1, le=30)


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_valuation",
        "description": (
            "편입가 검증 결과를 읽는다. 리츠가 산 자산마다 가치 모델의 추정(토지와 건물 구분), 추정 범위, "
            "편입가가 추정 분포에서 상위 몇 %인지, 범위 안인지를 돌려준다. 편입 시점 감정가(투자설명서의 감정평가 표. 두 곳이면 서비스가 낸 평균과 "
            "기관별 값, 기준일)와 감정가의 위치도 함께 나오고, 감정가의 출처 문서가 근거 번호로 붙는다. 가치 모델은 수도권 오피스와 미국 상업용 부동산만 추정하므로 추정이 없는 자산도 있고, "
            "그 이유가 함께 나온다. 이 값은 미리 계산된 것이니 직접 계산하지 말고 그대로 인용한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reit": {"type": "string", "description": "리츠 이름(예: 한화리츠). 화면에서 고른 리츠가 있으면 생략해도 된다."}},
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "get_refinancing",
        "description": (
            "차환 후 배당을 읽는다. 1년 안에 만기가 오는 차입을 현재 기준금리 + 가산금리로 다시 조달한다고 가정했을 때의 연 이자 증가, 차환 후 1주 배당 범위, "
            "주가 환산 범위를 기준금리 -1%p, 현재, +1%p 시나리오별로 돌려준다. 계산에 넣은 차입, 뺀 차입과 이유, 계산 방법과 가정도 함께 나온다. "
            "금리 예측이 아니라 가정에 따른 계산이다. 미리 계산된 값이니 직접 계산하지 말고 그대로 인용한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reit": {"type": "string", "description": "리츠 이름(예: 롯데리츠). 화면에서 고른 리츠가 있으면 생략해도 된다."}},
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "search_disclosures",
        "description": (
            "공시 원문에서 질문과 관련된 문단을 찾는다(사업보고서, 반기보고서, 자금차입 결정, 부동산 취득과 처분, 금전배당 결정, 유상증자 등). "
            "차입 조건, 취득 자산의 내용, 배당 정책처럼 다른 도구에 없는 사실은 여기서 찾는다. 지분 구조는 get_ownership을 먼저 쓴다. 결과는 문단 원문과 공시 이름, 목차 위치다. "
            "검색어는 공시에 실제로 쓰일 법한 낱말로(숫자, 자산 이름, 용어) 쓰고, 한 번에 못 찾으면 다른 낱말로 다시 찾는다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "검색어. 공시에 나올 법한 낱말과 숫자를 쓴다(예: 롯데호텔 L7 홍대 취득가액)."},
                "reit": {"type": "string", "description": "특정 리츠로 좁힐 때 리츠 이름. 생략하면 화면에서 고른 리츠, 그것도 없으면 전체."},
                "kind": {
                    "type": "string",
                    "enum": list(KIND_GROUPS),
                    "description": "공시 종류로 좁힐 때. borrowing 자금차입, acquisition 부동산 취득, disposal 처분, dividend 금전배당, equity_offering 유상증자, periodic_report 사업·반기·분기보고서",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 8, "description": "돌려받을 문단 수(기본 6)"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "get_ownership",
        "description": (
            "지분 구조를 읽는다. 리츠가 자리츠, 펀드, 회사, 자산을 어떤 경로로 얼마나 가졌는지(실질 지분 = 경로마다 지분율을 곱해 더한 값), 경로와 경로 위 직접 지분, "
            "리츠의 주주, 점마다 배정된 차입과 그중 1년 안 만기 차입, 요약재무, 지분율 기준(주식 수, 펀드 전체 좌수)과 기준일을 돌려준다. "
            "지분율은 정수 %로 반올림한 값이고 끝값은 '1% 미만', '99% 초과'로 적혀 있다. 소수로 바꾸거나 다시 곱하지 말고 그대로 인용하며, 정밀한 값은 근거의 공시 원문에서 확인하라고 안내한다. "
            "미리 계산된 값이니 직접 계산하지 않는다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reit": {"type": "string", "description": "리츠 이름(예: 이지스레지던스리츠). 화면에서 고른 리츠가 있으면 생략해도 된다."}},
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "compare_refinancing",
        "description": (
            "리츠 간 비교. 미리 계산해 둔 차환 후 배당(현재 금리 시나리오)으로 이 서비스가 다루는 모든 리츠를 한 지표로 줄 세운다. "
            "metric: debt_due_1y(1년 안에 만기가 오는 차입의 리츠 귀속 원금), extra_interest(차환으로 늘어나는 연 이자), "
            "dividend_change(차환 후 1주 배당의 현재 대비 변화율, 음수가 감소). 결과는 순위와 값(범위와 가운데 값, 계산에서 뺀 차입), 1위를 '가장'이라고 말할 수 있는지, 비교한 리츠 수, 비교에서 빠진 리츠와 이유다. "
            "'가장 많은', '가장 크게 줄어드는'처럼 여러 리츠를 견주는 질문에 쓴다. 미리 계산된 값이니 직접 계산하지 말고 그대로 인용한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "enum": list(METRICS), "description": "줄 세울 지표"},
                "order": {
                    "type": "string",
                    "enum": ["desc", "asc"],
                    "description": "desc 큰 값부터, asc 작은 값부터. 생략하면 debt_due_1y와 extra_interest는 큰 값부터, dividend_change는 작은 값(가장 많이 줄어드는 것)부터",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "description": "보여 줄 순위 수(기본 10). 비교한 리츠 수와 빠진 리츠는 늘 모두 나온다"},
            },
            "required": ["metric"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
]


# --- 표기 ---------------------------------------------------------------------------------------------------


def eok(value: float | None, whole: bool = False) -> str:
    """원 단위 금액을 억 원으로. 1조 이상은 조와 억. 100억 원 이상은 1억, 그 아래는 0.1억 원까지.

    whole이면 이 서비스가 계산한 금액(추정 가치, 이자 증감, 리츠 귀속 몫)이라 화면처럼 1억 원 단위로만 쓴다(app.precision.round_eok).
    공시 금액(원금, 차입, 재무)은 인용이라 0.1억 원까지 둔다.
    """
    if value is None:
        return "알 수 없음"
    rounded = round_eok(value) if whole else round_half_up(value, EOK if abs(value) >= 100 * EOK else EOK / 10)
    sign = "-" if rounded < 0 else ""
    total_eok = abs(rounded) / 1e8
    if total_eok >= 10000:
        jo, rest = divmod(round(total_eok), 10000)
        return f"{sign}{jo:,}조 {rest:,}억 원" if rest else f"{sign}{jo:,}조 원"
    if whole or total_eok >= 100:
        return f"{sign}{total_eok:,.0f}억 원"
    return f"{sign}{total_eok:,.1f}억 원"


def money(value: float | None, currency: str | None) -> str:
    if value is None:
        return "알 수 없음"
    if currency in (None, "KRW"):
        return eok(value)
    return f"{value:,.0f} {currency}"


def _whole(value: float) -> str:
    """원 단위 정수 표기. .5는 화면처럼 위로 올린다(파이썬의 :,.0f는 짝수 쪽으로 보낸다)."""
    return f"{round_half_up(value):,.0f}"


def _won(value: float | None) -> str:
    return "알 수 없음" if value is None else f"{_whole(value)}원"


def appraisal_facts(detail: dict[str, Any] | None, currency: str | None) -> str | None:
    """감정가의 근거 한 줄: 기관별 값과 기준일. 평가가 여럿이면 그 평균은 이 서비스가 낸 값이라고 적는다."""
    if not detail or not detail.get("opinions"):
        return None
    parts = []
    for opinion in detail["opinions"]:
        side = f"({opinion['side']})" if opinion.get("side") else ""
        parts.append(f"{opinion['firm']}{side} {money(opinion['value'], currency)}, 기준일 {opinion['as_of']}")
    opinions = "; ".join(parts)
    return f"{len(parts)}곳의 평균(이 서비스가 계산) - {opinions}" if detail.get("method") == "mean" else opinions


def _trim(text: str, limit: int) -> str:
    text = " ".join(text.split()) if "\n" not in text else text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _day(value: Any) -> str | None:
    return value.isoformat() if isinstance(value, date) else (str(value) if value else None)


def _plain_note(text: str | None) -> str | None:
    """비고 중 소수 지분율이 든 것은 넣지 않는다(정밀한 값은 공시 원문 링크로 본다)."""
    if not text or _PRECISE_SHARE.search(text):
        return None
    return _trim(text, NOTE_CHARS)


def _attributed(loan: dict[str, Any]) -> float:
    """차입 하나의 리츠 귀속 원금. 연결 대상이 아닌 차입은 실질 지분(share)만큼이다(차환 계산 엔진과 같다).

    내보낼 자릿수로 줄인 차입(app.precision.public_loan)은 정밀한 지분으로 곱해 둔 attributed_krw를 쓴다(반올림한 지분으로 다시 곱하지 않는다).
    """
    if loan.get("attributed_krw") is not None:
        return float(loan["attributed_krw"])
    return float(loan.get("principal_krw") or 0) * float(loan.get("share", 1.0) or 0)


@dataclass
class Ranked:
    """리츠 비교의 한 줄. value로 줄 세우고, low~high는 1위가 바뀔 수 있는지 볼 때 쓰는 범위다."""

    value: float
    low: float
    high: float
    reit: str
    shown: str
    excluded: bool = False  # 계산에서 뺀 차입이 있다(그 차입은 값에 없다)


@dataclass
class ExcludedParts:
    text: str  # 예: '계산에서 뺀 1년 안 만기 차입 2건(원금 300억 원), 만기를 알 수 없어 뺀 차입 1건(원금 50억 원)'
    principal: float  # 원금 합계. 금액을 모르는 차입이 있으면 무한대


def _excluded_parts(excluded: Sequence[dict[str, Any]]) -> ExcludedParts:
    """계산에서 뺀 차입을 1년 안 만기로 확인된 것과 만기를 모르는 것으로 나눈다.

    refi_inputs.plan_loans는 만기를 먼저 보고 1년 안 만기인 차입만 뒤의 확인(귀속 지분, 기준금리, 금리)으로 넘기므로,
    '만기를 알 수 없다' 말고 다른 이유로 뺀 차입은 1년 안에 만기가 온다.
    """
    unknown = [item for item in excluded if item.get("reason") == UNKNOWN_MATURITY]
    due = [item for item in excluded if item.get("reason") != UNKNOWN_MATURITY]

    def amount(items: list[dict[str, Any]]) -> str:
        known = [float(item["principal_krw"]) for item in items if item.get("principal_krw") is not None]
        if not known:
            return "금액 알 수 없음"
        return f"원금 {eok(sum(known))}" + ("" if len(known) == len(items) else ", 금액을 모르는 차입 포함")

    parts = []
    if due:
        parts.append(f"계산에서 뺀 1년 안 만기 차입 {len(due)}건({amount(due)})")
    if unknown:
        parts.append(f"만기를 알 수 없어 뺀 차입 {len(unknown)}건({amount(unknown)})")
    missing = any(item.get("principal_krw") is None for item in excluded)
    principal = math.inf if missing else sum(float(item["principal_krw"]) for item in excluded)
    return ExcludedParts(", ".join(parts), principal)


def _top_verdict(metric: str, order: str, ranked: list[Ranked], ranks: list[int], unranked: list[Ranked]) -> str:
    """1위를 '가장'이라고 말해도 되는지 한 줄로 적는다. 되면 SETTLED, 안 되면 UNSETTLED로 시작한다(시스템 프롬프트가 UNSETTLED 문구를 본다).

    1년 안 만기 차입은 계산에서 뺀 차입을 모두 넣은 최대값까지, 이자와 배당 변화는 가산금리 범위(낮은 값~높은 값)까지 보고
    1위의 범위와 다른 리츠의 범위가 겹치면 1위가 바뀔 수 있다고 본다. 이자와 배당 변화는 뺀 차입의 몫을 어림할 수 없으므로,
    범위가 겹치지 않아도 1위나 다른 리츠에 계산에서 뺀 차입이 있으면 단정하지 않는다.
    """
    tops = [item for item, rank in zip(ranked, ranks) if rank == 1]
    if len(tops) > 1:
        return f"{UNSETTLED}: {', '.join(item.reit for item in tops)}가 공동 1위다. 한 리츠를 '가장'이라고 하지 않는다."
    top = tops[0]
    others = [*ranked[1:], *unranked] if metric == "debt_due_1y" else ranked[1:]
    if order == "desc":
        rivals = [item for item in others if item.high >= top.low]
    else:
        rivals = [item for item in others if item.low <= top.high]
    if rivals:
        names = ", ".join(item.reit for item in rivals[:4]) + (f" 외 {len(rivals) - 4}곳" if len(rivals) > 4 else "")
        if metric == "debt_due_1y":
            return f"{UNSETTLED}: 계산에서 뺀 차입을 넣으면 1위 {top.reit}와 {names}의 순서가 바뀔 수 있다. 순위는 계산에 넣은 차입만으로 매긴 순서다."
        return f"{UNSETTLED}: 1위 {top.reit}의 범위가 {names}의 범위와 겹친다. 순위는 범위의 가운데 값으로 매긴 순서다."
    if metric != "debt_due_1y":
        unknown = [item for item in [top, *ranked[1:], *unranked] if item.excluded]
        if unknown:
            names = ", ".join(item.reit for item in unknown[:4]) + (f" 외 {len(unknown) - 4}곳" if len(unknown) > 4 else "")
            return f"{UNSETTLED}: {names}에는 계산에서 뺀 차입이 있어 그 차입을 넣으면 1위가 바뀔 수 있다. 순위는 계산에 넣은 차입만으로 매긴 순서다."
    if metric == "debt_due_1y":
        return f"{SETTLED}: 1위 {top.reit}는 계산에서 뺀 차입을 모두 넣어도 비교한 다른 리츠보다 {'많다' if order == 'desc' else '적다'}."
    return f"{SETTLED}: 1위 {top.reit}의 범위는 비교한 다른 리츠의 범위와 겹치지 않는다."


def _pct(value: float) -> str:
    """배당 변화율(%)을 소수 첫째 자리까지. 화면의 signedPct(…, 1)과 같은 자릿수다."""
    return f"{round_half_up(value, 0.1):+.1f}%"


# --- 도구 상자 ----------------------------------------------------------------------------------------------


Searcher = Callable[..., Sequence[Any]]


class Toolbox:
    """질문 하나에 쓰는 도구 모음. 근거 번호와 근거 글(숫자 확인용)을 여기에 모은다."""

    def __init__(self, session: Session, embedder: Any, *, reit_id: int | None = None, searcher: Searcher | None = None):
        self.session = session
        self.embedder = embedder
        self.context_reit_id = reit_id
        self._searcher = searcher
        self.sources: dict[str, Source] = {}
        self.evidence: list[str] = []
        self._chunk_ids: dict[int, str] = {}
        self._ownership_ids: dict[tuple[int, str], str] = {}  # (리츠, 공시 url) -> 지분 구조 근거 번호
        self._handlers = {
            "get_valuation": self._valuation,
            "get_refinancing": self._refinancing,
            "search_disclosures": self._search,
            "get_ownership": self._ownership,
            "compare_refinancing": self._compare,
        }

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    # 번호 붙이기
    def _add(self, **fields: Any) -> Source:
        source = Source(id=f"S{len(self.sources) + 1}", **fields)
        self.sources[source.id] = source
        return source

    def run(self, name: str, raw_input: Any) -> ToolResult:
        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult(f"알 수 없는 도구: {name}", ok=False, summary="알 수 없는 도구")
        try:
            result = handler(raw_input if isinstance(raw_input, dict) else {})
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return ToolResult(f"입력이 맞지 않는다: {problems}", ok=False, summary="입력 오류")
        except ReitLookupError as exc:  # 리츠를 못 찾았거나 여러 곳이 맞음
            return ToolResult(str(exc), ok=False, summary=str(exc)[:60])
        except Exception:  # noqa: BLE001  모델 파일이 없거나 DB가 막히는 등. 이 도구만 못 쓰고 나머지로 답하게 한다
            log.exception("Q&A 도구 %s 실패", name)
            self.session.rollback()
            return ToolResult("이 도구가 지금 동작하지 않는다. 다른 도구로 답할 수 있는 부분만 답하고, 확인하지 못한 부분은 확인하지 못했다고 말한다.", ok=False, summary="도구 오류")
        result.content = _trim_result(result.content)
        if result.ok:
            self.evidence.append(result.content)
        return result

    # 리츠 찾기
    def resolve_reit(self, text: str | None) -> Reit:
        reits = list(self.session.scalars(select(Reit).order_by(Reit.id)))
        if not text:
            if self.context_reit_id is None:
                raise ReitLookupError("리츠를 정해야 한다. reit에 리츠 이름을 넣어 다시 부른다.")
            found = next((r for r in reits if r.id == self.context_reit_id), None)
            if found is None:
                raise ReitLookupError("화면에서 고른 리츠를 찾지 못했다.")
            return found
        key = text.strip()
        exact = [r for r in reits if r.name == key]
        if exact:
            return exact[0]
        loose = [r for r in reits if key in r.name or r.name in key]
        if len(loose) == 1:
            return loose[0]
        if len(loose) > 1:
            longest = max(loose, key=lambda r: len(r.name))
            if sum(1 for r in loose if r.name in key) == 1 and longest.name in key:
                return longest
            raise ReitLookupError(f"'{key}'에 맞는 리츠가 여러 곳이다: {', '.join(r.name for r in loose)}. 하나를 골라 다시 부른다.")
        raise ReitLookupError(f"'{key}'에 맞는 리츠를 찾지 못했다. 이 서비스는 국내 상장리츠 {len(reits)}곳을 다룬다.")

    # --- 가치 조회 ---
    def _valuation(self, raw: dict[str, Any]) -> ToolResult:
        params = ValuationInput.model_validate(raw)
        reit = self.resolve_reit(params.reit)
        estimated = {row["asset_id"]: row for row in latest_valuations(self.session, reit_name=reit.name)}
        assets = list(self.session.scalars(select(Asset).where(Asset.reit_id == reit.id).order_by(Asset.acquired_at.desc().nullslast(), Asset.id)))
        if not assets:
            return ToolResult(f"{reit.name}: 공시에서 확인한 편입 자산이 아직 이 서비스에 없다.", summary="편입 자산 없음")

        lines = [f"{reit.name}의 편입 자산 {len(assets)}건 (편입가 검증)"]
        with_estimate = 0
        for asset in assets:
            row = estimated.get(asset.id)
            row = public_valuation(row) if row is not None else None  # 모델에게도 화면과 같은 자릿수만 준다
            head = f"- {asset.name}"
            facts = [part for part in (asset.address, f"취득 {_day(asset.acquired_at)}" if asset.acquired_at else None) if part]
            lines.append(head + (f" ({', '.join(facts)})" if facts else ""))
            price = float(asset.acquisition_price) if asset.acquisition_price is not None else None
            lines.append(f"  편입가: {money(price, asset.currency)}")
            appraisal = float(asset.appraisal_value) if asset.appraisal_value is not None else None
            if appraisal is not None:
                lines.append(self._appraisal_line(reit, asset, appraisal))
            if row is None:
                lines.append("  가치 모델 추정 없음: 학습 표본과 연결된 입력 자료가 없거나 모델 범위(수도권 오피스, 미국 상업용 부동산) 밖이라 추정하지 않았다.")
                continue
            with_estimate += 1
            lines.append(
                f"  모델 추정: {eok(row['estimated_value'], whole=True)} (토지 {eok(row['land_value'], whole=True)} + 건물 {eok(row['building_value'], whole=True)}), "
                f"추정 범위 {eok(row['range_low'], whole=True)} ~ {eok(row['range_high'], whole=True)} (±1 FSD, 로그 오차 {row['fsd']:.2f})"
            )
            place = f"추정 분포에서 상위 {row['purchase_percentile']}%" if row["purchase_percentile"] is not None else "위치 계산 없음"
            verdict = "추정 범위 안" if row["within_range"] else "추정 범위 밖(추가 확인 필요)"
            lines.append(f"  편입가의 위치: {place}, {verdict}")
            appraisal_place = None
            if appraisal is not None and row.get("appraisal_percentile") is not None:
                appraisal_verdict = "추정 범위 안" if row.get("appraisal_within_range") else "추정 범위 밖"
                appraisal_place = f"추정 분포에서 상위 {row['appraisal_percentile']}%, {appraisal_verdict}"
                lines.append(f"  감정가의 위치: {appraisal_place}")
            lines.append(f"  모델 버전 {row['model_version']}, 계산일 {_day(row['computed_at'].date() if hasattr(row['computed_at'], 'date') else row['computed_at'])}")
            self._add(
                kind="valuation",
                title=f"편입가 검증: {reit.name} {asset.name}",
                quote=_trim(
                    f"편입가 {money(price, asset.currency)}, 모델 추정 {eok(row['estimated_value'], whole=True)}, "
                    f"추정 범위 {eok(row['range_low'], whole=True)}~{eok(row['range_high'], whole=True)}, 편입가의 위치 {place}, {verdict}"
                    + (f". 감정가 {money(appraisal, asset.currency)}" if appraisal is not None else "")
                    + (f", 감정가의 위치 {appraisal_place}" if appraisal_place else ""),
                    QUOTE_CHARS,
                ),
            )
            lines[-1] += f" [{self._last_id()}]"
        lines.append(
            "추정 범위는 모델 추정 × exp(±FSD)이다. FSD는 모델의 교차검증 로그 오차의 68% 분위수라서, 이 범위는 그 오차의 약 68%를 덮도록 정한 폭이다. "
            "폭을 그렇게 정한 것이지 실제 가격이 범위에 68% 들어온다고 따로 검증한 결과가 아니다. "
            "확정 가격이 아니다. 추정이 없는 자산을 '적정' 또는 '고가'라고 말하지 않는다."
        )
        return ToolResult("\n".join(lines), summary=f"자산 {len(assets)}건 중 추정 {with_estimate}건")

    def _appraisal_line(self, reit: Reit, asset: Asset, appraisal: float) -> str:
        """편입 시점 감정가 한 줄. 감정평가 표가 실린 문서를 근거로 달아 DART 원문으로 이어지게 한다.

        공시 근거의 인용(quote)은 원문에서 그대로 가져온 근거 줄만 쓴다. 평균은 이 서비스가 낸 값이라 이 줄에만 적는다.
        """
        detail = asset.appraisal_detail or {}
        facts = appraisal_facts(detail, asset.currency)
        line = f"  편입 시점 감정가: {money(appraisal, asset.currency)}" + (f" ({facts})" if facts else "")
        source = detail.get("source")
        if not source:
            return line
        named = source.get("asset_name")
        if named and named != asset.name:
            line += f", 원문 이름 '{named}'"
        evidence = [text.replace("|", " | ") for text in source.get("evidence") or []]
        if not evidence:
            return f"{line}, 출처 {source.get('title')}({source.get('filed_at')})"
        self._add(
            kind="disclosure",
            title=f"감정가: {reit.name} {asset.name}",
            quote=_trim(" … ".join(evidence), QUOTE_CHARS),
            section=source.get("title"),
            url=source.get("url"),
            rcept_no=source.get("rcept_no"),
            filed_at=source.get("filed_at"),
        )
        return f"{line}, 출처 {source.get('title')} [{self._last_id()}]"

    def _last_id(self) -> str:
        return f"S{len(self.sources)}"

    # --- 배당 계산 ---
    def _refinancing(self, raw: dict[str, Any]) -> ToolResult:
        params = RefinancingInput.model_validate(raw)
        reit = self.resolve_reit(params.reit)
        rows = latest_refinancing(self.session, reit_id=reit.id)
        if not rows:
            return ToolResult(f"{reit.name}: 차환 후 배당이 아직 계산되지 않았다(차입 자료가 없는 리츠일 수 있다).", summary="계산 없음")
        row = public_refinancing(rows[0])  # 모델에게도 화면과 같은 자릿수만 준다(가정한 가산금리, 배당, 이자, 귀속 지분)

        lines = [
            f"{reit.name} 차환 후 배당 전망 (금리 기준일 {_day(row['as_of'])}, 차입 목록 공시 기준일 {row['snapshot_as_of']}, 계산 구간 {row['horizon_from']} ~ {row['horizon_to']})"
        ]
        bench = row["benchmarks"]
        names = {"CD_91D": "CD 91일", "KTB_3Y": "국고채 3년", "KTB_5Y": "국고채 5년"}
        lines.append("기준금리: " + ", ".join(f"{names.get(code, code)} {info['value_pct']}%" for code, info in bench.items() if isinstance(info, dict) and "value_pct" in info))
        if row["current_dps"] is not None:
            lines.append(
                f"현재 배당: 1주당 {_won(row['current_dps'])}(결산 {row['dps_period_end']}, 연 {row['periods_per_year']}회), 주가 {_won(row['price'])}({row['price_as_of']}), 주식 수 {row['shares']:,}주"
                if row["shares"]
                else f"현재 배당: 1주당 {_won(row['current_dps'])}(결산 {row['dps_period_end']})"
            )
        else:
            lines.append("현재 배당 자료가 없어 주당 배당과 주가 환산은 계산하지 못했다.")
        lines.append("시나리오(기준금리가 더 움직일 때; 연 이자 증가는 음수면 이자 감소):")
        base_line = ""
        for sc in row["scenarios"]:
            label = "현재 금리" if sc["shift_pct"] == 0 else f"{sc['shift_pct']:+.1f}%p"
            text = f"- {label}: 연 이자 증가 {eok(sc['extra_interest_low'], whole=True)} ~ {eok(sc['extra_interest_high'], whole=True)}"
            if sc["dps_low"] is not None:
                text += f", 차환 후 1주 배당 {_whole(sc['dps_low'])} ~ {_whole(sc['dps_high'])}원"
            if sc["price_low"] is not None:
                text += f", 주가 환산 {_whole(sc['price_low'])} ~ {_whole(sc['price_high'])}원"
            lines.append(text)
            if sc["shift_pct"] == 0:
                base_line = text[2:]

        loans = row["loans"]
        total = sum(float(loan.get("principal_krw") or 0) for loan in loans)
        attributed = sum(_attributed(loan) for loan in loans)
        # 연결 대상이 아닌 차입은 실질 지분만큼만 계산에 들어간다. 리츠 비교(compare_refinancing)도 이 귀속 몫으로 줄 세운다
        share_part = f", 그중 리츠 귀속 몫 {eok(attributed, whole=True)}" if any(float(loan.get("share", 1.0) or 0) < 1.0 for loan in loans) else ""
        lines.append(f"계산에 넣은 1년 안 만기 차입 {len(loans)}건(원금 합계 {eok(total)}{share_part}):")
        for loan in loans[:8]:
            spread = (
                f"{loan['spread_low_pct']}~{loan['spread_high_pct']}%p" if loan.get("spread_low_pct") != loan.get("spread_high_pct") else f"{loan.get('spread_low_pct')}%p"
            )
            lines.append(
                f"  - {_trim(str(loan.get('name', '')), 80)}: 원금 {eok(loan.get('principal_krw'))}, 만기 {loan.get('maturity_date')}, "
                f"기준 {loan.get('benchmark')} + 가산금리 {spread}({loan.get('spread_basis')})"
            )
        if len(loans) > 8:
            lines.append(f"  - 그 밖의 {len(loans) - 8}건")
        excluded = row["excluded"]
        if excluded:
            lines.append(f"계산에서 뺀 차입 {len(excluded)}건:")
            for item in excluded[:6]:
                lines.append(f"  - {_trim(str(item.get('name', item)), 80)}: {item.get('reason', '이유 없음')}")
        lines.append(f"1년보다 먼 만기 {row['not_due']}건, 이미 만기가 지난 {row['already_matured']}건은 계산하지 않았다.")
        applied = row["applied"]
        if applied.get("added") or applied.get("replaced"):
            lines.append(f"공시를 확인해 반영한 차입 {len(applied.get('added', []))}건, 그 때문에 뺀 기존 차입 {len(applied.get('replaced', []))}건.")
        if row["newer_borrowings"]:
            lines.append(f"차입 목록 기준일 이후 공시됐지만 아직 확인하지 않아 반영하지 못한 자금차입 공시 {len(row['newer_borrowings'])}건이 있다.")
        for note in row["notes"]:
            lines.append(f"비고: {note}")
        lines.append(
            "계산 방법: 차환 후 1주 배당 = 현재 1회 배당 − 차환으로 늘어난 연 이자 ÷ 주식 수 ÷ 연 배당 횟수. 이자 말고 수익과 비용, 주식 수는 현재와 같다고 가정한다. "
            "주가 환산 = 차환 후 연 배당 × (현재 주가 ÷ 현재 연 배당), 곧 주가 대비 배당 배수가 현재와 같다는 가정이다."
        )
        lines.append("차환 후 배당은 '1년 안 만기 차입을 현재 기준금리 + 가산금리로 다시 조달한다'는 가정에 따른 계산이며 금리나 배당의 예측이 아니다.")

        source = self._add(
            kind="refinancing",
            title=f"차환 후 배당 계산: {reit.name} (금리 기준일 {_day(row['as_of'])})",
            quote=_trim(base_line or f"{len(loans)}건 계산", QUOTE_CHARS),
        )
        lines[0] += f" [{source.id}]"
        return ToolResult("\n".join(lines), summary=f"차입 {len(loans)}건, 시나리오 {len(row['scenarios'])}개")

    # --- 지분 구조 ---
    def _ownership(self, raw: dict[str, Any]) -> ToolResult:
        """GET /graph와 같은 구조를 Postgres에서 바로 만든다. 지분율은 to_response가 반올림한 값만 쓴다(원래 비율과 근거 줄의 소수는 내보내지 않는다)."""
        params = OwnershipInput.model_validate(raw)
        reit = self.resolve_reit(params.reit)
        missing = ToolResult(f"{reit.name}: 지분 구조 자료가 아직 이 서비스에 없다.", summary="지분 구조 없음")
        if not reit.corp_code:
            return missing
        built = build_graph(self.session)
        hood = neighborhood(built.nodes, built.edges, reit_key(reit.corp_code))
        if hood is None:
            return missing
        graph = to_response(reit, hood)
        nodes = {node["key"]: node for node in graph["nodes"]}
        root = graph["root"]

        def name(key: str) -> str:
            node = nodes.get(key)
            return reit.name if key == root else (node["label"] if node else key)

        below = [e for e in graph["edges"] if nodes.get(e["owner"], {}).get("role") in ("root", "investee")]
        holder_edges = [e for e in graph["edges"] if e["owned"] == root and nodes.get(e["owner"], {}).get("role") == "holder"]
        children: dict[str, list[dict[str, Any]]] = {}
        for edge in below:
            children.setdefault(edge["owner"], []).append(edge)
        paths: dict[str, list[list[dict[str, Any]]]] = {}

        def walk(key: str, trail: list[dict[str, Any]]) -> None:
            for edge in children.get(key, ()):
                route = [*trail, edge]
                paths.setdefault(edge["owned"], []).append(route)
                walk(edge["owned"], route)

        walk(root, [])
        investees = sorted(
            (key for key, node in nodes.items() if node["role"] == "investee"),
            key=lambda key: (min((len(p) for p in paths.get(key, [[]])), default=0), -(nodes[key]["effective_share"] or 0), name(key)),
        )

        # 근거: 공시 문서(접수번호) 하나에 하나. 인용에는 반올림한 사실만 적는다.
        facts: dict[str, list[str]] = {}

        def note_fact(url: str | None, fact: str) -> None:
            if url:
                facts.setdefault(url, []).append(fact)

        for edge in holder_edges:
            note_fact(edge["source_url"], f"{name(edge['owner'])} → {reit.name} {share_text(edge['share'], edge['share_bound'])}")
        for key in investees:
            for edge in below:
                if edge["owned"] == key:
                    note_fact(edge["source_url"], f"{name(edge['owner'])} → {name(key)} {share_text(edge['share'], edge['share_bound'])}")
            node = nodes[key]
            if node["total_assets_krw"] is not None or node["liabilities_krw"] is not None:
                note_fact(node["source_url"], f"{name(key)} 요약재무(기준일 {node['financials_as_of']})")
        marks = self._ownership_sources(reit, facts)

        def cite(*urls: str | None) -> str:
            found = []
            for url in urls:
                mark = marks.get(url) if url else None
                if mark and mark not in found:
                    found.append(mark)
            return "".join(f"[{mark}]" for mark in found)

        scope = "공시 원문으로 확인한 구조(펀드, 해외 법인, 자산까지)" if graph["curated"] else "OpenDART 최대주주, 타법인 출자 현황 표로 만든 한 단계 구조"
        lines = [
            f"{reit.name} 지분 구조 (이 서비스에 저장된 구조, {scope})",
            "지분율 표기: 정수 %로 반올림한 값이다. 0 초과 1% 미만은 '1% 미만', 99% 초과 100% 미만은 '99% 초과'로 적는다. 정밀한 값은 근거의 공시 원문에서 확인한다.",
        ]
        root_node = nodes.get(root, {})
        if root_node.get("borrowings_krw") is not None:
            lines.append(f"리츠 자신의 차입: {eok(root_node['borrowings_krw'])}, 그중 1년 안 만기 {self._due_text(root_node['borrowings_due_1y_krw'])}")

        holder_count = sum(1 for node in nodes.values() if node["role"] == "holder")
        if holder_edges:
            lines.append(f"주주(이 리츠의 지분을 가진 곳) {len(holder_edges)}곳:")
            for edge in sorted(holder_edges, key=lambda e: (-e["share"], name(e["owner"]))):
                basis = BASIS_LABELS.get(edge["basis"], edge["basis"])
                # OpenDART 표에서 온 주주 연결의 비고는 공시의 '관계'(최대주주, 특수관계인 등)다
                relation = _plain_note(edge["note"])
                relation = f"{'관계' if edge['origin'] == 'dart' else '비고'} {relation}, " if relation else ""
                lines.append(
                    f"- {name(edge['owner'])}: {share_text(edge['share'], edge['share_bound'])} ({relation}{basis}, 기준일 {edge['as_of'] or '알 수 없음'}) {cite(edge['source_url'])}".rstrip()
                )
            if holder_count > len(holder_edges):
                lines.append(f"  그 위 주주 {holder_count - len(holder_edges)}곳은 생략했다.")
        else:
            lines.append("주주: 저장된 주주 자료가 없다.")

        if not investees:
            lines.append("출자처: 저장된 출자처가 없다(이 리츠 아래 자리츠, 펀드, 자산 연결이 없다).")
        else:
            lines.append(
                f"출자처 {len(investees)}곳. 실질 지분은 리츠에서 그 점까지 가는 경로마다 지분율을 곱해 더한 값을 반올림한 것이다. "
                "경로의 괄호 안은 바로 앞 점이 가진 직접 지분이다. 반올림한 값끼리 곱하면 실질 지분과 맞지 않을 수 있다."
            )
        for key in investees:
            node = nodes[key]
            incoming = [e for e in below if e["owned"] == key]
            kind = KIND_LABELS.get(node["kind"], node["kind"])
            kind_part = "" if f"({kind})" in name(key) else f"({kind})"  # '신한알파광교(자리츠)'처럼 이름에 이미 붙은 종류는 다시 붙이지 않는다
            marker = cite(*(e["source_url"] for e in incoming), node["source_url"] if node["total_assets_krw"] is not None or node["liabilities_krw"] is not None else None)
            lines.append(f"- {name(key)}{kind_part}: 실질 지분 {share_text(node['effective_share'], node['effective_share_bound'])} {marker}".rstrip())
            lines.append("  직접 지분: " + ", ".join(f"{name(e['owner'])} {share_text(e['share'], e['share_bound'])}" for e in incoming))
            routes = paths.get(key, [])
            if any(len(route) > 1 for route in routes):
                shown = [
                    reit.name + "".join(f" → {name(e['owned'])}({share_text(e['share'], e['share_bound'])})" for e in route)
                    for route in sorted(routes, key=len)[:MAX_PATHS]
                ]
                more = f" 외 경로 {len(routes) - MAX_PATHS}개" if len(routes) > MAX_PATHS else ""
                lines.append("  경로: " + "; ".join(shown) + more)
            bases = sorted({f"{BASIS_LABELS.get(e['basis'], e['basis'])}, 기준일 {e['as_of'] or '알 수 없음'}" for e in incoming})
            lines.append("  지분율 기준: " + "; ".join(bases))
            if node["borrowings_krw"] is not None:
                lines.append(f"  배정된 차입: {eok(node['borrowings_krw'])}, 그중 1년 안 만기 {self._due_text(node['borrowings_due_1y_krw'])}")
            if node["total_assets_krw"] is not None or node["liabilities_krw"] is not None:
                lines.append(
                    f"  요약재무: 총자산 {eok(node['total_assets_krw'])}, 부채 {eok(node['liabilities_krw'])} (기준일 {node['financials_as_of'] or '알 수 없음'})"
                )
            # OpenDART 타법인 출자 현황에서 온 연결의 비고는 공시의 '출자 목적'이다
            purposes = [note for e in incoming if e["origin"] == "dart" and (note := _plain_note(e["note"]))]
            if purposes:
                lines.append("  출자 목적: " + ", ".join(dict.fromkeys(purposes)))
            notes = [note for note in [_plain_note(node["note"]), *(_plain_note(e["note"]) for e in incoming if e["origin"] != "dart")] if note]
            for note in dict.fromkeys(notes):
                lines.append(f"  비고: {note}")
        if any(node["borrowings_krw"] is not None for node in nodes.values()):
            # 같은 차입이 차환 후 배당 계산에서는 다른 값으로 나올 수 있어 두 도구의 값을 섞어 쓰지 않게 한다
            lines.append(
                "차입 기준: 점마다의 차입은 그 점 전체의 차입이고 리츠 귀속 몫이 아니다. 1년 안 만기는 오늘을 기준으로 가렸고 금액은 차입 목록에 적힌 원화 금액이다. "
                "차환 후 배당 계산(get_refinancing, compare_refinancing)은 계산 기준일, 그때의 환율, 리츠 귀속 지분으로 다시 계산하므로 값이 다를 수 있다."
            )
        for note in graph["notes"]:
            lines.append(f"참고: {note}")
        if len(facts) > len(marks):
            lines.append(f"근거 문서가 많아 앞의 {len(marks)}개에만 근거 번호를 붙였다.")
        return ToolResult("\n".join(lines), summary=f"출자처 {len(investees)}곳, 주주 {len(holder_edges)}곳")

    @staticmethod
    def _due_text(value: int | None) -> str:
        if value is None:
            return "알 수 없음"
        return "없음" if value == 0 else eok(value)

    def _ownership_sources(self, reit: Reit, facts: dict[str, list[str]]) -> dict[str, str]:
        """공시 문서마다 근거 하나를 만든다. 제목은 공시 목록(disclosure)에 있으면 보고서 이름을 쓴다. url -> 근거 번호."""
        urls = list(facts)[:MAX_OWNERSHIP_SOURCES]
        rcepts = {url: url.rsplit("=", 1)[-1] for url in urls}
        known = {
            row.rcept_no: row
            for row in self.session.execute(
                select(Disclosure.rcept_no, Disclosure.report_name, Disclosure.filed_at).where(Disclosure.rcept_no.in_(list(rcepts.values())))
            )
        }
        marks: dict[str, str] = {}
        for url in urls:
            reused = self._ownership_ids.get((reit.id, url))
            if reused:  # 같은 리츠를 다시 물어도 같은 문서에 번호를 새로 매기지 않는다
                marks[url] = reused
                continue
            rcept = rcepts[url]
            found = known.get(rcept)
            document = found.report_name if found else f"OpenDART 공시 {rcept}"
            source = self._add(
                kind="ownership",
                title=f"지분 구조: {reit.name} ({_trim(document, 60)})",
                quote=_trim("지분율은 정수 %로 반올림: " + "; ".join(dict.fromkeys(facts[url])), QUOTE_CHARS),
                url=url,
                rcept_no=rcept,
                filed_at=_day(found.filed_at) if found else None,
            )
            marks[url] = self._ownership_ids[(reit.id, url)] = source.id
        return marks

    # --- 리츠 비교 ---
    def _compare(self, raw: dict[str, Any]) -> ToolResult:
        """refi_cache의 현재 금리 시나리오(shift 0)로 모든 리츠를 줄 세운다. 못 견주는 리츠는 이유를 달아 따로 적는다.

        리츠마다 가장 최근 계산을 쓴다(/refinancing, get_refinancing과 같다). 한 리츠만 다시 계산해 기준일이 달라져도 비교가 줄지 않는다.
        1위가 범위 겹침이나 계산에서 뺀 차입 때문에 바뀔 수 있으면 UNSETTLED 문구를 적어, 모델이 '가장'이라고 단정하지 않게 한다.
        """
        params = CompareInput.model_validate(raw)
        label, default_order = METRICS[params.metric]
        order = params.order or default_order
        rows = latest_refinancing(self.session)
        if not rows:
            return ToolResult("차환 후 배당 계산이 아직 없어 리츠를 비교하지 못했다.", summary="비교할 계산 없음")
        by_reit = {row["reit"]: row for row in rows}
        names = [r for r in self.session.scalars(select(Reit.name).order_by(Reit.name))]
        names += sorted(name for name in by_reit if name not in names)
        days = Counter(row["as_of"] for row in rows)
        main_day = max(days, key=lambda day: (days[day], day))  # 가장 많은 리츠가 쓴 기준일. 같으면 최근 날

        ranked: list[Ranked] = []
        left_out: list[tuple[str, str]] = []
        unranked: list[Ranked] = []  # 계산에서 뺀 차입만 있어 빠졌지만 1위를 넘을 수 있는 리츠
        for reit_name in names:
            row = by_reit.get(reit_name)
            if row is None:
                left_out.append((reit_name, "차환 후 배당 계산이 없다(차입 자료가 없는 리츠일 수 있다)"))
                continue
            base = next((sc for sc in row["scenarios"] if sc["shift_pct"] == 0), None)
            if base is None:
                left_out.append((reit_name, "현재 금리 시나리오 계산이 없다"))
                continue
            excluded = _excluded_parts(row["excluded"])
            if not row["loans"] and row["excluded"]:
                # 계산에 넣은 차입이 없고 뺀 차입만 있으면 값이 0인지 알 수 없다. 1년 안 만기로 확인된 차입인지 만기를 모르는 차입인지 적는다
                left_out.append((reit_name, f"계산에 넣은 1년 안 만기 차입이 없다. {excluded.text}이 있어 값을 알 수 없다"))
                unranked.append(Ranked(0.0, 0.0, excluded.principal, reit_name, "", excluded=True))
                continue
            entry = self._metric_value(params.metric, row, base)
            if isinstance(entry, str):
                left_out.append((reit_name, entry))
                continue
            value, low, high, shown = entry
            if params.metric == "debt_due_1y":
                high = value + excluded.principal  # 뺀 차입이 모두 1년 안에 만기가 오고 리츠 몫이 전부라고 볼 때의 최대
                if row["excluded"]:
                    upper = "알 수 없음(금액을 모르는 차입이 있다)" if math.isinf(high) else eok(high, whole=True)
                    shown += f". {excluded.text}은 값에 없다(넣으면 최대 {upper})"
            elif row["excluded"]:
                shown += f". {excluded.text}은 값에 없다"
            if row["as_of"] != main_day:
                shown += f" (금리 기준일 {_day(row['as_of'])})"
            ranked.append(Ranked(value, low, high, reit_name, shown, excluded=bool(row["excluded"])))

        if not ranked:
            lines = [f"리츠 비교({label}): 견줄 수 있는 리츠가 없다."]
            lines += [f"  - {n}: {why}" for n, why in left_out]
            return ToolResult("\n".join(lines), summary="비교할 리츠 없음")

        ranked.sort(key=lambda item: (-item.value if order == "desc" else item.value, item.reit))
        count = len(ranked)
        order_text = ORDER_NAMES[order]
        if params.metric == "dividend_change":  # 변화율은 음수가 감소라 '작은 값부터'가 무엇을 뜻하는지 함께 적는다
            order_text += "(많이 줄어드는 것부터)" if order == "asc" else "(늘거나 덜 줄어드는 것부터)"
        # 보여 주는 값이 같으면 같은 순위('공동 2위')다. 이름순으로 가른 순서가 '가장'의 근거가 되지 않게 한다
        shown_value = (lambda v: _pct(v)) if params.metric == "dividend_change" else (lambda v: eok(v, whole=True))
        ranks: list[int] = []
        for i, item in enumerate(ranked):
            ranks.append(ranks[-1] if i and shown_value(item.value) == shown_value(ranked[i - 1].value) else i + 1)
        rank_lines = [
            f"{'공동 ' if ranks.count(rank) > 1 else ''}{rank}위 {item.reit}: {item.shown}"
            for rank, item in list(zip(ranks, ranked))[: params.limit]
        ]
        other_days = sum(1 for row in rows if row["as_of"] != main_day and row["reit"] in {item.reit for item in ranked})
        day_text = f"금리 기준일 {_day(main_day)}" + (f", 다른 기준일 계산 {other_days}곳 포함" if other_days else "")
        source = self._add(
            kind="refinancing",
            title=f"차환 후 배당 계산: 리츠 {count}곳 비교 ({day_text})",
            quote=_trim(f"{label}, {order_text}: " + "; ".join(rank_lines[:5]), QUOTE_CHARS),
        )
        lines = [
            f"리츠 비교: {label}, {order_text} ({day_text}, 현재 금리 시나리오) [{source.id}]",
            f"비교한 리츠 {count}곳의 순위다. 순위는 이 {count}곳 안에서의 순서이고, 아래 '비교에서 빠진 리츠'는 순위에 없다. 보여 주는 값이 같으면 공동 순위다.",
            *rank_lines,
        ]
        if count > params.limit:
            lines.append(f"그 밖의 {count - params.limit}곳은 보여 주지 않았다(limit {params.limit}).")
        lines.append(_top_verdict(params.metric, order, ranked, ranks, unranked))
        if other_days:
            lines.append(
                f"리츠마다 가장 최근 계산을 썼다. 금리 기준일이 {_day(main_day)}가 아닌 {other_days}곳은 줄 끝에 기준일을 적었다. 기준일이 다르면 기준금리도 달라 값을 견줄 때 함께 밝힌다."
            )
        if left_out:
            lines.append(f"비교에서 빠진 리츠 {len(left_out)}곳:")
            lines += [f"  - {n}: {why}" for n, why in left_out]
        lines.append("지표: " + METRIC_DEFINITIONS[params.metric])
        lines.append("차환 후 배당은 '1년 안 만기 차입을 현재 기준금리 + 가산금리로 다시 조달한다'는 가정에 따른 계산이며 금리나 배당의 예측이 아니다.")
        return ToolResult("\n".join(lines), summary=f"{count}곳 비교, {len(left_out)}곳 빠짐")

    @staticmethod
    def _metric_value(metric: str, row: dict[str, Any], base: dict[str, Any]) -> tuple[float, float, float, str] | str:
        """(줄 세울 값, 범위 아래, 범위 위, 보여 줄 글). 계산할 수 없으면 그 이유(글). 1년 안 만기 차입이 없는 리츠는 0이다."""
        loans = row["loans"]
        if metric == "debt_due_1y":
            attributed = sum(_attributed(loan) for loan in loans)
            if not loans:
                return 0.0, 0.0, 0.0, "0원 (1년 안에 만기가 오는 차입이 없다)"
            total = sum(float(loan.get("principal_krw") or 0) for loan in loans)
            shown = f"{eok(attributed, whole=True)} (차입 {len(loans)}건"
            if any(float(loan.get("share", 1.0) or 0) < 1.0 for loan in loans):
                shown += f", 원금 합계 {eok(total)} 중 리츠 귀속 몫"
            return attributed, attributed, attributed, shown + ")"
        none_due = "" if loans else ", 1년 안에 만기가 오는 차입이 없다"
        if metric == "extra_interest":
            low, high = base["extra_interest_low"], base["extra_interest_high"]
            middle = (low + high) / 2
            return middle, low, high, f"가운데 {eok(middle, whole=True)} (범위 {eok(low, whole=True)} ~ {eok(high, whole=True)}{none_due})"
        current = row.get("current_dps")
        if current is None or base.get("dps_low") is None or base.get("dps_high") is None:
            return "현재 배당이나 주식 수 자료가 없어 차환 후 배당을 계산하지 못했다"
        if current <= 0:
            return "현재 배당이 0원이라 변화율을 계산하지 못했다"
        low = (base["dps_low"] - current) / current * 100
        high = (base["dps_high"] - current) / current * 100
        middle = (low + high) / 2
        return middle, low, high, (
            f"가운데 {_pct(middle)} (범위 {_pct(low)} ~ {_pct(high)}; 차환 후 1주 배당 {_whole(base['dps_low'])} ~ {_whole(base['dps_high'])}원, 현재 {_whole(current)}원{none_due})"
        )

    # --- 공시 검색 ---
    def _search(self, raw: dict[str, Any]) -> ToolResult:
        params = SearchInput.model_validate(raw)
        reit_id = self.context_reit_id
        reit_name = None
        if params.reit:
            reit = self.resolve_reit(params.reit)
            reit_id, reit_name = reit.id, reit.name
        kinds = KIND_GROUPS[params.kind] if params.kind else None
        searcher = self._searcher
        if searcher is None:
            from app.qa.retrieval import search as searcher  # 색인과 임베딩 모듈은 처음 검색할 때만 읽는다

        hits = list(searcher(self.session, self.embedder, params.query, reit_id=reit_id, kinds=kinds, k=params.limit))
        if not hits:
            where = f" ({reit_name})" if reit_name else ""
            return ToolResult(f"'{params.query}'와 관련된 공시 문단을 찾지 못했다{where}. 다른 낱말로 다시 찾거나 리츠와 종류 제한을 풀어 본다.", summary="찾은 문단 없음")

        lines = [f"'{params.query}' 검색 결과 {len(hits)}개 문단:"]
        for hit in hits:
            source_id = self._chunk_ids.get(hit.chunk_id)
            if source_id is None:
                filed = _day(hit.filed_at)
                source = self._add(
                    kind="disclosure",
                    title=f"{hit.reit} {hit.report_name}" + (f" ({filed})" if filed else ""),
                    section=hit.section,
                    quote=_trim(hit.text, QUOTE_CHARS),
                    url=hit.url,
                    rcept_no=hit.rcept_no,
                    filed_at=filed,
                )
                source_id = self._chunk_ids[hit.chunk_id] = source.id
            header = f"[{source_id}] {hit.reit} {hit.report_name}" + (f" ({_day(hit.filed_at)})" if hit.filed_at else "")
            if hit.section:
                header += f" | {hit.section}"
            lines.append(header)
            lines.append(_trim(hit.text, HIT_CHARS))
        return ToolResult("\n".join(lines), summary=f"문단 {len(hits)}개")


def _trim_result(content: str) -> str:
    if len(content) <= MAX_RESULT_CHARS:
        return content
    return content[: MAX_RESULT_CHARS - 40].rstrip() + "\n(길어서 여기까지만 보여 준다)"


def tool_event_input(name: str, raw: Any) -> dict[str, Any]:
    """SSE로 보여 줄 도구 입력(길이만 제한). 리츠 비교의 지표와 정렬은 화면에 영문 코드가 보이지 않게 우리말로 바꾼다."""
    if not isinstance(raw, dict):
        return {}
    shown = {k: (v if not isinstance(v, str) else v[:120]) for k, v in raw.items()}
    if name == "compare_refinancing":
        for field, names in (("metric", METRIC_NAMES), ("order", ORDER_NAMES)):
            if shown.get(field) in names:
                shown[field] = names[shown[field]]
    return shown


TOOL_LABELS = {
    "get_valuation": "편입가 검증 조회",
    "get_refinancing": "차환 후 배당 조회",
    "search_disclosures": "공시 검색",
    "get_ownership": "지분 구조 조회",
    "compare_refinancing": "리츠 비교",
}

__all__ = ["Source", "ToolResult", "Toolbox", "TOOL_DEFINITIONS", "TOOL_LABELS", "KIND_GROUPS", "METRICS", "eok", "share_text", "tool_event_input"]


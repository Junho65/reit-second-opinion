"""자금차입 공시에서 읽어 낼 차입 조건의 모양. 모델이 이 모양으로만 답하게 하고(structured output), 값마다 근거 문장을 붙이게 한다."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

# 근거 문장이 어떤 값을 뒷받침하는지. 값이 null이 아니면 같은 이름의 근거가 있어야 한다(checks.py).
EvidenceField = Literal[
    "amount", "drawdown_date", "maturity_date", "term", "rate_type", "fixed_rate", "benchmark", "spread", "lender", "collateral", "replaces"
]


class Evidence(BaseModel):
    field: EvidenceField
    quote: str  # 공시 원문에서 글자 그대로 옮긴 짧은 구절


class Tranche(BaseModel):
    """같은 금리 조건을 가진 차입 한 덩어리. 한 공시에 회차나 고정/변동 구분이 있으면 여러 개가 된다."""

    label: str  # 예: "제9-1회 단기사채", "담보대출 고정금리분"
    instrument: Literal["loan", "secured_bond", "unsecured_bond", "other"]
    bond_type: str | None  # 사채일 때 공시의 종류 이름(단기사채, 사모사채 등)
    amount_krw: int | None  # 원
    currency: Literal["KRW", "USD", "EUR", "GBP", "JPY", "other"] | None
    drawdown_date: str | None  # YYYY-MM-DD
    maturity_date: str | None  # YYYY-MM-DD
    term_months: int | None  # 만기일 없이 기간만 있을 때(예: 차입일로부터 3년 -> 36)
    rate_type: Literal["fixed", "floating", "mixed", "undetermined"]  # 확정되지 않았으면 undetermined
    fixed_rate_pct: float | None  # 고정금리(%). 4.64% -> 4.64
    benchmark: Literal["CD_91D", "KTB_3Y", "KTB_5Y", "SOFR", "EURIBOR_3M", "SONIA", "OTHER"] | None
    spread_pct: float | None  # 가산금리(%p). 90bp -> 0.90
    lenders: list[str]  # 대주, 인수기관, 주관회사 등 공시에 적힌 기관
    secured: bool | None
    collateral: str | None
    replaces: str | None  # 이 차입으로 갚는 기존 차입(차환)을 공시에 쓴 말 그대로
    evidence: list[Evidence]


class Extraction(BaseModel):
    tranches: list[Tranche]
    notes: str | None  # 읽으면서 애매했던 점

"""DB 테이블 정의. 기획서 [표 4]의 PostgreSQL(저장, 캐시) 행에 대응한다.

- reit, disclosure, asset, debt, sample, ownership_entity, ownership_edge: 수집해 저장하는 원자료
- valuation_cache, refi_cache: 오프라인에서 미리 계산한 결과. API는 이 표만 읽는다
- chunk, qa_log: 근거 Q&A. chunk는 공시 원문 조각과 벡터(pgvector), qa_log는 질문마다의 기록
- 금액 단위: sample.price, asset의 가격은 각 행의 currency 기준 원 단위(원, 달러 등),
  debt.amount_million_krw는 원화 환산 백만 원
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base

MONEY = Numeric(24, 2)
RATE = Numeric(9, 4)  # 퍼센트 값(5.2 = 5.2%)


def _created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class Reit(Base):
    """상장리츠. is_target이 true인 10곳이 서비스 대상이다."""

    __tablename__ = "reit"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    corp_code: Mapped[str | None] = mapped_column(String(8), unique=True)  # OpenDART 고유번호
    stock_code: Mapped[str | None] = mapped_column(String(6))
    shares_outstanding: Mapped[int | None] = mapped_column(BigInteger)
    is_target: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    created_at: Mapped[datetime] = _created_at()


class Disclosure(Base):
    """OpenDART 공시 1건. 접수번호가 키다."""

    __tablename__ = "disclosure"

    id: Mapped[int] = mapped_column(primary_key=True)
    rcept_no: Mapped[str] = mapped_column(String(14), unique=True)
    reit_id: Mapped[int] = mapped_column(ForeignKey("reit.id"), index=True)
    report_name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str | None] = mapped_column(String(30))
    filed_at: Mapped[date | None] = mapped_column(Date)
    url: Mapped[str | None] = mapped_column(Text)
    # 표준 서식 공시(자금차입, 부동산취득, 금전배당결정)에서 읽은 항목. 읽지 못하면 {"error": 이유}. 아직 안 읽었으면 null.
    parsed: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    fetched_at: Mapped[datetime] = _created_at()


class Sample(Base):
    """가치 모델 학습 표본(거래, 감정평가, 매물 호가). 모델 변수는 features에 둔다."""

    __tablename__ = "sample"
    __table_args__ = (
        CheckConstraint("deal_type IN ('transaction', 'appraisal', 'listing')", name="deal_type"),
        Index("ix_sample_country_deal_type", "country", "deal_type"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(Integer, unique=True)  # 원본 표본 파일의 id
    name: Mapped[str | None] = mapped_column(Text)
    address: Mapped[str | None] = mapped_column(Text)
    country: Mapped[str] = mapped_column(String(60))
    property_type: Mapped[str | None] = mapped_column(String(30))
    subtype: Mapped[str | None] = mapped_column(Text)
    deal_type: Mapped[str] = mapped_column(String(12))
    currency: Mapped[str] = mapped_column(String(3))
    price: Mapped[Decimal | None] = mapped_column(MONEY)
    contract_date: Mapped[date | None] = mapped_column(Date)
    # 면적은 모델 입력이라 원본(배정밀도)을 그대로 보존한다. 금액처럼 소수 둘째 자리에서 자르지 않는다.
    gross_floor_area: Mapped[float | None] = mapped_column(Float)
    land_area: Mapped[float | None] = mapped_column(Float)
    completion_year: Mapped[int | None] = mapped_column(Integer)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    is_strata: Mapped[bool | None] = mapped_column(Boolean)
    # 위 열에 없는 모델 변수(용도지역, 인구, 철도 접근 등)를 원본 열 이름 그대로 저장한다.
    features: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    created_at: Mapped[datetime] = _created_at()


class Asset(Base):
    """리츠가 편입한 자산. 편입가 검증의 대상이다."""

    __tablename__ = "asset"
    __table_args__ = (UniqueConstraint("reit_id", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    reit_id: Mapped[int] = mapped_column(ForeignKey("reit.id"), index=True)
    name: Mapped[str] = mapped_column(Text)
    address: Mapped[str | None] = mapped_column(Text)
    country: Mapped[str | None] = mapped_column(String(60))
    property_type: Mapped[str | None] = mapped_column(String(30))
    acquisition_price: Mapped[Decimal | None] = mapped_column(MONEY)
    appraisal_value: Mapped[Decimal | None] = mapped_column(MONEY)  # 감정가. 평가가 여럿이면 평균(app.appraisals)
    # 감정가의 근거: 기관별 값과 기준일, 실린 문서(접수번호). 채우는 쪽은 app.appraisals
    appraisal_detail: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    currency: Mapped[str | None] = mapped_column(String(3))
    acquired_at: Mapped[date | None] = mapped_column(Date)
    seller: Mapped[str | None] = mapped_column(Text)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    disclosure_id: Mapped[int | None] = mapped_column(ForeignKey("disclosure.id"))
    # 대상 자산이 학습 표본에도 있으면 연결해, 학습에서 제외할 행을 찾는다.
    sample_id: Mapped[int | None] = mapped_column(ForeignKey("sample.id"))
    created_at: Mapped[datetime] = _created_at()


class Debt(Base):
    """리츠의 차입 1건(대출, 담보부사채, 무담보사채). 공시 스냅샷마다 행이 쌓인다."""

    __tablename__ = "debt"
    __table_args__ = (
        CheckConstraint(
            "instrument IN ('loan', 'secured_bond', 'unsecured_bond')", name="instrument"
        ),
        CheckConstraint(
            "rate_type IS NULL OR rate_type IN ('fixed', 'floating', 'discount')", name="rate_type"
        ),
        UniqueConstraint("extraction_id", "extraction_tranche"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    reit_id: Mapped[int] = mapped_column(ForeignKey("reit.id"), index=True)
    instrument: Mapped[str] = mapped_column(String(20))
    lender: Mapped[str | None] = mapped_column(Text)  # 대출은 대주, 사채는 인수, 주선 기관
    fund_or_trust_name: Mapped[str | None] = mapped_column(Text)
    bond_type: Mapped[str | None] = mapped_column(Text)

    amount_million_krw: Mapped[Decimal | None] = mapped_column(Numeric(18, 3))
    amount_original: Mapped[Decimal | None] = mapped_column(Numeric(20, 2))
    original_currency: Mapped[str | None] = mapped_column(String(3))

    rate_pct: Mapped[Decimal | None] = mapped_column(RATE)
    all_in_rate_pct: Mapped[Decimal | None] = mapped_column(RATE)
    fee_pct: Mapped[Decimal | None] = mapped_column(RATE)
    spread_pct: Mapped[Decimal | None] = mapped_column(RATE)
    benchmark_index: Mapped[str | None] = mapped_column(String(20))
    benchmark_value_pct: Mapped[Decimal | None] = mapped_column(RATE)
    benchmark_as_of: Mapped[date | None] = mapped_column(Date)
    rate_as_of: Mapped[date | None] = mapped_column(Date)
    rate_type: Mapped[str | None] = mapped_column(String(10))  # 정규화 값
    rate_type_raw: Mapped[str | None] = mapped_column(Text)  # 공시에 적힌 그대로

    # 차입 시점이 공시에 없는 행이 많아 null을 허용한다(기획서: 처음 나온 보고서 시점으로 대체).
    drawdown_date: Mapped[date | None] = mapped_column(Date)
    maturity_date: Mapped[date | None] = mapped_column(Date, index=True)

    secured: Mapped[bool | None] = mapped_column(Boolean)
    collateral_type: Mapped[str | None] = mapped_column(String(40))
    collateral_label_raw: Mapped[str | None] = mapped_column(Text)
    consolidation_scope: Mapped[str | None] = mapped_column(String(40))
    lookthrough_only: Mapped[bool | None] = mapped_column(Boolean)
    matched_assets: Mapped[list[str]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    match_type: Mapped[str | None] = mapped_column(Text)
    match_evidence: Mapped[str | None] = mapped_column(Text)
    evidence: Mapped[str | None] = mapped_column(Text)
    remarks: Mapped[str | None] = mapped_column(Text)
    source_section: Mapped[str | None] = mapped_column(Text)

    snapshot_as_of: Mapped[date] = mapped_column(Date)  # 이 차입 목록의 기준일
    fiscal_period: Mapped[str | None] = mapped_column(String(30))
    source_document: Mapped[str | None] = mapped_column(Text)
    source_pages: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    # 일괄 적재 출처(예: "milleans:한화리츠_secured_loan.json"). 같은 출처 행은 다시 적재할 때 통째로 교체한다.
    import_source: Mapped[str | None] = mapped_column(Text)
    disclosure_id: Mapped[int | None] = mapped_column(ForeignKey("disclosure.id"))
    # 공시 추출을 사람이 승인해 만든 행이면 어느 추출의 몇 번째 차입인지. 일괄 적재 행은 비어 있다.
    extraction_id: Mapped[int | None] = mapped_column(ForeignKey("debt_extraction.id", ondelete="SET NULL"))
    extraction_tranche: Mapped[int | None] = mapped_column(SmallInteger)
    # 이 차입을 갚았거나 정정으로 바뀌어 더는 남아 있지 않다고 본 경우, 그것을 대체한 새 행. 비어 있으면 아직 남아 있는 차입이다.
    superseded_by_id: Mapped[int | None] = mapped_column(ForeignKey("debt.id", ondelete="SET NULL"), index=True)
    # 공시 기준일 뒤에 상환된 차입. 정확한 날이 공시에 없으면 상환이 확인된 보고서의 기준일(그날까지 갚았다)이다.
    # 값이 있으면 지금 남은 차입에서 뺀다(app.current_debts). 채우는 쪽은 app.debt_corrections
    repaid_on: Mapped[date | None] = mapped_column(Date)
    # 공시 원문을 다시 읽어 고친 내용과 근거(출처 공시, 원문 그대로의 근거 줄). 채우는 쪽은 app.debt_corrections
    corrections: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB(none_as_null=True))
    created_at: Mapped[datetime] = _created_at()


class ValuationCache(Base):
    """편입 자산별 추정 가치. 번들을 학습한 뒤 일괄 계산해 넣고(app.valuation_batch, 수동 실행) GET /valuation은 이 표만 읽는다."""

    __tablename__ = "valuation_cache"
    __table_args__ = (UniqueConstraint("asset_id", "model_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("asset.id", ondelete="CASCADE"), index=True)
    model_version: Mapped[str] = mapped_column(String(40))  # 번들 이름(backend/artifacts의 파일명). S3에는 올리지 않는다
    estimated_value: Mapped[Decimal] = mapped_column(MONEY)
    land_value: Mapped[Decimal | None] = mapped_column(MONEY)
    building_value: Mapped[Decimal | None] = mapped_column(MONEY)
    fsd: Mapped[Decimal] = mapped_column(Numeric(8, 4))  # 표본 외 로그 오차의 68% 분위수
    range_low: Mapped[Decimal] = mapped_column(MONEY)  # 추정 × exp(−FSD)
    range_high: Mapped[Decimal] = mapped_column(MONEY)  # 추정 × exp(+FSD)
    purchase_percentile: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))  # 편입가의 위치(상위 %)
    appraisal_percentile: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))  # 감정가의 위치(상위 %)
    within_range: Mapped[bool | None] = mapped_column(Boolean)
    computed_at: Mapped[datetime] = _created_at()


class BenchmarkRate(Base):
    """기준금리의 값. 원화는 한국은행 ECOS 일별, 외화는 SOFR(뉴욕 연준), EURIBOR 3개월(유럽중앙은행 월평균, 월말 날짜), SONIA(영란은행).
    차환 금리의 기준이고, 고정금리 차입의 가산금리를 거꾸로 구할 때도 쓴다."""

    __tablename__ = "benchmark_rate"
    __table_args__ = (UniqueConstraint("code", "as_of"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20))  # CD_91D, KTB_3Y, KTB_5Y, SOFR, EURIBOR_3M, SONIA
    as_of: Mapped[date] = mapped_column(Date)
    value_pct: Mapped[Decimal] = mapped_column(RATE)
    source: Mapped[str] = mapped_column(String(40))
    fetched_at: Mapped[datetime] = _created_at()


class FxRate(Base):
    """통화별 원화 환율의 일별 값(한국은행 ECOS 매매기준율, 1단위당 원). 외화 차입의 원금을 지금 환율로 원화로 바꿀 때 쓴다."""

    __tablename__ = "fx_rate"
    __table_args__ = (UniqueConstraint("currency", "as_of"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    currency: Mapped[str] = mapped_column(String(3))  # USD, EUR, GBP
    as_of: Mapped[date] = mapped_column(Date)
    krw_per_unit: Mapped[Decimal] = mapped_column(Numeric(14, 4))
    source: Mapped[str] = mapped_column(String(40))
    fetched_at: Mapped[datetime] = _created_at()


class ReitMarket(Base):
    """리츠별 시장 입력(종가, 상장주식수, 최근 1회 주당 배당). 차환 후 배당을 주당·주가로 환산할 때 쓴다."""

    __tablename__ = "reit_market"
    __table_args__ = (UniqueConstraint("reit_id", "as_of"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    reit_id: Mapped[int] = mapped_column(ForeignKey("reit.id", ondelete="CASCADE"), index=True)
    as_of: Mapped[date] = mapped_column(Date)  # 종가 기준일
    price: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    shares: Mapped[int | None] = mapped_column(BigInteger)
    dps: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))  # 최근 1회(한 기) 보통주 주당 배당
    dps_period_end: Mapped[date | None] = mapped_column(Date)  # 그 배당의 결산일 또는 금전배당결정의 배당기준일
    periods_per_year: Mapped[int | None] = mapped_column(Integer)  # 연간 배당 횟수(결산일 간격으로 추정)
    sources: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    fetched_at: Mapped[datetime] = _created_at()


class RefiCache(Base):
    """리츠별 차환 후 배당 범위. 금리 충격(shift_pct)별로 미리 계산해 둔다.

    배당과 주가 환산은 주식 수, 주가, 최근 배당이 있어야 계산되므로 비어 있을 수 있다. 연간 이자 증가는 항상 채운다.
    """

    __tablename__ = "refi_cache"
    __table_args__ = (UniqueConstraint("reit_id", "as_of", "shift_pct"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    reit_id: Mapped[int] = mapped_column(ForeignKey("reit.id", ondelete="CASCADE"), index=True)
    as_of: Mapped[date] = mapped_column(Date)  # 기준금리를 읽은 날
    shift_pct: Mapped[Decimal] = mapped_column(Numeric(5, 2), server_default=text("0"))
    extra_interest_low: Mapped[Decimal] = mapped_column(MONEY)
    extra_interest_high: Mapped[Decimal] = mapped_column(MONEY)
    dps_low: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    dps_high: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    price_low: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    price_high: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    # 계산에 쓴 기준금리와 차입 목록. 화면에서 "이 가정으로 계산했다"를 보여 주는 근거다.
    assumptions: Mapped[dict[str, Any]] = mapped_column(JSONB)
    computed_at: Mapped[datetime] = _created_at()


class DebtExtraction(Base):
    """자금차입 공시 1건에서 LLM이 읽어 낸 차입 조건(금리, 차입기관 등)과 그 검증 결과. 사람이 확인하기 전에는 debt에 쓰지 않는다."""

    __tablename__ = "debt_extraction"
    __table_args__ = (
        UniqueConstraint("disclosure_id"),
        CheckConstraint("status IN ('pending', 'approved', 'rejected', 'failed')", name="status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    disclosure_id: Mapped[int] = mapped_column(ForeignKey("disclosure.id", ondelete="CASCADE"))
    reit_id: Mapped[int] = mapped_column(ForeignKey("reit.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(10), server_default=text("'pending'"))
    model: Mapped[str] = mapped_column(String(60))
    prompt_version: Mapped[str] = mapped_column(String(20))
    source_text: Mapped[str] = mapped_column(Text)  # 모델에 준 공시 원문. 근거 문장을 이 글에서 찾는다
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))  # 읽어 낸 차입(들)과 근거 문장
    checks: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))  # 근거 문장이 원문에 있는지, 숫자가 맞는지
    usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))  # 토큰 사용량
    error: Mapped[str | None] = mapped_column(Text)
    review_note: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created_at()


class OwnershipEntity(Base):
    """지분 그래프의 점: 상장 리츠, 주주, 자리츠, 펀드, 해외 법인, 자산. Neo4j 그래프는 이 표와 ownership_edge에서 다시 만든다."""

    __tablename__ = "ownership_entity"
    __table_args__ = (
        CheckConstraint("kind IN ('reit', 'holder', 'subsidiary', 'fund', 'company', 'asset')", name="kind"),
        CheckConstraint("origin IN ('dart', 'curated')", name="origin"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # 상장 리츠는 "reit:<고유번호>", 나머지는 "name:<띄어쓰기와 (주)를 뺀 이름>"이라 서로 다른 리츠의 공시에 나온 같은 회사가 한 점으로 합쳐진다.
    key: Mapped[str] = mapped_column(String(160), unique=True)
    name: Mapped[str] = mapped_column(Text)  # 공시에 적힌 이름
    label: Mapped[str | None] = mapped_column(Text)  # 그림에 쓸 짧은 이름
    kind: Mapped[str] = mapped_column(String(12))
    reit_id: Mapped[int | None] = mapped_column(ForeignKey("reit.id"), unique=True)  # 이 점이 상장 리츠 자신이면 그 리츠
    # 이 점의 차입을 찾을 리츠(debt.matched_assets가 debt_match와 겹치는 비연결 look-through 차입을 이 점의 차입으로 본다).
    debt_reit_id: Mapped[int | None] = mapped_column(ForeignKey("reit.id"))
    debt_match: Mapped[list[str]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    # 공시의 요약재무정보. 원 단위, 천원 표를 곱해 옮긴다.
    total_assets_krw: Mapped[int | None] = mapped_column(BigInteger)
    liabilities_krw: Mapped[int | None] = mapped_column(BigInteger)
    financials_as_of: Mapped[date | None] = mapped_column(Date)
    financials_evidence: Mapped[str | None] = mapped_column(Text)
    rcept_no: Mapped[str | None] = mapped_column(String(14))  # 이 점을 설명하는 공시
    note: Mapped[str | None] = mapped_column(Text)
    origin: Mapped[str] = mapped_column(String(10))
    created_at: Mapped[datetime] = _created_at()


class OwnershipEdge(Base):
    """owner가 owned의 지분을 share만큼 가진다. share는 비율(0.4625 = 46.25%)이고 기준(basis)은 아래와 같다.

    shares: 발행주식 수 기준(OpenDART 최대주주, 타법인 출자 현황). units: 펀드 전체 좌수 기준(사업보고서 주석과 같은 기준).
    종류가 다른 좌수(제1종, 제3종 등)는 권리가 달라 좌수 비율이 경제적 지분과 같지 않을 수 있다. asset: 펀드가 자산을 통째로 가진 연결(100%).
    """

    __tablename__ = "ownership_edge"
    __table_args__ = (
        UniqueConstraint("owner_id", "owned_id"),
        CheckConstraint("share > 0 AND share <= 1", name="share"),
        CheckConstraint("owner_id <> owned_id", name="not_self"),
        CheckConstraint("basis IN ('shares', 'units', 'asset')", name="basis"),
        CheckConstraint("origin IN ('dart', 'curated')", name="origin"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("ownership_entity.id", ondelete="CASCADE"), index=True)
    owned_id: Mapped[int] = mapped_column(ForeignKey("ownership_entity.id", ondelete="CASCADE"), index=True)
    share: Mapped[Decimal] = mapped_column(Numeric(9, 6))
    basis: Mapped[str] = mapped_column(String(8))
    as_of: Mapped[date | None] = mapped_column(Date)
    origin: Mapped[str] = mapped_column(String(10))  # dart: OpenDART 표를 그대로 옮김. curated: 사람이 공시 원문에서 확인해 적음(덮어쓰지 않는다)
    rcept_no: Mapped[str | None] = mapped_column(String(14))
    evidence: Mapped[str | None] = mapped_column(Text)  # 원문에서 가져온 근거 줄(여러 줄이면 줄바꿈으로 구분)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created_at()


EMBEDDING_DIM = 1024  # BGE-M3 dense


class Chunk(Base):
    """공시 원문을 목차 단위 문단으로 자른 조각(근거 Q&A의 검색 대상). embedding은 BGE-M3 dense 벡터(정규화, 코사인 거리).

    ordinal은 한 공시 안에서의 순서, section은 그 조각이 속한 목차 경로라서 원문 위치를 다시 찾을 수 있다.
    """

    __tablename__ = "chunk"
    __table_args__ = (
        UniqueConstraint("disclosure_id", "ordinal"),
        Index("ix_chunk_embedding", "embedding", postgresql_using="hnsw", postgresql_with={"m": 16, "ef_construction": 64}, postgresql_ops={"embedding": "vector_cosine_ops"}),
        Index("ix_chunk_text_trgm", "text", postgresql_using="gin", postgresql_ops={"text": "gin_trgm_ops"}),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    disclosure_id: Mapped[int] = mapped_column(ForeignKey("disclosure.id", ondelete="CASCADE"), index=True)
    reit_id: Mapped[int] = mapped_column(ForeignKey("reit.id"), index=True)  # 검색을 리츠로 좁히려고 disclosure에서 옮겨 둔 값
    ordinal: Mapped[int] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model: Mapped[str | None] = mapped_column(String(60))
    created_at: Mapped[datetime] = _created_at()


class QaLog(Base):
    """Q&A 한 번의 기록: 질문, 어떤 도구를 불렀는지, 답과 근거, 토큰과 비용. 하루 비용 상한과 평가(Faithfulness)에 쓴다."""

    __tablename__ = "qa_log"
    __table_args__ = (CheckConstraint("status IN ('ok', 'blocked', 'limit', 'error')", name="status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = _created_at()
    question: Mapped[str] = mapped_column(Text)
    reit_id: Mapped[int | None] = mapped_column(ForeignKey("reit.id"))
    status: Mapped[str] = mapped_column(String(8))  # ok, blocked(권유 요청 등 답하지 않음), limit(하루 한도), error
    source: Mapped[str] = mapped_column(String(8), server_default=text("'app'"))  # app(화면, 터미널), eval(평가: 하루 비용 한도에 넣지 않는다)
    answer: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(String(40))
    steps: Mapped[int] = mapped_column(SmallInteger, server_default=text("0"))
    history_turns: Mapped[int] = mapped_column(SmallInteger, server_default=text("0"))  # 함께 보낸 앞선 대화(질문과 답 한 쌍) 수. 0이면 첫 질문
    input_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    cache_read_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    cache_write_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 4), server_default=text("0"))
    tools: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    sources: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    warnings: Mapped[list[str]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    error: Mapped[str | None] = mapped_column(Text)

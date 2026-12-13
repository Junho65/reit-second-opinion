"""편입 자산의 감정가(asset.appraisal_value, asset.appraisal_detail)를 채운다.

  python -m app.appraisals            표의 값을 DB에 채운다
  python -m app.appraisals --verify   근거 줄이 공시 원문에 그대로 있는지 다시 대조한다(네트워크, OpenDART 키)

리츠가 낸 취득 공시(거래소 서식 "부동산투자회사 부동산 취득")와 주요사항보고서(유형자산양수결정)에는 감정가가 없다.
주요사항보고서의 "외부평가"는 회계법인이 낸 양수가액 적정성 의견이고 금액이 아니다. 감정가는 리츠가 편입 앞뒤에 낸
투자설명서의 감정평가 표에 있어서, 원문을 읽어 아래 표에 옮겨 적었다(2026-11-26, AI 코딩 도구로 옮기고 작성자가 값을 확인). 값마다
원문에서 그대로 가져온 근거 줄(evidence)을 붙인다. 근거 줄은 app.ownership.curated와 같이 표의 칸 구분을 '|'로 맞춘 글이다.

감정평가가 두 곳이면(이해관계자에게서 사는 거래는 부동산투자회사법 제30조 제3항에 따라 두 곳에서 받는다) 두 값의
평균을 감정가로 쓰고, 기관별 값은 appraisal_detail에 남긴다. 평균은 이 서비스가 낸 값이라 원문에는 없다. 금액은 원문
단위인 백만원으로 적는다. 공시 추출(app.filings)은 이 두 열을 건드리지 않는다.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Asset, Reit

DART_VIEW = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo={}"


@dataclass(frozen=True)
class Opinion:
    """감정평가 한 건."""

    firm: str  # 감정평가법인
    value_million_krw: int
    as_of: str  # 가격 기준일 'YYYY-MM-DD'
    side: str | None = None  # 매수자 측 | 매도자 측(원문에 적혀 있을 때만)


@dataclass(frozen=True)
class Appraisal:
    reit: str  # reit.name
    asset: str  # asset.name
    opinions: tuple[Opinion, ...]
    source: str  # 감정평가 표가 실린 문서
    rcept_no: str  # 그 문서의 OpenDART 접수번호
    filed_at: str  # 그 문서의 접수일 'YYYY-MM-DD'
    source_name: str  # 그 문서에 적힌 자산 이름(asset.name과 다를 수 있다)
    evidence: tuple[str, ...]  # 그 문서에서 그대로 가져온 근거 줄. --verify가 원문에서 다시 찾는다
    note: str = ""  # 표를 고치는 사람을 위한 설명. 화면에는 보이지 않는다

    @property
    def value_million_krw(self) -> Decimal:
        """감정가: 감정평가가 여럿이면 평균."""
        return sum((Decimal(o.value_million_krw) for o in self.opinions), Decimal(0)) / len(self.opinions)

    @property
    def value_krw(self) -> Decimal:
        return (self.value_million_krw * 1_000_000).quantize(Decimal("0.01"))  # asset.appraisal_value는 소수 둘째 자리까지다

    def detail(self) -> dict[str, Any]:
        """asset.appraisal_detail에 넣는 값. 화면과 Q&A가 출처와 기관별 값을 보여 줄 때 읽는다."""
        return {
            "method": "mean" if len(self.opinions) > 1 else "single",
            "opinions": [
                {"firm": o.firm, "value": o.value_million_krw * 1_000_000, "as_of": o.as_of, "side": o.side} for o in self.opinions
            ],
            "source": {
                "title": self.source,
                "rcept_no": self.rcept_no,
                "filed_at": self.filed_at,
                "url": DART_VIEW.format(self.rcept_no),
                "asset_name": self.source_name,
                "evidence": list(self.evidence),
            },
            "note": self.note or None,
        }


APPRAISALS: tuple[Appraisal, ...] = (
    Appraisal(
        "한화리츠",
        "장교동 한화빌딩",
        (Opinion("경일감정평가법인", 808_000, "2024-05-02"), Opinion("대일감정평가법인", 808_200, "2024-05-02")),
        source="한화리츠 투자설명서(집합투자증권)",
        rcept_no="20240924000004",
        filed_at="2024-09-24",
        source_name="장교동 한화빌딩",
        evidence=("최근일자 감평가액(백만원)|808,000(2024.05.02, 경일감정평가법인)808,200(2024.05.02, 대일감정평가법인)",),
        note="매도인 한화생명이 이해관계자라 두 곳에서 평가받았고, 낮은 값(경일, 8,080억)으로 샀다(한화리츠 투자설명서 2026-09-04)",
    ),
    Appraisal(
        "SK리츠",
        "SK플래닛판교사옥",
        (Opinion("경일감정평가법인", 360_700, "2025-08-22"),),
        source="SK리츠 투자설명서",
        rcept_no="20260922000011",
        filed_at="2026-09-22",
        source_name="SK-P타워",
        evidence=("[매입 시점 당시 투자부동산 감정평가내역]", "SK-P타워|360,700|360,700|2025.08.22|경일감정평가법인"),
        note="표의 열은 매입금액, 감정평가금액, 기준일, 감정평가기관이다. 2026-06-30 가치추정 컨설팅 3,830억은 매입 뒤라 쓰지 않는다",
    ),
    Appraisal(
        "삼성FN리츠",
        "삼성생명 잠실빌딩",
        (
            Opinion("대화감정평가법인", 207_900, "2025-11-30", side="매수자 측"),
            Opinion("대일감정평가법인", 208_420, "2025-11-30", side="매도자 측"),
        ),
        source="삼성FN리츠 투자설명서",
        rcept_no="20260316000015",
        filed_at="2026-03-16",
        source_name="삼성생명 잠실빌딩",
        evidence=(
            "감정평가액|207,900백만원(2025.11.30, 대화감정평가법인)208,420백만원(2025.11.30, 대일감정평가법인)",
            "감정평가법인 2개사 대일감정평가법인(매도자측, 삼성생명) 및 대화감정평가법인(매수자측, 삼성FN리츠)이 평가한 감정평가액 중 "
            "낮은 값을 거래가격으로 정합니다.",
        ),
        note="매도인 삼성생명이 이해관계자라 두 곳에서 평가받았고, 낮은 값(대화, 2,079억)을 거래가격으로 정했다",
    ),
    Appraisal(
        "한화리츠",
        "이마트타워",
        (Opinion("중앙감정평가법인", 370_000, "2026-03-18"),),
        source="한화리츠 투자설명서",
        rcept_no="20260904000003",
        filed_at="2026-09-04",
        source_name="오렌지센터",
        evidence=(
            "최근에는 순화동 소재 오렌지센터를 매입하였으며, 2026년 06월 05일 감정평가액 3,700억원(2026년 03월 18일, 중앙감평) 대비 "
            "낮은 3,500억원에 매입하였습니다.",
        ),
        note="공시의 이마트타워(오렌지센터). 표에는 매입 시점 감정평가로, 다른 문단에는 가치추정 감정평가컨설팅으로 적혀 있다",
    ),
    Appraisal(
        "삼성FN리츠",
        "에이원타워 당산",
        (Opinion("경일감정평가법인", 163_500, "2026-07-31"),),
        source="삼성FN리츠 투자설명서(집합투자증권)",
        rcept_no="20260921000061",
        filed_at="2026-09-21",
        source_name="에프엔타워 당산",
        evidence=(
            "에프엔타워 당산|부동산|1,630억원|서울특별시 영등포구 당산동4가 38-1(토지 및 건물)|1,635억원 (주5)|100.0%",
            "주5) 에프엔타워 당산에 대한 감정평가 기준 시점은 2026년 7월 31일이며, 경일감정평가법인에서 실시하였습니다.",
        ),
        note="공개입찰로 산 자산이다. 매입가 1,630억은 2026-07-07 이사회에서 정했고, 감정 기준일은 매매계약일(2026-07-31)이다. "
        "같은 문서의 취득 시점 감정평가 표에서 투자시점 칸은 비어 있다",
    ),
)


def validate(table: Sequence[Appraisal] = APPRAISALS) -> None:
    """표 자체의 모순을 잡는다: 같은 자산을 두 번 적거나, 평가나 근거 줄이 없거나, 날짜나 접수번호의 꼴이 틀린 경우."""
    seen: set[tuple[str, str]] = set()
    for item in table:
        key = (item.reit, item.asset)
        if key in seen:
            raise ValueError(f"같은 자산이 두 번 있다: {item.reit} {item.asset}")
        seen.add(key)
        if not item.opinions:
            raise ValueError(f"감정평가가 없다: {item.reit} {item.asset}")
        if not item.evidence or not all(line.strip() for line in item.evidence):
            raise ValueError(f"근거 줄이 없다: {item.reit} {item.asset}")
        if not re.fullmatch(r"\d{14}", item.rcept_no):
            raise ValueError(f"접수번호가 14자리 숫자가 아니다: {item.rcept_no}")
        date.fromisoformat(item.filed_at)
        for opinion in item.opinions:
            date.fromisoformat(opinion.as_of)
            if opinion.value_million_krw <= 0:
                raise ValueError(f"감정가가 0 이하다: {item.reit} {item.asset} {opinion.firm}")


def verify(table: Sequence[Appraisal] = APPRAISALS, *, key: str | None = None, fetcher: Any = None) -> list[str]:
    """근거 줄 가운데 공시 원문에서 찾지 못한 것의 설명. 비어 있으면 모두 원문에 있다."""
    from app.ownership.curated import normalized_text
    from app.sources import opendart
    from app.sources.http import fetch

    texts: dict[str, str] = {}
    problems = []
    for item in table:
        if item.rcept_no not in texts:
            texts[item.rcept_no] = normalized_text(opendart.document_lines(item.rcept_no, key=key, fetcher=fetcher or fetch))
        for line in item.evidence:
            if line not in texts[item.rcept_no]:
                problems.append(f"{item.reit} {item.asset}: 공시 {item.rcept_no}에서 찾지 못함: {line}")
    return problems


@dataclass(frozen=True)
class ApplyResult:
    appraisal: Appraisal
    status: str  # set | unchanged | no_asset


def apply_appraisals(session: Session, table: Sequence[Appraisal] = APPRAISALS) -> list[ApplyResult]:
    """표의 자산마다 감정가와 그 근거를 채운다. 여러 번 돌려도 같다. DB에 아직 없는 자산은 건너뛴다.

    감정가를 바꾸면 valuation_cache의 감정가 위치(appraisal_percentile)가 낡으니 계산(app.valuation_batch)을 다시 돌린다.
    """
    results = []
    for item in table:
        asset = session.scalar(
            select(Asset).join(Reit, Asset.reit_id == Reit.id).where(Reit.name == item.reit, Asset.name == item.asset)
        )
        if asset is None:
            results.append(ApplyResult(item, "no_asset"))
            continue
        value, detail = item.value_krw, item.detail()
        if asset.appraisal_value is not None and Decimal(asset.appraisal_value) == value and asset.appraisal_detail == detail:
            results.append(ApplyResult(item, "unchanged"))
            continue
        asset.appraisal_value = value
        asset.appraisal_detail = detail
        results.append(ApplyResult(item, "set"))
    return results


STATUS_TEXT = {
    "set": "채움(계산을 다시 돌려야 감정가 위치가 맞는다)",
    "unchanged": "이미 같은 값",
    "no_asset": "자산이 DB에 없다(공시 추출 전)",
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="편입 자산의 감정가를 투자설명서에서 읽은 표대로 채운다(asset.appraisal_value)")
    parser.add_argument("--verify", action="store_true", help="근거 줄이 공시 원문에 그대로 있는지 대조한다(DB를 쓰지 않는다)")
    args = parser.parse_args(argv)
    validate()

    if args.verify:
        problems = verify()
        for problem in problems:
            print(f"  {problem}")
        print(f"근거 줄 {sum(len(item.evidence) for item in APPRAISALS)}개 중 원문에서 못 찾은 것 {len(problems)}개")
        return 1 if problems else 0

    from app.db import make_engine

    with Session(make_engine()) as session, session.begin():
        results = apply_appraisals(session)
    for result in results:
        item = result.appraisal
        print(f"  {item.reit} {item.asset}: {item.value_million_krw / 100:,.1f}억 원 ({len(item.opinions)}곳) {STATUS_TEXT[result.status]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

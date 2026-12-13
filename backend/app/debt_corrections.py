"""공시 원문을 다시 읽어 차입 목록(debt)의 빈 곳과 낡은 곳을 고친다.

  python -m app.debt_corrections            표대로 DB의 차입을 고친다
  python -m app.debt_corrections --verify   근거 줄이 공시 원문(첨부 감사보고서 포함)에 그대로 있는지 다시 대조한다(네트워크, OpenDART 키)

일괄 적재한 차입 목록(app.ingest.debts)에는 만기나 금리가 빠진 차입이 있고, 그 기준일 뒤에 갚거나 연장한 차입도 그대로 남아 있다.
차환 후 배당 계산은 만기를 모르는 차입을 빼고, 금리를 모르면 이자 증가를 추정하지 못한다. 그래서 사업보고서·분기보고서
(차입금 주석은 첨부 감사보고서에만 있는 경우가 많다), 자금차입 공시와 그 정정 공시를 다시 읽어 아래 표에 적었다(2026-11-26,
AI 코딩 도구로 옮기고 작성자가 값을 확인). 고침마다 원문에서 그대로 가져온 근거 줄을 붙인다. 근거 줄은 app.ownership.curated와 같이 표의 칸 구분을
'|'로 맞춘 글이다.

고침은 세 가지다.
- Fill: 빠진 만기, 금리, 가산금리, 기준금리를 채운다. 값 없이 근거와 설명만 적으면 "원문을 다시 확인했고 값은 그대로 둔다"는 기록이다.
- Link: 기준일 뒤의 자금차입 공시(사람이 승인해 덧붙인 행)가 이 차입을 갚거나 연장했다(superseded_by_id). 목록에 이미 든
  차입을 그 공시나 정정 공시가 다시 덧붙여 두 번 세는 경우도 일괄 적재 행을 공시의 행에 잇는다.
- Repaid: 기준일 뒤에 갚았는데 그 돈을 대신한 차입이 없다(repaid_on).

일괄 적재 행은 다시 적재하면 지워지고 새로 만들어지므로 행 번호가 아니라 (파일, 대주, 금액, 기준일)로 찾고, 승인한 공시의 행은
(접수번호, 몇 번째 차입)으로 찾는다. 다시 적재한 뒤에는 이 모듈을 다시 돌려야 고침이 되살아난다. 여러 번 돌려도 같다.
표에서 고침을 지워도 이미 바꾼 값은 되돌리지 않는다(다시 적재하면 원래 값으로 돌아간다). 고친 내용과 근거는 debt.corrections에
남겨 화면(차환 후 배당의 "공시 원문으로 다시 읽은 차입")이 보여 준다. 고친 뒤에는 차환 계산(app.refi_batch)을 다시 돌린다.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Mapping, Sequence, Union

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.filings import DART_VIEW
from app.ingest.debts import IMPORT_PREFIX
from app.models import Debt, DebtExtraction, Disclosure, Reit
from app.refi_inputs import label

D = Decimal


@dataclass(frozen=True)
class Listed:
    """일괄 적재 목록의 행: 원본 파일, 대주(없으면 None), 금액(백만원, 없으면 None), 기준일로 찾는다."""

    file: str
    lender: str | None
    amount_million_krw: str | None
    snapshot: str
    maturity: str | None = None  # 같은 (파일, 대주, 금액, 기준일)의 행이 둘 이상일 때만 만기로 가른다

    def describe(self) -> str:
        amount = "금액 없음" if self.amount_million_krw is None else f"{D(self.amount_million_krw):,}백만원"
        lender = "대주 없음" if self.lender is None else self.lender
        return f"{self.file} {lender} {amount} 기준일 {self.snapshot}" + (f" 만기 {self.maturity}" if self.maturity else "")


@dataclass(frozen=True)
class Filed:
    """승인한 자금차입 공시에서 만든 행: 그 공시의 접수번호와 몇 번째 차입(0부터)인지로 찾는다."""

    rcept_no: str
    tranche: int = 0

    def describe(self) -> str:
        return f"공시 {self.rcept_no}의 {self.tranche + 1}번째 차입"


Row = Union[Listed, Filed]


@dataclass(frozen=True)
class Source:
    rcept_no: str
    title: str
    filed_at: str
    evidence: tuple[str, ...]  # 그 공시에서 그대로 가져온 근거 줄. --verify가 원문에서 다시 찾는다

    def record(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "rcept_no": self.rcept_no,
            "filed_at": self.filed_at,
            "url": DART_VIEW.format(self.rcept_no),
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class Fill:
    reit: str
    row: Row
    values: Mapping[str, Any]  # FIELDS의 열 -> 새 값. 비어 있으면 확인 기록만 남긴다
    as_of: str  # 값이 가리키는 시점(보고서 기준일, 또는 그 값을 적은 공시의 접수일)
    sources: tuple[Source, ...]
    note: str = ""

    kind = "fill"


@dataclass(frozen=True)
class Link:
    reit: str
    row: Row  # 갚거나 연장돼 더는 남아 있지 않은 차입
    new: Filed  # 그것을 대신한 차입
    sources: tuple[Source, ...]
    note: str = ""

    kind = "link"


@dataclass(frozen=True)
class Repaid:
    reit: str
    row: Row
    on: str  # 갚은 날. 원문에 날짜가 없으면 상환을 확인한 보고서의 기준일(그날까지는 갚았다)
    sources: tuple[Source, ...]
    note: str = ""

    kind = "repaid"


Correction = Union[Fill, Link, Repaid]

# Fill이 바꿀 수 있는 열과 그 값의 꼴
FIELDS: dict[str, type] = {
    "maturity_date": date,
    "rate_pct": Decimal,
    "spread_pct": Decimal,
    "benchmark_index": str,
    "rate_type": str,
    "rate_as_of": date,
    "lender": str,
}
RATE_TYPES = ("fixed", "floating", "discount")

# 근거로 쓴 공시: 접수번호 -> (제목, 접수일)
FILINGS: dict[str, tuple[str, str]] = {
    "20260528000669": ("신한알파리츠 사업보고서 (2026.03)", "2026-05-28"),
    "20260311004577": ("이리츠코크렙 사업보고서 (2025.12)", "2026-03-11"),
    "20260316001128": ("NH올원리츠 사업보고서 (2025.12)", "2026-03-16"),
    "20260511800773": ("NH올원리츠 부동산투자회사 자금차입", "2026-05-11"),
    "20261102800658": ("NH올원리츠 [기재정정]부동산투자회사 자금차입", "2026-11-02"),
    "20261109800441": ("NH올원리츠 수시공시의무관련사항(공정공시)", "2026-11-09"),
    "20260911000433": ("NH올원리츠 사업보고서 (2026.06)", "2026-09-11"),
    "20261116001637": ("NH올원리츠 반기보고서 (2026.09)", "2026-11-16"),
    "20250304800835": ("케이탑리츠 부동산투자회사 자금차입", "2025-03-04"),
    "20260312001183": ("케이탑리츠 사업보고서 (2025.12)", "2026-03-12"),
    "20260304801309": ("케이탑리츠 부동산투자회사 자금차입", "2026-03-04"),
    "20260320801512": ("케이탑리츠 부동산투자회사 자금차입", "2026-03-20"),
    "20260609800414": ("케이탑리츠 부동산투자회사 자금차입", "2026-06-09"),
    "20260728800740": ("케이탑리츠 [기재정정]부동산투자회사 자금차입", "2026-07-28"),
    "20260804800294": ("케이탑리츠 부동산투자회사 자금차입", "2026-08-04"),
    "20260804800309": ("케이탑리츠 부동산투자회사 자금차입", "2026-08-04"),
    "20261002801089": ("케이탑리츠 [기재정정]부동산투자회사 자금차입", "2026-10-02"),
    "20261111000286": ("케이탑리츠 분기보고서 (2026.09)", "2026-11-11"),
    "20231114000625": ("미래에셋글로벌리츠 [기재정정]투자설명서(집합투자증권)", "2023-11-14"),
    "20260708800534": ("미래에셋글로벌리츠 [기재정정]부동산투자회사 자금차입", "2026-07-08"),
    "20261022000450": ("KB스타리츠 사업보고서 (2026.07)", "2026-10-22"),
    "20260413001897": ("KB스타리츠 [기재정정]증권신고서(집합투자증권-회사형)", "2026-04-13"),
    "20260917800511": ("코람코라이프인프라리츠 [기재정정]부동산투자회사 자금차입", "2026-09-17"),
    "20260519800536": ("한화리츠 부동산투자회사 자금차입", "2026-05-19"),
    "20260604800520": ("한화리츠 부동산투자회사 자금차입", "2026-06-04"),
    "20260903800649": ("한화리츠 [기재정정]부동산투자회사 자금차입", "2026-09-03"),
    "20260928800465": ("디앤디플랫폼리츠 [기재정정]부동산투자회사 자금차입", "2026-09-28"),
}


def src(rcept_no: str, *evidence: str) -> Source:
    title, filed_at = FILINGS[rcept_no]
    return Source(rcept_no, title, filed_at, tuple(evidence))


def floating(spread: str, benchmark: str = "CD_91D", **extra: Any) -> dict[str, Any]:
    return {"spread_pct": D(spread), "benchmark_index": benchmark, "rate_type": "floating", **extra}


def fixed(maturity: str, rate: str) -> dict[str, Any]:
    return {"maturity_date": date.fromisoformat(maturity), "rate_pct": D(rate), "rate_type": "fixed"}


# --- 신한알파리츠: 사업보고서(2026.03) 차입금 표에 가산금리와 기준금리가 있다(금액 단위 천원) ---------------------

SHINHAN = "신한알파리츠"
SHINHAN_FILE = "신한알파리츠_secured_loan.json"
SHINHAN_NOTE = (
    "일괄 적재 목록에 가산금리와 기준금리가 빠져 있었다. 차입금 표에서 이 행들은 이자율 칸이 비어 있고, 기준이자율 칸이 CD 91일물, "
    "기준이자율 조정 칸(예: 0.0175 = 1.75%)이 거기에 더하는 가산금리다"
)
SHINHAN_HEADER = "차입처|차입금, 만기|차입금, 이자율|차입금, 기준이자율|차입금, 기준이자율 조정|차입금(사채 포함)"
_SHINHAN_ROWS = (  # (대주, 금액(백만원), 같은 행이 둘일 때 가를 만기, 가산금리, 근거 줄)
    ("리치게이트와이에스㈜", "45000", None, "1.75", "삼성화재 역삼_장기차입금1|리치게이트와이에스㈜|2027-03-11|CD 91일물|0.0175|45,000,000"),
    ("신한캐피탈㈜", "25000", None, "1.75", "삼성화재 역삼_장기차입금2|신한캐피탈㈜|2027-03-11|CD 91일물|0.0175|25,000,000"),
    ("㈜아이비케이캐피탈", "32500", None, "1.75", "삼성화재 역삼_장기차입금3|㈜아이비케이캐피탈|2027-03-11|CD 91일물|0.0175|32,500,000"),
    ("㈜신한은행", "41000", None, "1.25", "GS건설 서초_장기차입금1|㈜신한은행|2027-06-27|CD 91일물|0.0125|41,000,000"),
    ("수협은행", "30000", None, "1.25", "GS건설 서초_장기차입금2|수협은행|2027-06-27|CD 91일물|0.0125|30,000,000"),
    # 같은 대주, 금액, 기준일의 고정금리 차입(만기 2027-06-25)이 따로 있어 만기로 가른다
    ("농협은행㈜", "30000", "2027-06-27", "1.25", "GS건설 서초_장기차입금3|농협은행㈜|2027-06-27|CD 91일물|0.0125|30,000,000"),
    ("㈜국민은행", "30000", None, "1.25", "GS건설 서초_장기차입금4|㈜국민은행|2027-06-27|CD 91일물|0.0125|30,000,000"),
    ("㈜신한은행", "70000", None, "1.8", "그레이츠 청계 및 HSBC빌딩_장기차입금 1|㈜신한은행|2028-12-01|CD 91일물|0.0180|70,000,000"),
    ("수협은행", "33300", None, "1.8", "그레이츠 청계 및 HSBC빌딩_장기차입금 2|수협은행|2028-12-01|CD 91일물|0.0180|33,300,000"),
    ("광주은행", "10000", None, "1.8", "그레이츠 청계 및 HSBC빌딩_장기차입금 3|광주은행|2028-12-01|CD 91일물|0.0180|10,000,000"),
    ("제주은행", "9500", None, "1.8", "그레이츠 청계 및 HSBC빌딩_장기차입금 4|제주은행|2028-12-01|CD 91일물|0.0180|9,500,000"),
    ("㈜하나은행", "57200", None, "1.8", "그레이츠 청계 및 HSBC빌딩_장기차입금 5|㈜하나은행|2028-12-01|CD 91일물|0.0180|57,200,000"),
)
SHINHAN_FILLS = tuple(
    Fill(
        SHINHAN,
        Listed(SHINHAN_FILE, lender, amount, "2026-03-31", maturity),
        floating(spread),
        "2026-03-31",
        (src("20260528000669", line, SHINHAN_HEADER),),
        SHINHAN_NOTE,
    )
    for lender, amount, maturity, spread, line in _SHINHAN_ROWS
)

# --- 이리츠코크렙: 8개 대주가 한 약정(시설자금, CD 91일물 + 1.70%, 2027-05-07 만기일시상환)이다 -----------------------

KOCREF_LINE = (
    "㈜우리은행|시설자금|55,000,000,000|55,000,000,000|CD 91일물+ 1.70%|2027-05-07|만기일시상환|㈜국민은행|50,000,000,000|"
    "50,000,000,000|㈜아이엠뱅크|30,000,000,000|30,000,000,000|㈜신한은행|30,000,000,000|30,000,000,000|㈜경남은행|20,000,000,000|"
    "20,000,000,000|㈜광주은행|20,000,000,000|20,000,000,000|㈜전북은행|30,000,000,000|30,000,000,000|중국건설은행|45,000,000,000|"
    "45,000,000,000|㈜국민은행|45,000,000,000|45,000,000,000|5.50%"
)
KOCREF_FILLS = tuple(
    Fill(
        "이리츠코크렙",
        Listed("이리츠코크렙_secured_loan.json", lender, amount, "2025-12-31"),
        floating("1.7"),
        "2025-12-31",
        (src("20260311004577", KOCREF_LINE),),
        "일괄 적재 목록에 가산금리와 기준금리가 빠져 있었다. 차입금 표에서 대주 8곳이 한 금리 칸(CD 91일물+ 1.70%)을 함께 쓴다",
    )
    for lender, amount in (
        ("㈜우리은행", "55000"),
        ("㈜국민은행", "50000"),
        ("㈜아이엠뱅크", "30000"),
        ("㈜신한은행", "30000"),
        ("㈜경남은행", "20000"),
        ("㈜광주은행", "20000"),
        ("㈜전북은행", "30000"),
        ("중국건설은행(주)", "45000"),
    )
)

# --- NH올원리츠: 일괄 적재 목록에는 만기와 금리가 없다. 사업보고서(2025.12) 첨부 감사보고서의 차입금 표(단위 천원) ----------------

NH = "NH올원리츠"
NH_FILE = "NH올원리츠_secured_loan.json"
NH_NOTE = (
    "일괄 적재 목록에 만기와 금리가 빠져 있었다. 첨부 감사보고서의 차입금 표에서 대주별 행을 합쳐 읽었다. 표의 연이자율 칸에 "
    "기준금리 없이 숫자 하나만 있고, 공정공시(2026-11-09)가 대출이 모두 고정금리라고 적어 고정금리로 봤다"
)
NH_FIXED_LINE = "대출은 전체 고정금리(가중평균 4.22%)입니다."
NH_FIXED = src("20261109800441", NH_FIXED_LINE)


def nh(lender: str, amount: str) -> Listed:
    return Listed(NH_FILE, lender, amount, "2025-12-31")


NH_FILLS = (
    Fill(
        NH,
        nh("농협은행㈜ 외 2곳", "177000"),
        fixed("2028-04-03", "4.00"),
        "2025-12-31",
        (
            src(
                "20260316001128",
                "농협은행㈜|2025-02-03|2028-04-03|4.00%|65,000,000|65,000,000|케이비증권(주)(주1)|2025-02-03|2028-04-03|4.00%|"
                "75,000,000|75,000,000|케이비증권(주)(주2)|2025-02-03|2028-04-03|4.00%|37,000,000|37,000,000",
            ),
            NH_FIXED,
        ),
        NH_NOTE,
    ),
    Fill(
        NH,
        nh("농협은행㈜ 외 2곳 (2)", "93000"),
        fixed("2027-04-28", "4.00"),
        "2025-12-31",
        (
            src(
                "20260316001128",
                "엔에이치투자증권(주)(주3)|2025-02-28|2027-04-28|4.00%|68,000,000|68,000,000|농협은행|2025-02-28|2027-04-28|4.00%|"
                "20,000,000|20,000,000|영등포농업협동조합|2025-02-28|2027-04-28|4.00%|5,000,000|5,000,000",
            ),
            NH_FIXED,
        ),
        NH_NOTE,
    ),
    Fill(
        NH,
        nh("한국산업은행 외 3곳", "60200"),
        fixed("2026-11-24", "3.7093"),
        "2025-12-31",
        (
            src(
                "20260316001128",
                "한국산업은행|2025-11-24|2026-11-24|3.30%|30,000,000|-|신한은행|2025-11-24|2026-11-24|4.00%|20,200,000|아이엠뱅크|"
                "2025-11-24|2026-11-24|4.00%|5,000,000|전북은행|2025-11-24|2026-11-24|4.70%|5,000,000",
            ),
            src("20261109800441", NH_FIXED_LINE, "11월 만기인 도지물류센터 대출은 2년 만기 리파이낸싱을 추진 중입니다."),
        ),
        NH_NOTE + ". 금리는 대주 4곳(300억 3.30%, 202억 4.00%, 50억 4.00%, 50억 4.70%)의 금액 가중평균으로 이 서비스가 계산했다. "
        "만기(2026-11-24)가 지나 지금 계산에는 들어가지 않고, 리파이낸싱 조건은 아직 공시되지 않았다",
    ),
    Fill(
        NH,
        nh("(주)우리은행", "27900"),
        fixed("2027-08-19", "3.89"),
        "2025-12-31",
        (
            src("20260316001128", "(주)우리은행|2022-08-19|2027-08-19|3.89%|27,900,000|27,900,000"),
            NH_FIXED,
            src("20260911000433", "(주)우리은행|2025-08-19|2027-08-19|4.81%|27,900,000|27,900,000"),
        ),
        NH_NOTE + ". 그 뒤의 사업보고서(2026.06)는 같은 차입을 대출일 2025-08-19, 금리 4.81%로 적어 이 표(대출일 2022-08-19, 3.89%)와 "
        "다르다. 기준일(2025-12-31)의 이 표를 따라 3.89%를 썼다",
    ),
    Fill(
        NH,
        nh("농협은행㈜ 외 3곳", "151000"),
        fixed("2027-05-14", "3.9351"),
        "2025-12-31",
        (
            src(
                "20260316001128",
                "농협은행(주)|2025-05-14|2027-05-14|3.40%|50,000,000|50,000,000|(주)국민은행|2025-05-14|2027-05-14|4.20%|50,000,000|"
                "50,000,000|수협은행|2025-05-14|2027-05-14|4.20%|26,000,000|26,000,000|농협손해보험(주)|2025-05-14|2027-05-14|4.20%|"
                "25,000,000|25,000,000",
            ),
            NH_FIXED,
        ),
        NH_NOTE + ". 금리는 대주 4곳(500억 3.40%, 500억 4.20%, 260억 4.20%, 250억 4.20%)의 금액 가중평균으로 이 서비스가 계산했다",
    ),
    Fill(
        NH,
        nh("농협캐피탈", "20000"),
        fixed("2027-05-14", "5.50"),
        "2025-12-31",
        (src("20260316001128", "엔에이치농협캐피탈(주)|2025-05-14|2027-05-14|5.50%|20,000,000|20,000,000"), NH_FIXED),
        NH_NOTE + ". 중순위 담보대출이다",
    ),
    Fill(
        NH,
        nh("농협손해보험(주) 외 8곳", "68500"),
        fixed("2027-04-25", "4.00"),
        "2025-12-31",
        (
            src(
                "20260316001128",
                "여수 수산업협동조합|2025-04-25|2027-04-25|4.00%|5,000,000|5,000,000|영광군 수산업협동조합|2025-04-25|2027-04-25|4.00%|"
                "5,000,000|5,000,000|완도금일수산업협동조합|2025-04-25|2027-04-25|4.00%|5,000,000|5,000,000|굴수하식수산업협동조합|"
                "2025-04-25|2027-04-25|4.00%|3,000,000|3,000,000|신안군 수산업협동조합|2025-04-25|2027-04-25|4.00%|3,000,000|3,000,000|"
                "수산업협동조합중앙회|2025-04-25|2027-04-25|4.00%|3,000,000|3,000,000|수협은행|2025-04-25|2027-04-25|4.00%|10,000,000|"
                "10,000,000|농협손해보험(주)|2025-04-25|2027-04-25|4.00%|24,500,000|24,500,000|(주)광주은행|2025-04-25|2027-04-25|4.00%|"
                "10,000,000|10,000,000",
            ),
            NH_FIXED,
        ),
        NH_NOTE,
    ),
    Fill(
        NH,
        nh("농협은행㈜ 외 3곳 (단기)", "85000"),
        fixed("2026-05-12", "5.50"),
        "2025-12-31",
        (
            src(
                "20260316001128",
                "엔에이치투자증권(주)|2025-05-13|2026-05-12|5.50%|35,000,000|35,000,000|키스에스에프제사십일차(주)|2025-05-13|2026-05-12|"
                "5.50%|50,000,000|50,000,000",
            ),
            NH_FIXED,
        ),
        NH_NOTE + ". 원문의 대주는 엔에이치투자증권(주)와 키스에스에프제사십일차(주)다",
    ),
)

NH_LINKS = (
    Link(
        NH,
        nh("농협은행㈜ 외 3곳 (단기)", "85000"),
        Filed("20261102800658"),
        (
            src("20260511800773", "차입금액(원)|85,000,000,000", "상환일|2028-05-15|2. 자금차입목적|주식담보대출 차환"),
            src("20261102800658", "2. 정정관련 공시서류제출일|2026-05-11|3. 정정사유|주식담보대출 일부 중도 상환"),
        ),
        "만기(2026-05-12)와 금액(850억)이 같은 주식담보대출 차환 공시(2026-05-11)가 이 차입을 갚았다고 봤다. "
        "그 공시의 가장 최근 정정(2026-11-02, 400억 중도 상환 뒤 450억)으로 잇는다",
    ),
    Link(
        NH,
        Filed("20260812800864"),
        Filed("20261102800658"),
        (
            src(
                "20261102800658",
                "2. 정정관련 공시서류제출일|2026-05-11|3. 정정사유|주식담보대출 일부 중도 상환",
                "조기상환 예정일:2026.11.13 - 조기상환 금액:40,000,000,000원",
            ),
        ),
        "같은 주식담보대출(최초 공시 2026-05-11)의 앞선 정정이다. 400억을 중도 상환한 뒤의 정정이 대신한다",
    ),
)

NH_REPAID = (
    Repaid(
        NH,
        nh("농협은행㈜ 외 2곳 (2)", "93000"),
        "2026-09-30",
        (
            src("20261109800441", "에이원타워 당산 매각(2026.8.13) 재원으로 자리츠 대출을 상환하였고"),
            src("20261116001637", "유동성장기차입금의 감소|93,000,000,000"),
        ),
        "자리츠(에이원타워 당산) 대출이다. 매각(2026-08-13) 대금으로 갚았고, 상환한 날이 원문에 없어 상환이 확인된 반기보고서의 "
        "기준일(2026-09-30)을 적었다",
    ),
)

# --- 케이탑리츠: 사업보고서(2025.12)의 만기 표와 금리 표(XBRL), 그 뒤 연장·대환 공시와 분기보고서(2026.09) -------------------

KTOP = "케이탑리츠"
KTOP_FILE = "케이탑리츠_secured_loan.json"
KTOP_RATES = (
    "거래상대방|우리은행 1|국민은행 1|국민은행 2|국민은행 3|농협은행 1|농협은행 2|신한은행 1|신한은행 2|신한은행 3|BNK 경남은행 1|"
    "차입금, 이자율|0.0376|0.0366|0.0372|0.0353|0.0361|0.0327|0.0352|0.0341|0.0392"
)
KTOP_BENCHMARKS = (
    "차입금, 기준이자율|CD (3개월)|CD (3개월)|CD (3개월)|CD (3개월)|MOR (3개월)|MOR (3개월)|CD (3개월)|CD (3개월)|CD (3개월)|"
    "차입금, 기준이자율 조정|0.0122|0.0090|0.0091|0.0099|0.0085|0.0063|0.0068|0.0069|0.0105"
)
KTOP_NOTE = "일괄 적재 목록에 만기가 빠져 있었다. 사업보고서의 담보 자산별 차입 표에서 읽었다(금액 단위 백만원)"


def ktop(lender: str, amount: str) -> Listed:
    return Listed(KTOP_FILE, lender, amount, "2025-12-31")


def ktop_base(lender: str, amount: str, maturity: str, line: str, **extra: Any) -> Fill:
    return Fill(
        KTOP,
        ktop(lender, amount),
        {"maturity_date": date.fromisoformat(maturity), **extra},
        "2025-12-31",
        (src("20260312001183", line, KTOP_RATES, KTOP_BENCHMARKS),),
        KTOP_NOTE,
    )


KTOP_FILLS = (
    ktop_base("우리은행 1", "11000", "2026-10-17", "쥬디스태화|11,000|2026-10-17|3개월 CD+1.22%"),
    ktop_base(
        "국민은행 1", "12000", "2026-12-09", "김포빌딩|12,000|2026-12-09|3개월 CD+0.90%", spread_pct=D("0.90"), benchmark_index="CD_91D"
    ),
    ktop_base("국민은행 2", "3000", "2026-06-11", "완정빌딩|3,000|2026-06-11|3개월 CD+0.91%"),
    ktop_base("농협은행 1", "10600", "2026-08-25", "신원빌딩(신성빌딩)|10,600|2026-08-25|3개월 MOR+0.85%"),
    ktop_base(
        "농협은행 2", "22000", "2027-02-17", "화정빌딩|22,000|2027-02-17|3개월 MOR+0.63%", spread_pct=D("0.63"), benchmark_index="MOR_3M"
    ),
    ktop_base("신한은행 1", "6600", "2026-03-19", "미원빌딩|6,600|2026-03-19|3개월 CD+0.68%"),
    ktop_base("신한은행 2", "12000", "2026-08-18", "서초빌딩|12,000|2026-08-18|3개월 CD+0.69%"),
    Fill(
        KTOP,
        ktop("국민은행 3", "1600"),
        {"maturity_date": date(2027, 6, 30)},
        "2026-07-28",
        (src("20260728800740", "상환일|2027-06-30|2. 자금차입목적|시설자금 (경기도 안양시 만안구 안양동 674-33,674-36 취득 건)"),),
        "일괄 적재 목록에 만기가 빠져 있었다. 차입 공시(2025-07-29)의 상환일을 고친 정정 공시에서 읽었다",
    ),
    Fill(
        KTOP,
        ktop("신한은행 3", "3463"),
        {"maturity_date": date(2026, 3, 31)},
        "2025-03-04",
        (src("20250304800835", "상환일|2026-03-31|2. 자금차입목적|시설자금(LG팰리스빌딩 제308호 외 6개호실 취득 건)"),),
        "일괄 적재 목록에 만기가 빠져 있었다. 이 차입의 자금차입 공시에서 읽었다",
    ),
    # 변동금리라 일괄 적재 목록의 금리(3.66%)는 기준일 2025-12-31의 값이다. 분기보고서(2026.09)에서 국민은행 120억은 이 한 줄뿐이다
    Fill(
        KTOP,
        ktop("국민은행 1", "12000"),
        {"rate_pct": D("4.02"), "rate_as_of": date(2026, 9, 30)},
        "2026-09-30",
        (
            src(
                "20261111000286",
                "국민은행(*3)|4.02%|변동|12,000,000,000",
                "(*3) 해당 차입금은 3개월 변동금리(3개월 CD + 0.90%)로 적용되고 있습니다.",
            ),
        ),
        "일괄 적재 목록의 금리 3.66%는 2025-12-31의 값이다. 분기보고서(2026.09)의 차입금 표에서 같은 차입(국민은행 120억, 3개월 CD + 0.90%)의 "
        "2026-09-30 금리 4.02%를 읽어 바꿨다",
    ),
)


def ktop_ext(rcept_no: str, lender: str, rate: str, spread: str, benchmark: str, row_line: str, footnote: str, *more: str) -> Fill:
    return Fill(
        KTOP,
        Filed(rcept_no),
        floating(spread, benchmark, rate_pct=D(rate), rate_as_of=date(2026, 9, 30), lender=lender),
        "2026-09-30",
        (src("20261111000286", row_line, footnote, *more),),
        "자금차입 공시에는 금리와 대주가 없다. 분기보고서(2026.09)의 차입금 표와 그 각주에서 읽었다",
    )


KTOP_EXT_FILLS = (
    ktop_ext(
        "20260304801309", "농협은행", "4.05", "0.42", "MOR_6M",
        "농협은행(*5)|4.05%|변동|6,600,000,000",
        "(*5) 해당 차입금은 6개월 변동금리(6개월 MOR + 0.42%)로 적용되고 있습니다.",
    ),
    ktop_ext(
        "20260320801512", "신한은행", "4.03", "0.81", "CD_91D",
        "신한은행(*8)|4.03%|변동|3,463,000,000",
        "(*8) 해당 차입금은 3개월 변동금리(3개월 CD + 0.81%)로 적용되고 있습니다.",
    ),
    ktop_ext(
        "20260415800307", "국민은행", "3.70", "0.80", "CD_91D",
        "국민은행(*12)|3.70%|변동|-|2,100,000,000",
        "(*12) 해당 차입금은 3개월 변동금리(3개월 CD + 0.80%)로 적용되고 있습니다.",
    ),
    ktop_ext(
        "20260609800414", "국민은행", "3.90", "0.78", "CD_91D",
        "국민은행(*9)|3.90%|변동|3,000,000,000",
        "(*9) 해당 차입금은 3개월 변동금리(3개월 CD + 0.78%)로 적용되고 있습니다.",
    ),
    ktop_ext(
        "20260728800740", "국민은행", "3.90", "0.99", "CD_91D",
        "국민은행(*11)|3.90%|변동|1,600,000,000",
        "(*11) 해당 차입금은 3개월 변동금리(3개월 CD + 0.99%)로 적용되고 있습니다.",
    ),
    ktop_ext(
        "20260804800294", "신한은행", "3.63", "0.69", "CD_91D",
        "신한은행(*7)|3.63%|변동|12,000,000,000",
        "(*7) 해당 차입금은 3개월 변동금리(3개월 CD + 0.69%)로 적용되고 있습니다.",
    ),
    ktop_ext(
        "20260804800309", "농협은행", "3.44", "0.50", "MOR_3M",
        "농협은행(*4)|3.44%|변동|10,600,000,000",
        "(*4) 해당 차입금은 3개월 변동금리(3개월 MOR + 0.50%)로 적용되고 있습니다.",
    ),
)

KTOP_EXTENDED = "기준일 뒤 같은 담보로 낸 연장·대환 공시가 이 차입을 대신했다"
KTOP_LINKS = (
    Link(
        KTOP,
        ktop("신한은행 1", "6600"),
        Filed("20260304801309"),
        (
            src(
                "20260304801309",
                "3. 담보 : 미원빌딩(14F,19F) 부동산 근저당(120%)  4. 상기 차입을 통하여 기존 차입금(66억)을 상환할 예정임",
                "2. 자금차입목적|시설자금(기존 대출금 대환 건)",
            ),
            src("20261111000286", "(*6) 해당 차입금은 대환대출로 인해 상환되었습니다."),
        ),
        "미원빌딩 담보 차입(신한은행 66억)을 농협은행 대출로 갈아탔다",
    ),
    Link(
        KTOP,
        ktop("신한은행 3", "3463"),
        Filed("20260320801512"),
        (src("20260320801512", "3. 담보 : LG팰리스빌딩 제308호 외 6개호실", "2. 자금차입목적|시설자금(기존 대출금 연장 건)"),),
        KTOP_EXTENDED,
    ),
    Link(
        KTOP,
        ktop("국민은행 2", "3000"),
        Filed("20260609800414"),
        (src("20260609800414", "3.담보: 완정빌딩 부동산 근저당(120%)", "2. 자금차입목적|시설자금(기존 대출금 연장 건)"),),
        KTOP_EXTENDED,
    ),
    Link(
        KTOP,
        ktop("국민은행 3", "1600"),
        Filed("20260728800740"),
        (src("20260728800740", "2. 정정관련 공시서류제출일|2025-07-29|3. 정정사유|차입 상환일 기재내용 정정"),),
        "같은 차입(최초 공시 2025-07-29)의 상환일을 고친 정정 공시다",
    ),
    Link(
        KTOP,
        ktop("신한은행 2", "12000"),
        Filed("20260804800294"),
        (src("20260804800294", "3. 담보 : 서초빌딩 부동산 근저당(120%)", "2. 자금차입목적|시설자금(기존 대출금 연장 건)"),),
        KTOP_EXTENDED,
    ),
    Link(
        KTOP,
        ktop("농협은행 1", "10600"),
        Filed("20260804800309"),
        (src("20260804800309", "3. 담보 : 신원빌딩 부동산 근저당(120%)", "2. 자금차입목적|시설자금(기존 대출금 연장 건)"),),
        KTOP_EXTENDED,
    ),
    Link(
        KTOP,
        ktop("우리은행 1", "11000"),
        Filed("20261002801089"),
        (src("20261002801089", "3. 담보 : 쥬디스태화빌딩(2~5층)", "2. 자금차입목적|기존 대출금 연장 건"),),
        KTOP_EXTENDED + ". 연장 뒤 금리는 아직 공시되지 않았다",
    ),
    Link(
        KTOP,
        Filed("20261002800470"),
        Filed("20261002801089"),
        (src("20261002801089", "차입일|2026-10-17|2026-10-16|상환일|2027-10-17|2027-10-15"),),
        "같은 날 낸 연장 공시의 차입 기간을 고친 정정 공시다",
    ),
)

# --- 미래에셋글로벌리츠 ------------------------------------------------------------------------------------------

MIRAE = "미래에셋글로벌리츠"
MIRAE_FIXES: tuple[Correction, ...] = (
    Fill(
        MIRAE,
        Listed("미래에셋글로벌리츠_secured_loan.json", "Athene Annuity and Life Company", None, "2026-03-31"),
        {"rate_pct": D("3.901"), "rate_type": "fixed"},
        "2023-11-14",
        (
            src(
                "20231114000625",
                "AcademyHouston(1곳)|Affiliates of Apollo Global Real Estate Management, L.P.(Apollo의 보험사Athene 사가 본건대출 집행)|"
                "114,000,000|- 이자율 :  3.901% (고정)- 대출기간 : 5년",
            ),
        ),
        "일괄 적재 목록에 금리가 빠져 있었다. 투자설명서의 차입 표에서 읽었다. 만기는 '대출기간 5년'뿐이라 채우지 않았고, 그래서 계산에서는 계속 빠진다",
    ),
    Link(
        MIRAE,
        Filed("20260624800554"),
        Filed("20260708800534"),
        (
            src(
                "20260708800534",
                "2. 정정관련 공시서류제출일|2026-06-24|3. 정정사유|대출계약 체결에 따른 확정 공시",
                "1) 대주명: Barings  2) 리파이낸싱 금액: USD 83,600,000 (기존 차입금 USD 83,640,000중 $40,000 일부 상환",
            ),
        ),
        "같은 리파이낸싱의 앞선 공시다. 대출계약을 맺고 낸 확정 정정 공시가 대신한다",
    ),
)

# --- KB스타리츠: 1.20% 고정 트랜치는 값을 그대로 두고 근거만 남긴다 -------------------------------------------------------

KB = "KB스타리츠"
KB_ROW = Listed("KB스타리츠_secured_loan.json", "Standard Chartered Bank (North Galaxy Towers, 고정 트랜치 75%)", "403288.119", "2026-07-31")
KB_FIXES = (
    Fill(
        KB,
        KB_ROW,
        {},
        "2026-07-31",
        (
            src(
                "20261022000450",
                "계약기간|2026.05.05~2027.05.05|총계약금액, EUR [EUR, 일]|243,000,000|수취이자율|EURIBOR|수취이자율 조정|0.0120|지급이자율|0.0120",
                "(*) 연결회사는 상기 이자율스왑을 Standard Chartered Bank 변동금리 차입금의 이자율 변동에 따른 현금흐름 변동위험을 회피하기 "
                "위한 현금흐름위험회피수단으로 지정하고 있습니다.",
            ),
        ),
        "1.20%는 Standard Chartered Bank 변동금리 차입(EURIBOR + 1.20%)에 이자율스왑(2026.05.05~2027.05.05, 명목 EUR 2억 4,300만)을 "
        "걸어 현금으로 내는 고정금리다. 계산은 이 현금 기준 금리를 그대로 쓴다",
    ),
    Fill(
        KB,
        KB_ROW,
        {},
        "2026-04-13",
        (
            src(
                "20260413001897",
                "2022.05.05|2026.05.05|혼합금리(=①+②)①차입금의75% = 고정 1.20%②차입금의25% = 변동 1.2%+ Euribor 3M",
                "주2) 2025년 5월 04일 최초 만기 당시, 연장 옵션 행사 조건(재무약정사항 준수, 금리 헷지 계약 체결 등) 충족으로 현재 "
                "2026년 05월 04일로 만기 1년 연장하였으며, 추가 1년 연장이 가능합니다. 벨기에 현지법인 보유 예비비를 재원으로 금리 헷지 비용 "
                "5.229m 유로 지급을 완료하였습니다. (적용환율: 1,600원, 약 84억원)",
            ),
        ),
        "만기를 연장하려면 금리 헤지 계약을 맺어야 한다. 앞선 1년(2025.05~2026.05)에도 이 트랜치는 1.20% 고정이었고, 그 연장 때 금리 헷지 "
        "비용 EUR 5.229m(약 84억 원)을 미리 냈다. 지금 스왑(2026.05~2027.05)의 비용은 공시에서 찾지 못했지만, 조건이 같아(EURIBOR + 1.20%를 "
        "받고 1.20%를 낸다) 비용을 미리 내는 구조로 본다. 그 비용까지 이자로 치는 경제적 기준이면 지금 부담은 EURIBOR + 1.20% 수준이라, "
        "현금 기준인 이 계산은 지금 금리를 낮게 잡아 차환 뒤 이자 증가가 크게 나온다",
    ),
)

# --- 두 번 센 차입: 일괄 적재 목록에 이미 든 차입을 기준일 뒤에 접수된 자금차입 공시(또는 그 정정)의 행이 다시 덧붙였다 -------
# 금액(대주별 합계), 금리, 차입일, 만기가 공시와 같다. 일괄 적재 행을 공시의 행에 이어 공시의 행 하나만 남긴다.


def duplicates(reit: str, file: str, snapshot: str, rows: Sequence[tuple[str | None, str]], new: Filed, source: Source, note: str) -> tuple[Link, ...]:
    return tuple(Link(reit, Listed(file, lender, amount, snapshot), new, (source,), note) for lender, amount in rows)


DUPLICATE_LINKS = (
    *duplicates(
        "코람코라이프인프라리츠",
        "코람코라이프인프라리츠_secured_loan.json",
        "2026-08-31",
        (
            ("엔에이치투자증권(주)", "10000"),
            ("신한캐피탈(주)", "10000"),
            ("(주)애큐온캐피탈", "5000"),
            ("유안타저축은행(주)", "5000"),
            ("엔에이치투자증권(주)(N2 IMA1 중기형 2호의 종합금융투자사업자로서)", "30000"),
            ("(주)아이비케이캐피탈", "20000"),
            ("(주)우리투자증권", "10000"),
        ),
        Filed("20260917800511"),
        src(
            "20260917800511",
            "2. 정정관련 공시서류제출일|2026-07-09|3. 정정사유|대출채권 등 양수도계약에 의한 대출기관 추가",
            "차입금액(원)|90,000,000,000",
            "차입일|2026-07-13|상환일|2027-07-13",
            "2) 금리조건: 연 5.92% (고정금리)",
            "1) 대출약정금의 120%를 한도로 하는 보유주식 근질권",
        ),
        "같은 차입(보유주식 담보대출 900억, 연 5.92% 고정, 2026-07-13~2027-07-13)이다. 일괄 적재 목록(기준일 2026-08-31)의 대주 7곳 합계가 "
        "900억이다. 최초 공시(2026-07-09)는 기준일 전이지만, 대출기관을 추가한 정정 공시(2026-09-17)의 행이 기준일 뒤라 두 번 셌다",
    ),
    *duplicates(
        "한화리츠",
        "한화리츠_secured_loan.json",
        "2026-04-30",
        (("SC제일은행", "80000"), ("KB국민은행", "80000"), ("BNK부산은행", "40000")),
        Filed("20260519800536"),
        src(
            "20260519800536",
            "차입금액(원)|200,000,000,000",
            "차입일|2026-06-05|상환일|2028-06-05",
            "- 차입처 및 금액 : SC제일은행(800억원),KB국민은행(800억원),부산은행(400억원)",
        ),
        "같은 차입(이마트타워 매입 담보대출 2,000억, 2026-06-05~2028-06-05)이다. 일괄 적재 목록(기준일 2026-04-30)에 대주 3곳이 같은 금액으로 "
        "이미 들어 있다",
    ),
    # 같은 전단채 2,000억이 일괄 목록 6행과 승인 행(20260604800520) 두 곳에 있고, 만기(2026-09-04)에 회사채 800억(제3-1회)과
    # 1,200억(제3-2회)으로 차환됐다. 표의 Link는 한 행을 한 행으로만 잇고 대신한 차입을 다시 끝낼 수 없으므로(사슬 금지),
    # 일괄 목록 6행과 승인 행을 모두 차환한 회사채 중 1,200억(제3-2회) 행에 잇는다.
    *duplicates(
        "한화리츠",
        "한화리츠_unsecured_bond.json",
        "2026-04-30",
        (
            ("하나증권(주)", "50000"),
            ("삼성증권(주)", "50000"),
            ("NH투자증권(주)", "40000"),
            ("신한투자증권(주)", "20000"),
            ("한국투자증권(주)", "20000"),
            ("키움증권(주)", "20000"),
        ),
        Filed("20260903800649"),
        src(
            "20260604800520",
            "차입금액(원)|200,000,000,000",
            "- 발행금리 : 연 3.80%|- 기    간 : 2026.06.05. ~ 2026.09.04.",
            "2) 인수기관(금액)|- 하나증권(주)     : 500억원|- 삼성증권(주)     : 500억원|- NH투자증권(주)   : 400억원|"
            "- 신한투자증권(주) : 200억원|- 한국투자증권(주) : 200억원|- 키움증권(주)     : 200억원",
        ),
        "같은 차입(전자단기사채 2,000억, 연 3.80%, 2026-06-05~2026-09-04)이 일괄 적재 목록(기준일 2026-04-30)에 인수기관 6곳으로 "
        "이미 들어 있고, 승인한 공시 20260604800520의 행과 두 번 셌다. 만기에 회사채 800억과 1,200억으로 차환해 1,200억 행에 잇는다",
    ),
    Link(
        "한화리츠",
        Filed("20260604800520"),
        Filed("20260903800649"),
        (
            src(
                "20260903800649",
                "차입일|2026-09-04|상환일|2028-03-03",
                "2. 자금차입목적|전단채 차환을 위한 회사채 발행",
            ),
        ),
        "전자단기사채 2,000억(만기 2026-09-04)을 같은 날 발행한 회사채 800억(제3-1회)과 1,200억(제3-2회)으로 차환했다. 표는 한 행만 "
        "이을 수 있어 1,200억 행에 잇는다",
    ),
    *duplicates(
        "디앤디플랫폼리츠",
        "디앤디플랫폼리츠_unsecured_bond.json",
        "2026-06-30",
        ((None, "78000"),),
        Filed("20260928800465"),
        src(
            "20260928800465",
            "3. 정정사유|제3회 무보증 사모사채 조기상환에 따른 상환일 정정",
            "차입금액(원)|78,000,000,000",
            "차입일|2026-05-26|상환일|2026-09-28",
            "발행금리: 5.5%",
        ),
        "같은 차입(제3회 무보증 사모사채 780억, 연 5.5%, 2026-05-26 발행)이다. 일괄 적재 목록(기준일 2026-06-30)의 상환일 2026-11-26은 "
        "조기상환 전의 값이다. 최초 공시(2026-05-20)는 기준일 전이지만, 상환일을 2026-09-28로 고친 정정 공시(2026-09-28)의 행이 기준일 뒤라 두 번 셌다",
    ),
)

CORRECTIONS: tuple[Correction, ...] = (
    *SHINHAN_FILLS,
    *KOCREF_FILLS,
    *NH_FILLS,
    *NH_LINKS,
    *NH_REPAID,
    *KTOP_FILLS,
    *KTOP_EXT_FILLS,
    *KTOP_LINKS,
    *MIRAE_FIXES,
    *KB_FIXES,
    *DUPLICATE_LINKS,
)


# --- 표 검사 ---------------------------------------------------------------------------------------------------


def _check_date(text: str, what: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{what}이(가) 날짜(YYYY-MM-DD)가 아니다: {text}") from None


def _check_rcept(rcept_no: str) -> None:
    if not re.fullmatch(r"\d{14}", rcept_no):
        raise ValueError(f"접수번호가 14자리 숫자가 아니다: {rcept_no}")


def _check_row(row: Row) -> None:
    if isinstance(row, Listed):
        _check_date(row.snapshot, "기준일")
        if row.maturity is not None:
            _check_date(row.maturity, "만기")
        if row.amount_million_krw is not None and D(row.amount_million_krw) <= 0:
            raise ValueError(f"금액이 0 이하다: {row.describe()}")
    else:
        _check_rcept(row.rcept_no)
        if row.tranche < 0:
            raise ValueError(f"차입 순번이 음수다: {row.describe()}")


def _check_value(name: str, value: Any, item: Fill) -> None:
    kind = FIELDS.get(name)
    if kind is None:
        raise ValueError(f"고칠 수 없는 열이다: {name} ({item.reit} {item.row.describe()})")
    if not isinstance(value, kind):
        raise ValueError(f"{name}의 값 꼴이 {kind.__name__}가 아니다: {value!r}")
    if name == "rate_pct" and not D(0) < value < D(30):
        raise ValueError(f"금리가 0~30% 밖이다: {value}")
    if name == "spread_pct" and not D(-5) < value < D(10):
        raise ValueError(f"가산금리가 -5~10% 밖이다: {value}")
    if name == "rate_type" and value not in RATE_TYPES:
        raise ValueError(f"금리 유형이 {RATE_TYPES} 중 하나가 아니다: {value}")
    if name == "benchmark_index" and not re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
        raise ValueError(f"기준금리 이름의 꼴이 아니다: {value}")
    if name == "lender" and not value.strip():
        raise ValueError("대주가 비어 있다")


def validate(table: Sequence[Correction] = CORRECTIONS) -> None:
    """표 자체의 모순을 잡는다: 날짜나 접수번호의 꼴, 근거 줄이 없는 고침, 고칠 수 없는 열, 같은 열을 두 번 고치는 것,
    한 차입을 두 번 대체하거나 대체와 상환을 함께 적는 것, 고친 뒤 다시 찾을 수 없게 되는 고침(일괄 적재 행의 대주나 가르는 만기),
    대신한 차입이 다시 대체되거나 갚아지는 사슬(표의 순서에 따라 결과가 달라지므로 처음 차입을 마지막 차입에 바로 잇는다)."""
    filled: dict[tuple[str, Row], set[str]] = {}
    ended: dict[tuple[str, Row], str] = {}
    replacements = {(item.reit, item.new) for item in table if isinstance(item, Link)}
    for item in table:
        _check_row(item.row)
        if not item.sources:
            raise ValueError(f"출처가 없다: {item.reit} {item.row.describe()}")
        for source in item.sources:
            _check_rcept(source.rcept_no)
            _check_date(source.filed_at, "접수일")
            if not source.evidence or not all(line.strip() for line in source.evidence):
                raise ValueError(f"근거 줄이 없다: {item.reit} {item.row.describe()} (공시 {source.rcept_no})")
        key = (item.reit, item.row)
        if isinstance(item, Fill):
            _check_date(item.as_of, "기준 시점")
            if not item.values and not item.note:
                raise ValueError(f"바꾸는 값도 설명도 없다: {item.reit} {item.row.describe()}")
            for name, value in item.values.items():
                _check_value(name, value, item)
            if isinstance(item.row, Listed) and "lender" in item.values:
                raise ValueError(f"일괄 적재 행은 대주로 찾으므로 대주를 바꾸면 다시 찾지 못한다: {item.row.describe()}")
            if isinstance(item.row, Listed) and item.row.maturity is not None and "maturity_date" in item.values:
                raise ValueError(f"만기로 가르는 행의 만기를 바꾸면 다시 찾지 못한다: {item.row.describe()}")
            seen = filled.setdefault(key, set())
            twice = seen & set(item.values)
            if twice:
                raise ValueError(f"같은 열을 두 번 고친다: {item.reit} {item.row.describe()} {sorted(twice)}")
            seen.update(item.values)
        else:
            if key in ended:
                raise ValueError(f"한 차입을 두 번 끝냈다(대체 또는 상환): {item.reit} {item.row.describe()}")
            if key in replacements:
                raise ValueError(f"다른 차입을 대신한 차입이 다시 끝난다(사슬): {item.reit} {item.row.describe()}")
            ended[key] = item.kind
            if isinstance(item, Link):
                _check_row(item.new)
                if item.new == item.row:
                    raise ValueError(f"자기 자신으로 대체한다: {item.row.describe()}")
            else:
                repaid = _check_date(item.on, "상환일")
                if repaid > max(date.fromisoformat(s.filed_at) for s in item.sources):
                    raise ValueError(f"상환일이 근거 공시보다 늦다(예정은 적지 않는다): {item.reit} {item.row.describe()} {item.on}")


def verify(table: Sequence[Correction] = CORRECTIONS, *, key: str | None = None, fetcher: Any = None) -> list[str]:
    """근거 줄 가운데 공시 원문(zip 안의 모든 파일)에서 찾지 못한 것의 설명. 비어 있으면 모두 원문에 있다. 같은 공시는 한 번만 받는다."""
    from app.ownership.curated import normalized_text
    from app.sources import opendart
    from app.sources.http import fetch

    texts: dict[str, str] = {}
    problems = []
    for item in table:
        for source in item.sources:
            if source.rcept_no not in texts:
                texts[source.rcept_no] = normalized_text(opendart.filing_lines(source.rcept_no, key=key, fetcher=fetcher or fetch))
            for line in source.evidence:
                if line not in texts[source.rcept_no]:
                    problems.append(f"{item.reit} {item.row.describe()}: 공시 {source.rcept_no}에서 찾지 못함: {line}")
    return problems


# --- DB에 반영 -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ApplyResult:
    correction: Correction
    status: str  # set | noted | unchanged | no_row | ambiguous | conflict
    debt_id: int | None = None
    detail: str = ""


def find_rows(session: Session, reit: str, row: Row) -> list[Debt]:
    query = select(Debt).join(Reit, Debt.reit_id == Reit.id).where(Reit.name == reit)
    if isinstance(row, Listed):
        query = query.where(
            Debt.extraction_id.is_(None),
            Debt.import_source == f"{IMPORT_PREFIX}{row.file}",
            Debt.lender.is_(None) if row.lender is None else Debt.lender == row.lender,
            Debt.snapshot_as_of == date.fromisoformat(row.snapshot),
            Debt.amount_million_krw.is_(None) if row.amount_million_krw is None else Debt.amount_million_krw == D(row.amount_million_krw),
        )
        if row.maturity is not None:
            query = query.where(Debt.maturity_date == date.fromisoformat(row.maturity))
    else:
        query = (
            query.join(DebtExtraction, Debt.extraction_id == DebtExtraction.id)
            .join(Disclosure, DebtExtraction.disclosure_id == Disclosure.id)
            .where(Disclosure.rcept_no == row.rcept_no, Debt.extraction_tranche == row.tranche)
        )
    return list(session.scalars(query.order_by(Debt.id)))


def _plain(value: Any) -> Any:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def describe_debt(debt: Debt) -> str:
    """대체 기록에 적는 새 차입. 자금차입 공시의 행은 대주가 비어 있는 경우가 많아 공시일, 금액, 만기로 가리킨다."""
    parts = [f"{debt.snapshot_as_of.isoformat()} 공시의 {label(debt).split(' · ')[0]}"]
    if debt.amount_million_krw is not None:
        parts.append(f"{Decimal(debt.amount_million_krw) / 100:,.0f}억 원")
    parts.append(f"만기 {debt.maturity_date.isoformat()}" if debt.maturity_date else "만기 미정")
    if debt.lender:
        parts.append(f"대주 {debt.lender}")
    return ", ".join(parts)


def _record(item: Correction, fields: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": item.kind,
        "fields": {name: _plain(value) for name, value in fields.items()},
        "as_of": item.as_of if isinstance(item, Fill) else None,
        "note": item.note or None,
        "sources": [source.record() for source in item.sources],
    }


def item_keys(item: Correction) -> set[str]:
    """고침이 바꾸는 것: 채우기는 열마다, 대체와 상환은 하나씩. 값 없이 근거만 남긴 확인은 아무것도 바꾸지 않는다."""
    if isinstance(item, Fill):
        return {f"fill:{name}" for name in item.values}
    return {item.kind}


def record_keys(record: Mapping[str, Any]) -> set[str]:
    if record["kind"] == "fill":
        return {f"fill:{name}" for name in record["fields"]}
    return {record["kind"]}


def apply_corrections(session: Session, table: Sequence[Correction] = CORRECTIONS) -> list[ApplyResult]:
    """표의 고침을 차례로 적용하고, 고친 행마다 고친 내용과 근거를 debt.corrections에 (표의 순서대로) 남긴다. 여러 번 돌려도 같다.

    찾는 행이 없거나(no_row) 둘 이상이면(ambiguous) 건너뛴다. 이미 다른 차입이 대신한 행을 다시 잇거나, 대신할 차입 자체가
    남아 있지 않거나, 이미 갚았다고 적힌 행을 잇거나 대체된 행을 갚았다고 적으려 하면(conflict) 건드리지 않는다.
    채우기(Fill)를 먼저 적용한다. 대체 기록에 적는 새 차입의 이름(대주)이 표의 뒤쪽 채우기로 바뀌면 다음 실행에서 기록이 또
    바뀌기 때문이다.

    이번에 적용하지 못한 고침이나 표에서 지운 고침이 남긴 값은 되돌리지 않으므로, 그 기록도 지우지 않고 뒤에 남긴다
    (표에서 지운 것은 stale_rows가 알린다).
    """
    results: dict[int, ApplyResult] = {}
    records: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    rows: dict[int, Debt] = {}
    for index, item in sorted(enumerate(table), key=lambda pair: not isinstance(pair[1], Fill)):
        found = find_rows(session, item.reit, item.row)
        if len(found) != 1:
            results[index] = ApplyResult(item, "no_row" if not found else "ambiguous", detail=item.row.describe())
            continue
        debt = found[0]
        rows[debt.id] = debt
        if isinstance(item, Fill):
            changed = False
            for name, value in item.values.items():
                if getattr(debt, name) != value:
                    setattr(debt, name, value)
                    changed = True
            fields: dict[str, Any] = dict(item.values)
        elif isinstance(item, Link):
            new_rows = find_rows(session, item.reit, item.new)
            if len(new_rows) != 1:
                results[index] = ApplyResult(item, "no_row" if not new_rows else "ambiguous", debt.id, item.new.describe())
                continue
            new = new_rows[0]
            if debt.superseded_by_id not in (None, new.id):
                results[index] = ApplyResult(item, "conflict", debt.id, f"이미 차입 {debt.superseded_by_id}번이 대신했다")
                continue
            if debt.repaid_on is not None:
                results[index] = ApplyResult(item, "conflict", debt.id, f"차입 {debt.id}번은 이미 갚았다고 적혀 있다")
                continue
            # 처음 이을 때만 본다. 이미 이은 뒤 새 차입이 다시 연장되거나 갚아져도 이 대체는 그대로 맞다
            if debt.superseded_by_id is None and (new.superseded_by_id is not None or new.repaid_on is not None):
                results[index] = ApplyResult(item, "conflict", debt.id, f"대신할 차입 {new.id}번이 이미 남아 있지 않다")
                continue
            changed = debt.superseded_by_id != new.id
            debt.superseded_by_id = new.id
            fields = {"replaced_by": describe_debt(new), "replaced_by_id": new.id}
        else:
            if debt.superseded_by_id is not None:
                results[index] = ApplyResult(item, "conflict", debt.id, f"이미 차입 {debt.superseded_by_id}번이 대신했다")
                continue
            on = date.fromisoformat(item.on)
            changed = debt.repaid_on != on
            debt.repaid_on = on
            fields = {"repaid_on": on}
        records.setdefault(debt.id, []).append((index, _record(item, fields)))
        results[index] = ApplyResult(item, "set" if changed else "unchanged", debt.id)

    rewritten = set()
    for debt_id, debt in rows.items():
        entries = [record for _, record in sorted(records.get(debt_id, []), key=lambda pair: pair[0])]
        covered = set().union(*(record_keys(record) for record in entries))
        # 이번에 다시 적지 않은 값의 기록(건너뛴 고침, 표에서 지운 고침)은 값이 남아 있으니 기록도 남긴다
        kept = [record for record in debt.corrections or [] if record_keys(record) - covered]
        final = entries + kept or None
        if debt.corrections != final:
            debt.corrections = final
            rewritten.add(debt_id)
    session.flush()
    # 값은 그대로인데 근거나 설명만 바뀐 행은 noted로 알린다
    ordered = [results[index] for index in range(len(table))]
    return [
        ApplyResult(r.correction, "noted", r.debt_id, r.detail) if r.status == "unchanged" and r.debt_id in rewritten else r
        for r in ordered
    ]


def stale_rows(session: Session, results: Sequence[ApplyResult]) -> list[Debt]:
    """고친 기록이 있는데 지금 표의 어느 고침도 그 값을 가리키지 않는 행(표에서 고침을 지운 경우). 값은 되돌리지 않았으니 사람이 본다.
    표가 행을 가리키기는 하지만 예전에 고친 열 일부를 이제 적지 않는 경우도 여기에 든다."""
    claimed: dict[int, set[str]] = {}
    for result in results:
        if result.debt_id is not None:
            claimed.setdefault(result.debt_id, set()).update(item_keys(result.correction))
    stale = []
    for debt in session.scalars(select(Debt).where(Debt.corrections.is_not(None)).order_by(Debt.id)):
        stored = set().union(*(record_keys(record) for record in debt.corrections))
        if debt.id not in claimed or stored - claimed[debt.id]:
            stale.append(debt)
    return stale


STATUS_LABEL = {
    "set": "고침",
    "noted": "근거만 새로 적음",
    "unchanged": "이미 같음",
    "no_row": "행 없음",
    "ambiguous": "행이 둘 이상",
    "conflict": "대체 관계 충돌",
}
STATUS_HELP = {
    "noted": "값은 같고 근거나 설명이 바뀌었다",
    "no_row": "다시 적재해 기준일이 바뀌었거나, 그 공시를 아직 승인하지 않았다",
    "ambiguous": "같은 조건의 행이 둘 이상이라 만기로 갈라야 한다",
    "conflict": "대체 관계가 이미 다르다",
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="공시 원문을 다시 읽어 적은 표대로 차입 목록(debt)의 빈 곳과 낡은 곳을 고친다")
    parser.add_argument("--verify", action="store_true", help="근거 줄이 공시 원문에 그대로 있는지 대조한다(DB를 쓰지 않는다)")
    args = parser.parse_args(argv)
    validate()

    if args.verify:
        problems = verify()
        for problem in problems:
            print(f"  {problem}")
        lines = sum(len(s.evidence) for item in CORRECTIONS for s in item.sources)
        print(f"근거 줄 {lines}개 중 원문에서 못 찾은 것 {len(problems)}개")
        return 1 if problems else 0

    from app.db import make_engine

    with Session(make_engine()) as session, session.begin():
        results = apply_corrections(session)
        # 세션을 닫으면 행의 속성을 읽을 수 없으므로 알릴 내용을 안에서 만든다
        stale = [f"차입 {debt.id}번({describe_debt(debt)})" for debt in stale_rows(session, results)]
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
        if result.status not in ("set", "unchanged"):
            item = result.correction
            print(f"  {item.reit} {item.row.describe()} ({item.kind}): {STATUS_HELP[result.status]} {result.detail}".rstrip())
    for debt in stale:
        print(f"  {debt}: 고친 기록이 있는데 표에 그 고침이 없다(값은 되돌리지 않았다)")
    print(", ".join(f"{STATUS_LABEL[s]} {n}건" for s, n in counts.items()) + ". 차환 계산(python -m app.refi_batch)을 다시 돌려야 화면에 반영된다")
    problems = sum(n for s, n in counts.items() if s in ("no_row", "ambiguous", "conflict"))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

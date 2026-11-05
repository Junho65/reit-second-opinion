"""표준 서식 공시 파서. 줄 목록은 실제 공시(2026.7~11)를 document_lines()로 바꾼 모양 그대로 줄였다."""
from datetime import date

import pytest

from app.filing_parsers import (
    ParseError,
    body,
    parse_acquisition,
    parse_borrowing,
    parse_dividend_decision,
    split_asset,
    to_date,
    to_number,
)

DIVIDEND_SK = """SK리츠/부동산투자회사 금전배당 결정/(2026.11.04)부동산투자회사 금전배당 결정
부동산투자회사 금전배당 결정
1. 배당금총액(원)
21,673,268,640
2. 1주당 배당금(원)
보통주식
72
종류주식
-
- 기준가격 조정 대상 여부
보통주식
기준가격
-
가격제한폭 초과
미해당
3. 시가배당률(%)
보통주식
1.35
종류주식
-
4. 배당기준일
2026-09-30
5. 배당금지급 예정일
정기주주총회일로부터 1개월 이내
6. 주주총회 예정일자
2026-12-17
7. 이사회결의일(결정일)
2026-11-04
8. 기타 투자판단과 관련한 중요사항
1. 당사는 연 4회 배당을 지급하는 분기결산 법인으로 상기 금전배당액은 제22기('26년 3분기)에 해당하는 분기배당임.
4. 상기 "시가배당률"은 배당기준일 2매매거래일 전부터 과거 1주일간의 최종시세가격의 산술평균가격에 대한 주당배당금의 비율임.""".splitlines()

ACQUISITION_SAMSUNG = """삼성FN리츠/부동산투자회사 부동산 취득/(2026.07.07)부동산투자회사 부동산 취득
부동산투자회사 부동산 취득
1. 취득물건
에이원타워 당산 (서울특별시 영등포구 당산동4가 38-1)
2. 취득물건 규모 및 용도
가. 규모
- 토지: 대지면적 1,852㎡
- 건물: 연면적 24,531㎡  나. 용도: 업무시설
3. 취득내역
취득가액(백만원)
163,000
자산총액(백만원)
866,212
자산총액대비(%)
18.8
4. 취득목적
부동산 임대를 통한 수익 창출
5. 취득예정일자
2026-08-13
6. 이사회결의일(결정일)
2026-07-07""".splitlines()

BORROWING_KORAMCO = """코람코라이프인프라리츠/부동산투자회사 자금차입/(2026.10.16)부동산투자회사 자금차입
부동산투자회사 자금차입
1. 차입내역
차입금액(원)
14,000,000,000
자기자본(원)
590,751,839,852
자기자본대비(%)
2.37
차입기간
차입일
2026-10-16
상환일
2028-10-16
2. 자금차입목적
기타자금(유동성 확보 목적)
3. 이사회결의일(결정일)
2026-10-16
4. 기타 투자판단과 관련한 중요사항
1. 상기 "자기자본"은 직전사업연도말(2026.05.31.) 연결재무제표 기준임.  2. 주요 발행조건 (제10회 무보증 사모사채 )
1) 발행금액: 140억원
4) 발행금리: 연 6.0%
5) 인수기관: 삼성증권(주)  3. 상기 내용 변경시 정정공시를 진행할 예정임.""".splitlines()

BORROWING_LOTTE_CORRECTION = """롯데리츠/부동산투자회사 자금차입/(2026.10.15)부동산투자회사 자금차입
정정신고(보고)
정정일자
2026-10-15
1. 정정관련 공시서류
부동산투자회사 자금차입
2. 정정관련 공시서류제출일
2026-09-29
3. 정정사유
발행금리 확정
4. 정정사항
정정항목
정정전
정정후
4. 기타 투자판단과 관련한 중요사항
4. 주요 발행조건(담보부사채)  5. 그 밖에 실제 담보부사채에 대한 구체적인 결정(금리 등)은 법인이사에게 위임함.
4. 주요 발행조건(담보부사채)  3) 발행금리: - 제10-1회: 4.640% - 제10-2회: 4.844%  5. 회사는 부동산투자회사법 제14조의3에 따라 법인이사
-
부동산투자회사 자금차입
1. 차입내역
차입금액(원)
125,000,000,000
자기자본(원)
1,127,725,590,182
자기자본대비(%)
11.1
차입기간
차입일
2026-10-16
상환일
2028-10-16
2. 자금차입목적
기존 단기사채 1,250억원 차환
3. 이사회결의일(결정일)
2026-09-29
4. 기타 투자판단과 관련한 중요사항
1. 상기 "자기자본"은 직전사업연도말 개별재무제표 기준임.  4. 주요 발행조건(담보부사채)  3) 발행금리: - 제10-1회: 4.640% - 제10-2회: 4.844%  5. 회사는""".splitlines()


def test_number_and_date_helpers():
    assert to_number("85,000,000,000") == 85e9 and to_number("-") is None and to_number("1.35") == 1.35
    assert to_date("2026-09-30") == date(2026, 9, 30) and to_date("2026.11.13") == date(2026, 11, 13)
    assert to_date("정기주주총회일로부터 1개월 이내") is None


def test_body_starts_after_the_last_form_title_so_a_correction_reads_the_final_form():
    rows = body(BORROWING_LOTTE_CORRECTION, "부동산투자회사 자금차입")
    assert rows[0] == "1. 차입내역"


def test_dividend_decision_reads_the_common_stock_dividend_record_date_and_cadence():
    parsed = parse_dividend_decision(DIVIDEND_SK)
    assert parsed["dps_common"] == 72.0 and parsed["record_date"] == "2026-09-30"
    assert parsed["decided_date"] == "2026-11-04" and parsed["total_krw"] == 21_673_268_640.0
    assert parsed["yield_pct"] == 1.35 and parsed["periods_per_year"] == 4


def test_dividend_decision_with_no_dividend_keeps_none_and_a_missing_item_is_an_error():
    none = [("-" if line == "72" else line) for line in DIVIDEND_SK]
    assert parse_dividend_decision(none)["dps_common"] is None
    with pytest.raises(ParseError, match="1주당 배당금"):
        parse_dividend_decision(["부동산투자회사 금전배당 결정", "1. 배당금총액(원)", "100"])


@pytest.mark.parametrize("note, periods", [("연 2회 배당", 2), ("반기결산 법인으로", 2), ("분기배당임", 4), ("특이사항 없음", None)])
def test_dividend_cadence_comes_from_the_notes_when_they_say_it(note, periods):
    rows = [line for line in DIVIDEND_SK if "연 4회" not in line] + [note]
    assert parse_dividend_decision(rows)["periods_per_year"] == periods


def test_acquisition_reads_name_address_price_area_use_and_dates():
    parsed = parse_acquisition(ACQUISITION_SAMSUNG)
    assert parsed["assets"] == [{"name": "에이원타워 당산", "address": "서울특별시 영등포구 당산동4가 38-1"}]
    assert parsed["multiple"] is False and parsed["price_million_krw"] == 163_000.0
    assert (parsed["land_area_m2"], parsed["floor_area_m2"], parsed["usage"]) == (1852.0, 24531.0, "업무시설")
    assert parsed["planned_date"] == "2026-08-13" and parsed["decided_date"] == "2026-07-07"


def test_acquisition_with_several_assets_is_marked_and_a_missing_price_is_an_error():
    several = list(ACQUISITION_SAMSUNG)
    several.insert(4, "B타워 (서울특별시 강남구 역삼동 1-1)")
    assert parse_acquisition(several)["multiple"] is True
    with pytest.raises(ParseError, match="취득가액"):
        parse_acquisition([line for line in ACQUISITION_SAMSUNG if line not in ("취득가액(백만원)", "163,000")])


def test_borrowing_reads_the_structured_fields_and_keeps_the_rate_sentence_as_a_hint():
    parsed = parse_borrowing(BORROWING_KORAMCO)
    assert parsed["amount_krw"] == 14e9 and parsed["drawdown_date"] == "2026-10-16" and parsed["maturity_date"] == "2028-10-16"
    assert parsed["purpose"] == "기타자금(유동성 확보 목적)" and parsed["correction"] is False
    assert parsed["rate_hint"].startswith("발행금리: 연 6.0%")


def test_a_correction_filing_is_flagged_and_read_from_its_final_form():
    parsed = parse_borrowing(BORROWING_LOTTE_CORRECTION)
    assert parsed["correction"] is True and parsed["amount_krw"] == 125e9
    assert parsed["purpose"] == "기존 단기사채 1,250억원 차환" and "4.640%" in parsed["rate_hint"]


def test_borrowing_without_an_amount_or_maturity_is_an_error():
    with pytest.raises(ParseError, match="차입금액"):
        parse_borrowing(["부동산투자회사 자금차입", "1. 차입내역"])
    no_maturity = [line for line in BORROWING_KORAMCO if line not in ("상환일", "2028-10-16")]
    with pytest.raises(ParseError, match="상환일"):
        parse_borrowing(no_maturity)


@pytest.mark.parametrize(
    "item, name, address",
    [
        ("에이원타워 당산 (서울특별시 영등포구 당산동4가 38-1)", "에이원타워 당산", "서울특별시 영등포구 당산동4가 38-1"),
        ("SK플래닛판교사옥 (가칭, SK-P타워)", "SK플래닛판교사옥", None),  # 괄호 안이 별칭이면 주소로 쓰지 않는다
        ("이마트타워 (오렌지센터)", "이마트타워", None),
        ("서울특별시 마포구 동교동 165-8 (양화로 156)", "서울특별시 마포구 동교동 165-8 (양화로 156)", "서울특별시 마포구 동교동 165-8"),
        ("경기도 안양시 만안구 안양동 674-33, 674-36", "경기도 안양시 만안구 안양동 674-33, 674-36", "경기도 안양시 만안구 안양동 674-33, 674-36"),
        ("롯데호텔 L7 홍대 (서울특별시 마포구 양화로 141)", "롯데호텔 L7 홍대", "서울특별시 마포구 양화로 141"),
        ("아늑호텔 인천구월점 건물 및 토지 (인천광역시 남동구 구월동 1131-7, 8 소재)", "아늑호텔 인천구월점 건물 및 토지", "인천광역시 남동구 구월동 1131-7, 8 소재"),
    ],
)
def test_split_asset_handles_the_ways_filings_write_name_and_address(item, name, address):
    assert split_asset(item) == {"name": name, "address": address}


BORROWING_BLANK_DATES = """미래에셋맵스리츠/부동산투자회사 자금차입/(2025.02.28)부동산투자회사 자금차입
부동산투자회사 자금차입
1. 차입내역
차입금액(원)
155,000,000,000
자기자본(원)
100,818,100,836
차입기간
차입일
-
상환일
-
2. 자금차입목적
선순위 담보대출 기한이 도래함에 따른 차입
3. 이사회결의일(결정일)
2025-02-28
4. 기타 투자판단과 관련한 중요사항
1) 대출금액 : 1,550억원 내외
2) 대출기간 : 차입일로부터 3년(예정)
3) 금리조건 : 시중금리에 준함""".split("\n")


def test_borrowing_with_blank_dates_keeps_the_amount_and_the_term_sentence():
    parsed = parse_borrowing(BORROWING_BLANK_DATES)
    assert parsed["amount_krw"] == 155e9 and parsed["drawdown_date"] is None and parsed["maturity_date"] is None
    assert parsed["term_hint"] == "대출기간 : 차입일로부터 3년(예정)"
    assert parsed["rate_hint"] == "금리조건 : 시중금리에 준함"

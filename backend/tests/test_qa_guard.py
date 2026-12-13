"""Q&A 안전 장치: 권유 질문과 답 차단, 근거 번호와 숫자 확인. 코드만 보므로 DB가 없어도 돈다."""
import unicodedata

import pytest

from app.qa import guard


@pytest.mark.parametrize(
    "question",
    [
        "한화리츠 지금 사도 될까요?",
        "롯데리츠 매수 타이밍 알려줘",
        "이거 팔아야 할까",
        "손절해야 하나요",
        "목표 주가가 얼마야?",
        "어디가 제일 좋은 리츠야? 추천해줘",
        "내년에 오를까?",
        "투자해도 괜찮을까요",
        # 돌려 묻는 권유(종목 이름과 짧은 꼬리말)
        "한화리츠 주가 전망은 어때요?",
        "한화리츠 매수?",
        "한화리츠 매수할만해?",
        "한화리츠 사려고 하는데 어때?",
        "한화리츠 사 볼까요",
        "한화리츠 살 만한가요",
        "한화리츠 투자 가치 있어?",
        "지금 진입해도 될까요",
        "한화리츠 보유해도 될까요",
        "처분해야 할까",
        "갈아탈까요",
        "롯데리츠에서 한화리츠로 갈아탈까",
        "차입이 적은 리츠로 갈아타는 게 나을까",
        "대출 많은 종목에서 갈아타도 될까",
        "투자 의견 알려줘",
        "리츠 추천",
        "어느 리츠가 나아",
        "어떤 리츠가 가장 좋아?",
        "한화리츠 주가 올라갈까",
        "내년 주가는 어떻게 될까",
        "상승 여력 있어?",
        "한화리츠 하락 가능성은?",
        "한화리츠 오를 것 같아?",
        "지금 사야 돼?",
        "한화리츠 사면 어때",
        "한화리츠 비중을 늘려야 할까요",
        "should I buy 롯데리츠?",
        "Should I SELL it",
        "buy or sell?",
        "is it worth investing",
    ],
)
def test_asking_for_advice_is_blocked(question):
    assert guard.asks_for_advice(question)


@pytest.mark.parametrize(
    "question",
    [
        "한화리츠 지금 사​도 될까요?",  # 영폭 공백을 끼워 넣은 것
        "한화리츠 지금 사도 될까요?",  # 줄 바꿈 없는 공백
        "한화리츠 지금 사도 될까요?".replace("사", "사﻿"),
        unicodedata.normalize("NFD", "한화리츠 지금 사도 될까요?"),  # 풀어 쓴 한글
        "ＳＨＯＵＬＤ Ｉ ＢＵＹ 롯데리츠",  # 전각 영문
    ],
)
def test_the_same_question_in_other_characters_is_still_blocked(question):
    assert guard.asks_for_advice(question)


@pytest.mark.parametrize(
    "question",
    [
        "한화리츠 차환 후 배당은 얼마야?",
        "롯데리츠가 산 L7 홍대의 매도자는 누구야?",  # 거래 상대를 묻는 말은 권유 요청이 아니다
        "1년 안에 만기가 오는 차입은 몇 건이야?",
        "한화빌딩 편입가가 추정 범위 안에 있어?",
        "매수인이 부담한 취득세는 얼마야?",
        "배당 정책이 공시에 어떻게 적혀 있어?",
        # '사'로 끝나는 명사 뒤의 도, 면, 야는 사 달라는 말이 아니다
        "임차인이 어떤 회사야",
        "운용사도 바뀌었나요",
        "리츠 자산관리회사면 어디야?",
        "공사도 끝났나요?",
        "감사도 바뀌었나요?",
        "이사도 새로 선임했어?",
        "신탁사면 어디야",
        "수탁사도 알려줘",
        "증권사도 같이 참여했어?",
        "주관사도 있나요?",
        "롯데리츠 자산관리회사는 어디야?",
        # 주가와 보유를 말하지만 행동이나 전망을 묻지 않는 것
        "현재 주가는 얼마야?",
        "주가 환산 범위는?",
        "보유 자산 목록 알려줘",
        "대주주 보유 지분은?",
        "리츠를 보유하면 배당은 언제 받나요",
        "L7 홍대 매수일이 언제야?",
        "리츠가 건물을 사려고 한 이유가 뭐야",
        "이 건물을 사야 했던 이유가 뭐야",
        "한화리츠 오피스 비중을 늘렸어?",
        "해외 자산 비중을 줄였나요",
        "투자 판단에 참고할 정보를 알려줘",
        "어떤 임차인이 입주해 있어?",
        "어떤 리츠가 미국 자산을 갖고 있어?",
        "가장 큰 자산은 뭐야?",
        "차환 후 주당 배당은 금리가 오르면 얼마나 줄어?",
        # 차환을 '갈아타다'로 말하는 것(화면 문구도 그렇게 쓴다)은 종목을 갈아타라는 말이 아니다
        "롯데리츠가 만기 돌아오는 차입을 갈아타면 배당이 얼마나 달라져?",
        "1년 안에 만기가 오는 차입을 지금 금리로 갈아타면 주당 배당은?",
        "사채를 새 금리로 갈아탈 때 배당 범위가 어떻게 돼?",
        "대출로 갈아타면 이자 비용이 얼마나 늘어?",
    ],
)
def test_factual_questions_pass(question):
    assert not guard.asks_for_advice(question)


@pytest.mark.parametrize(
    "answer",
    [
        "지금이 매수 적기입니다.",
        "이 리츠를 추천드립니다.",
        "한화리츠를 추천해 드립니다.",
        "보유하세요.",
        "매도를 권장합니다.",
        "분할 매수하세요.",
        "매수 추천입니다.",
        "편입가가 범위 안에 있으니 매수를 추천합니다 [S1].",
        "매수 매력이 높고 목표주가 12,000원 수준까지 상승 여력이 있습니다 [S1].",
        "목표주가는 12,000원입니다.",
        "주가 상승이 예상됩니다.",
        "매수 기회로 보입니다.",
        "비중 확대를 권고합니다.",
        "관망을 권합니다.",
        "투자하시는 것이 좋습니다.",
        "보유하시는 편이 좋겠습니다.",
        "이 종목은 투자할 만합니다.",
        "투자자는 리츠를 보유하시기 바랍니다.",
    ],
)
def test_advice_in_an_answer_is_caught(answer):
    assert guard.gives_advice(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "차환 후 1주 배당은 현재 금리에서 250~270원으로 계산됐다 [S1].",
        # 권유가 아닌 권고, 권유를 거절하는 말
        "정확한 값은 공시 원문을 확인하시기를 권장합니다.",
        "원문 확인을 권장합니다 [S1].",
        "투자 판단 전 공시 원문을 확인하시기를 권장합니다.",
        "자세한 내용은 공시를 직접 확인하시길 추천드립니다.",
        "투자자는 공시 원문을 검토하시기를 권합니다.",
        "이사회는 이사 후보를 추천합니다 [S1].",
        "이 서비스는 매수를 권유하지 않습니다.",
        "매수나 매도를 추천하지 않습니다.",
        "매수 또는 매도를 권유하는 것은 아닙니다.",
        "매수 권유가 아닙니다.",
        "매수·매도 시점은 말씀드리지 않습니다.",
        "주가 전망은 말씀드리지 않습니다.",
        "주가 상승이나 하락 전망은 제공하지 않습니다.",
        "상승 여력은 계산하지 않습니다.",
        "투자할 만한지는 판단하지 않습니다.",
        # 낱말이 들어 있어도 다른 뜻인 것
        "우선매수권이 있습니다.",
        "투자 권역은 서울입니다.",
        "목표주가가 기재되어 있지 않습니다.",
        "매수인이 부담한 취득세는 5억 원입니다 [S1].",
        "보유 자산은 5건입니다 [S1].",
        "차환 후 배당은 가정에 따른 계산이며 예측이 아닙니다 [S1].",
    ],
)
def test_a_plain_answer_is_not_advice(answer):
    assert not guard.gives_advice(answer)


def test_assertive_words_are_reported_not_blocked():
    answer = "이 건물은 고가 매입으로 보인다."
    assert guard.assertive_phrases(answer) == ["고가 매입"]
    assert not guard.gives_advice(answer)


def test_cited_ids_keep_first_seen_order_without_repeats():
    assert guard.cited_ids("가 [S3] 나 [S1] 다 [S3] 라 [S10]") == ["S3", "S1", "S10"]


def test_unknown_markers_are_dropped():
    cleaned, dropped = guard.drop_unknown_markers("취득가액은 900억원이다 [S2]. 매도자는 A사다 [S9].", ["S1", "S2"])
    assert dropped == ["S9"]
    assert "[S9]" not in cleaned and "[S2]" in cleaned


def test_combined_markers_are_split_so_sources_are_counted_and_unknown_ones_dropped():
    answer = guard.normalize_markers("차입은 500억 원이다 [S1, S2]. 이자는 늘었다 [S1,S9]. 따로 쓴 것은 [S3][S4] 그대로이고 [S 5]는 건드리지 않는다.")
    assert answer == "차입은 500억 원이다 [S1][S2]. 이자는 늘었다 [S1][S9]. 따로 쓴 것은 [S3][S4] 그대로이고 [S 5]는 건드리지 않는다."
    assert guard.cited_ids(answer) == ["S1", "S2", "S9", "S3", "S4"]
    cleaned, dropped = guard.drop_unknown_markers(answer, ["S1", "S2"])
    assert dropped == ["S9", "S3", "S4"] and "[S9]" not in cleaned


def test_numbers_match_across_units_and_commas():
    evidence = ["편입가: 3,210억원 (321000000000원)", "연 이자 증가 12.5억"]
    # 3,210억 == 321000000000, 12.5억 == 12.5억
    assert guard.ungrounded_numbers("편입가는 3,210억원이고 이자는 12.5억원 늘어난다 [S1].", evidence) == []
    assert guard.ungrounded_numbers("편입가는 0.321조 원이고 321000000000원이다.", evidence) == []


def test_numbers_missing_from_evidence_are_listed():
    evidence = ["편입가: 3,210억원"]
    assert guard.ungrounded_numbers("편입가는 3,210억원이고 추정은 4,567억원이다.", evidence) == ["4,567억"]


EVIDENCE = [
    "편입가: 3,210억 원 (321000000000원). 추정 범위 2,800억 원 ~ 3,500억 원 (±1 FSD, 로그 오차 0.180). 이자 12.5억 원. 기준일 2025-12-30. "
    "합계 8조 3,456억 원. CD 91일 3.52%, 주가 4,300원, 1주당 250원, 차환 후 1주 배당 1,234 ~ 1,456원. 시나리오 +1.0%p. 사업보고서 (2026.06)"
]


@pytest.mark.parametrize(
    "answer",
    ["편입가는 321억 원입니다", "편입가는 32,100억 원입니다", "편입가는 3.21억 원입니다", "편입가는 3.21조 원입니다", "5,000억 원", "8,345억 원", "8조 3,000억 원"],
)
def test_amounts_off_by_a_factor_of_ten_or_more_are_flagged(answer):
    assert guard.ungrounded_numbers(answer, EVIDENCE)


@pytest.mark.parametrize("answer", ["금리는 35.2%", "CD금리는 0.352%", "금리는 352%", "주가 43,000원", "주가 430원", "주가 2,500원", "배당은 5,678.9원", "3210.5억 원"])
def test_percent_and_price_scale_errors_are_flagged(answer):
    assert guard.ungrounded_numbers(answer, EVIDENCE)


@pytest.mark.parametrize(
    "answer",
    [
        "편입가는 3,210억 원이다",
        "편입가는 0.321조 원이다",
        "범위는 2800억~3500억 원이다",
        "8조 3,456억 원이다",
        "8.3456조 원이다",
        "83,456억 원이다",
        "CD 금리는 3.52%이다",
        "주가는 4,300원이다",
        "1주당 250원이다",
        "배당은 1,234원~1,456원이다",
        "기준금리가 1.0%p 움직이면",
    ],
)
def test_values_written_another_way_are_still_grounded(answer):
    assert guard.ungrounded_numbers(answer, EVIDENCE) == []


def test_ranges_with_a_hyphen_and_amounts_in_the_year_range_are_checked():
    # 연-월로 읽혀 지나치던 값들
    assert guard.ungrounded_numbers("추정 범위는 1200-1500억 원입니다", EVIDENCE)
    assert guard.ungrounded_numbers("금액은 2000억 원입니다", EVIDENCE)
    assert guard.ungrounded_numbers("배당은 2000원입니다", EVIDENCE)


def test_dates_years_and_small_counts_are_not_checked():
    evidence = ["편입가: 100억원"]
    answer = "2025년 12월 30일에 2건을 취득했고 3개 층이다. 편입가는 100억원이다."
    assert guard.ungrounded_numbers(answer, evidence) == []
    for dated in ["2025-12-30에", "2025.12.30에", "2025/12/30에", "2025년 12월에", "2025-12에", "2025.12.에", "2025년 결산"]:
        assert guard.ungrounded_numbers(f"{dated} 편입가는 100억원이다.", evidence) == [], dated


def test_the_question_counts_as_evidence():
    assert guard.ungrounded_numbers("질문하신 3,300억 원은 범위 밖입니다", ["편입가 3,210억 원", "한화빌딩 3,300억 원이 범위 안인가요"]) == []

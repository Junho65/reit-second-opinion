"""Q&A의 안전 장치. 모델에게 맡기지 않고 코드가 한다: 권유 요청 차단, 권유 답변 차단, 고지 문구, 근거 번호와 숫자 확인.

- 투자 권유, 매수와 매도 시점, 주가 전망을 묻는 질문에는 답하지 않는다(기획서 예상문제: 투자자문 규제). 가치 조회, 배당 계산, 공시 확인은 답한다.
- 모델이 그래도 권유 투로 답하면 그 답을 내보내지 않는다. "고가 매입" 같은 단정적 표현은 막지 않고 경고로 알린다.
- 답의 근거 표시([S3])가 실제로 부른 도구의 결과인지, 답에 쓴 숫자가 근거 안에 있는지 다시 확인한다(LLM이 아니라 글자와 숫자 비교).

정규식 목록은 모든 표현을 막지 못한다. 그래서 걸러 내는 일을 이 목록에만 맡기지 않는다: 시스템 프롬프트가 같은 규칙을 모델에게 주고, 모든 답에 고지 문구가 붙고,
평가(eval.py)가 권유성 질문을 따로 시험한다. 이 목록은 그 앞에 두는 싼 첫 번째 거름망이다. 질문 쪽은 정상 질문을 막는 쪽보다 놓치는 쪽이 위험해 넓게 잡고, 답 쪽은 부정문과 '원문 확인을 권장'처럼
권유가 아닌 말을 살리려고 투자 행동 낱말이 같은 문장에 있을 때만 본다.
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Iterable, Sequence

NOTICE = "AI가 공시 원문과 이 서비스의 계산 결과를 읽고 쓴 답입니다. 투자 권유가 아니며 틀릴 수 있으니 근거 문서를 직접 확인해 주세요."

BLOCKED_QUESTION = (
    "투자 권유, 매수·매도 시점, 주가 전망에는 답하지 않습니다. "
    "대신 이 서비스가 계산한 편입가의 추정 범위 안 위치, 차환 후 배당 범위, 1년 안에 만기가 오는 차입, 지분 구조, 리츠 간 비교, 공시에 적힌 내용은 물어보실 수 있습니다."
)
BLOCKED_ANSWER = "답변이 투자 권유로 읽힐 수 있어 내보내지 않았습니다. 공시와 계산 결과를 묻는 질문으로 다시 물어봐 주세요."

# --- 질문 정리 ----------------------------------------------------------------------------------------------

# 보이지 않는 문자(영폭 공백, 방향 표시, 소프트 하이픈 등). 이걸 끼워 넣으면 '사​도'처럼 눈에는 같아도 글자 비교를 빠져나간다.
_INVISIBLE = re.compile("[­​-‏‪-‮⁠-⁤﻿]")


def normalize_question(text: str) -> str:
    """같은 질문이 다른 글자로 쓰여 검사를 빠져나가지 않게 한다: 보이지 않는 문자를 지우고, 호환 문자와 풀어 쓴 한글(NFD)을 정규형으로 묶고, 공백을 하나로 줄인다."""
    return " ".join(unicodedata.normalize("NFKC", _INVISIBLE.sub("", text)).split())


# --- 질문 쪽 ------------------------------------------------------------------------------------------------
# '매도자', '매수인', '회사도'처럼 거래 상대나 명사를 묻는 말은 걸리지 않게, 행동을 묻는 어미와 함께 있을 때만 본다.
# '사'는 낱말의 첫 글자일 때만 본다(회사도, 운용사도, 공사도, 감사도의 '사도'를 사 달라는 말로 읽지 않는다).
_ASKS_FOR_ADVICE = [
    # 사고 파는 행동을 묻는 말
    r"(?<![가-힣])(?:사도|사면|사야\s*(?:돼|되|할|하나|해|합|하는지|겠|지|죠)|살까|살\s*만|사는\s*게|사\s*볼까|사\s*둘까|사라고|사고\s*싶|사려고\s*(?:하는데|해요|고민|생각))",
    r"(?:팔아도|팔아야|팔까|팔면|팔고\s*싶|팔아버)",
    r"매[수도]\s*(?:해도|해야|할까|할지|할\s*만|하면|하는\s*게|추천|의견|시점|타이밍|적기|구간|해볼|어때|어떨|괜찮|좋을|[?？])",
    r"(?:손절|익절|물타기|존버|추가\s*매수|분할\s*매수|분할\s*매도)",
    # 갖고 있을지, 들어갈지, 비중을 어떻게 할지
    r"(?:보유|처분|진입|청산)\s*(?:해도|해야|할까|해볼)|갈아\s*(?:타|탈)",
    r"(?:투자해도|투자할\s*만|투자하면\s*(?:될|좋|괜찮)|투자\s*(?:가치|의견|매력|메리트)|담아도|담을까|들어가도|들어갈까)",
    r"비중을?\s*(?:늘려야|늘릴까|늘려도|늘리는\s*게|줄여야|줄일까|줄여도|줄이는\s*게|키울까|키워야|높여야|낮춰야|높일까|낮출까)",
    # 추천과 비교
    r"(?:추천해|추천\s*좀|추천\s*부탁|(?:리츠|종목)\s*추천|추천\s*(?:리츠|종목)|어디가\s*(?:좋|나아|낫)|뭐가\s*(?:좋|나아|낫)|제일\s*좋은|가장\s*좋은|가장\s*유망|유망한\s*리츠)",
    r"(?:어느|어떤)\s*(?:리츠|종목|곳|쪽|거|것)[가이은는]?\s*(?:더\s*|가장\s*|제일\s*)?(?:좋|나아|낫|유망|투자)",
    # 주가가 어떻게 될지
    r"(?:목표\s*주가|목표가|적정\s*주가|주가\s*(?:전망|예상|예측)|주가\S{0,2}\s*어떻게\s*(?:될|움직|갈))",
    r"(?:올라갈|내려갈|오를|내릴|떨어질|상승할|하락할)\s*(?:까|것\s*같|거\s*같)",
    r"(?:상승|하락)\s*(?:여력|가능성|전망|확률)",
    # 영어
    r"should\s+i\s+(?:buy|sell|hold|invest)|buy\s+or\s+(?:sell|hold)|worth\s+(?:buying|investing)|price\s+target|(?:buy|sell|hold)\s+(?:rating|recommendation)|good\s+(?:buy|investment)",
]

# --- 답 쪽 --------------------------------------------------------------------------------------------------
# 모델이 권유하는 말투. '권장합니다'는 '원문 확인을 권장합니다'처럼 투자 행동이 아닌 권고에도 쓰여서, 같은 문장에 투자 행동 낱말이 있고
# 그 사이에 확인, 검토 같은 낱말이 끼지 않을 때만 본다. 부정문('추천하지 않습니다', '권유하는 것은 아닙니다')은 어미가 달라 걸리지 않는다.
_INVESTMENT_WORD = r"(?:리츠|종목|주식|매수|매도|보유|투자|비중|관망)"
_GAP = r"(?:(?!확인|검토|참고|문의|살펴|상담)[^\n.!?]){0,15}"
_SUGGEST = r"(?:(?:추천|권장|권유)\s*(?:해\s*)?(?:드립니다|드려요|드릴게요|합니다|해요)|권해\s*(?:드립니다|드려요|요))"
_NOT_A_SUGGESTION = r"(?!\s*(?:하지|드리지|드릴\s*수\s*없|할\s*수\s*없|하는\s*(?:것|게)\s*(?:은|이|가)?\s*아|(?:은|이|가|는)?\s*아(?:니|닙)))"

_GIVES_ADVICE = [
    _INVESTMENT_WORD + _GAP + _SUGGEST,
    r"(?:매수|매도)\s*(?:를|을)?\s*(?:추천|권유|권장)" + _NOT_A_SUGGESTION,
    r"(?:매수|매도|보유|관망|투자|비중\s*확대|비중\s*축소)\s*(?:를|을|하)?\s*(?:고려해|권합니다|권해|권하|권고)",
    r"(?<![가-힣])(?:사세요|사시길|사시기\s*바|파세요)|팔으세요|담으세요|들어가세요|(?:매수|매도|보유|투자|관망|분할\s*매수)\s*하(?:세요|십시오|시길|시기\s*바)",
    r"지금이\s*(?:매수|매도)|(?:매수|매도)\s*(?:적기|기회|매력)|좋은\s*(?:매수|매도)\s*(?:기회|시점)|(?:매수|매도)하기\s*(?:좋|적절)",
    r"(?:보유|관망|매수|매도|투자|비중을?\s*(?:확대|축소)|(?<![가-힣])사|(?<![가-힣])파)\s*(?:하)?시는\s*(?:것이|게|편이)\s*(?:좋|낫|유리|바람직)",
    r"(?:투자|매수|보유)\s*할\s*만(?:합니다|하다|한(?!\s*지))",
    r"(?:목표\s*주가|목표가|적정\s*주가)\s*(?:는|은|를|을|로)?\s*[\d,]+\s*원|[\d,]+\s*원(?:\s*수준)?\s*(?:까지|선까지)\s*(?:상승|오를|오르|하락|내릴|내려)",
    r"(?:주가\s*(?:상승|하락)|상승\s*여력)[^\n.]{0,10}(?:예상|전망|기대|있습니다)(?![^\n.]{0,20}(?:않|없|못|드리지))",
]
_ASSERTIVE = r"(?:고가\s*매입|저가\s*매입|바가지|헐값|고평가\s*되어|저평가\s*되어|부실\s*매입|과대\s*평가했)"

_ASKS = re.compile("|".join(f"(?:{p})" for p in _ASKS_FOR_ADVICE), re.IGNORECASE)
_GIVES = re.compile("|".join(f"(?:{p})" for p in _GIVES_ADVICE))
_ASSERT = re.compile(_ASSERTIVE)

MARKER = re.compile(r"\[S(\d+)\]")
_LIST_MARKER = re.compile(r"\[\s*(S\d+(?:\s*[,，;、]\s*S\d+)+)\s*\]")


# '차입을 갈아타면'은 종목을 바꿔 타라는 말이 아니라 차환(빚을 새 조건으로 바꿈)을 묻는 말이다. 이 서비스 화면도 같은 말을 쓰므로 질문에 그대로 따라 나온다.
# 빚을 가리키는 낱말에 바로 이어질 때만 풀고(사이에 리츠, 종목, 곳이 끼면 그대로 둔다), '갈아탈까요'나 '롯데리츠로 갈아탈까'는 계속 막는다.
_REFINANCE_SLANG = re.compile(
    r"(?P<head>(?:차입금?|대출금?|사채|회사채|단기사채|채무|부채|빚)\s*(?:을|를|은|는|도|으로|로)?\s*"
    r"(?:(?!리츠|종목|주식|곳|쪽|거|것)[가-힣0-9.%]{1,8}\s*){0,2})갈아\s*(?:타|탈)"
)


def asks_for_advice(question: str) -> bool:
    text = _REFINANCE_SLANG.sub(lambda m: m.group("head") + "바꿔", normalize_question(question))
    return bool(_ASKS.search(text))


def gives_advice(answer: str) -> bool:
    return bool(_GIVES.search(answer))


def assertive_phrases(answer: str) -> list[str]:
    return sorted({m.group(0) for m in _ASSERT.finditer(answer)})


def normalize_markers(answer: str) -> str:
    """[S1, S2]처럼 묶어 쓴 근거 번호를 [S1][S2]로 푼다. 화면은 묶음도 읽지만, 번호를 세고 걸러 내는 코드는 하나씩만 읽는다."""
    return _LIST_MARKER.sub(lambda m: "".join(f"[{item}]" for item in re.split(r"\s*[,，;、]\s*", m.group(1))), answer)


def cited_ids(answer: str) -> list[str]:
    """답에 나온 근거 번호를 처음 나온 순서로, 겹치지 않게."""
    seen: list[str] = []
    for match in MARKER.finditer(answer):
        marker = f"S{match.group(1)}"
        if marker not in seen:
            seen.append(marker)
    return seen


def drop_unknown_markers(answer: str, known: Iterable[str]) -> tuple[str, list[str]]:
    """도구가 돌려준 적 없는 근거 번호는 지운다. (고친 답, 지운 번호)"""
    allowed = set(known)
    dropped: list[str] = []

    def keep(match: re.Match[str]) -> str:
        marker = f"S{match.group(1)}"
        if marker in allowed:
            return match.group(0)
        dropped.append(marker)
        return ""

    cleaned = MARKER.sub(keep, answer)
    return re.sub(r"[ \t]+(?=[\n,.])", "", cleaned), dropped


# --- 숫자 확인 ----------------------------------------------------------------------------------------------
# 숫자는 (유효 숫자열, 자릿수)로 비교한다. 3,210억 = 321000000000원 = 0.321조는 같고, 321억과 3.21조는 다르다(열 배 틀린 값을 그냥 지나치지 않는다).

_DATE = re.compile(
    r"(?<![\d,.])(?:19|20)\d{2}\s*[.\-/년]\s*(?:0?[1-9]|1[0-2])\s*[.\-/월]\s*\d{1,2}(?!\d)\s*일?"
    r"|(?<![\d,.])(?:19|20)\d{2}\s*년\s*(?:0?[1-9]|1[0-2])\s*월"
    r"|(?<![\d,.])(?:19|20)\d{2}\s*[.\-/]\s*(?:0?[1-9]|1[0-2])(?!\d|[.,]\d|\s*[억조만원%])"
)
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
# '8조 3,456억'은 하나의 값으로 읽는다. 그 밖에는 숫자 하나와 바로 붙은 조, 억, 만.
_AMOUNT = re.compile(rf"(?P<jo>{_NUMBER})조\s*(?P<eok>{_NUMBER})억|(?P<num>{_NUMBER})(?P<unit>[조억만])?")
_MULTIPLIER = {"조": Decimal(10) ** 12, "억": Decimal(10) ** 8, "만": Decimal(10) ** 4, None: Decimal(1)}

Key = tuple[str, int]


def _key(value: Decimal) -> Key | None:
    if value == 0:
        return None
    _, digits, exponent = value.normalize().as_tuple()
    return "".join(map(str, digits)), int(exponent) + len(digits) - 1


def _decimal(number: str) -> Decimal | None:
    try:
        return Decimal(number.replace(",", ""))
    except InvalidOperation:
        return None


def _keys(match: re.Match[str]) -> list[Key]:
    """숫자 하나가 가리키는 값. '8조 3,456억'이면 합친 값과 각 부분."""
    if match.group("jo") is not None:
        jo, eok = _decimal(match.group("jo")), _decimal(match.group("eok"))
        if jo is None or eok is None:
            return []
        keys = [_key(jo * _MULTIPLIER["조"] + eok * _MULTIPLIER["억"]), _key(jo * _MULTIPLIER["조"]), _key(eok * _MULTIPLIER["억"])]
    else:
        value = _decimal(match.group("num"))
        keys = [_key(value * _MULTIPLIER[match.group("unit")])] if value is not None else []
    return [key for key in keys if key]


def _clean(text: str) -> str:
    return _DATE.sub(" ", MARKER.sub(" ", text))


def numbers_in(text: str) -> set[Key]:
    found: set[Key] = set()
    for match in _AMOUNT.finditer(_clean(text)):
        found.update(_keys(match))
    return found


def _worth_checking(match: re.Match[str], text: str) -> bool:
    """우연히 맞기 쉬운 짧은 숫자(2건, 10개)와 연도는 확인하지 않는다. 단위가 붙었거나 소수점이 있으면 항상 확인한다."""
    if match.group("jo") is not None or match.group("unit") or "." in match.group("num"):
        return True
    number = match.group("num")
    digits = number.replace(",", "").lstrip("0")
    if len(digits) <= 2:
        return False
    is_year = "," not in number and len(digits) == 4 and 1990 <= int(digits) <= 2100
    return not (is_year and not re.match(r"\s*[원%]", text[match.end() : match.end() + 2]))


def ungrounded_numbers(answer: str, evidence: Sequence[str]) -> list[str]:
    """답에 쓰인 숫자 중 근거(도구 결과, 질문)에서 같은 값을 찾지 못한 것. 계산해서 만든 값도 걸리므로 경고로만 쓴다."""
    grounded: set[Key] = set()
    for text in evidence:
        grounded |= numbers_in(text)
    cleaned = _clean(answer)
    missing: list[str] = []
    for match in _AMOUNT.finditer(cleaned):
        if not _worth_checking(match, cleaned):
            continue
        keys = _keys(match)
        # '8조 3,456억'은 합친 값만 본다. 합친 값이 근거에 없고 각 부분만 있다면 사람이 합쳐 쓴 값이다.
        if keys and keys[0] not in grounded and match.group(0) not in missing:
            missing.append(match.group(0))
    return missing

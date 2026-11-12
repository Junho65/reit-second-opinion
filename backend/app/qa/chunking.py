"""공시 원문 -> 목차 단위 문단. 순수 함수라서 네트워크도 DB도 쓰지 않는다.

documents.py가 원문을 Block(목차 경로 + 문단 한 줄 또는 표 한 개)으로 나누어 주면, 여기서 같은 목차 아래의 블록을 이어 붙여
글자 수 700~900쯤의 조각(Passage)으로 만든다.

규칙
- 조각은 목차 경로가 다른 블록에 걸치지 않는다. 경로는 "II. 사업의 내용 > 3. 자금조달"처럼 ' > '로 잇고 Passage.section에 둔다.
- 표의 행은 가운데서 자르지 않는다. 긴 표는 행 단위로 나누고, 나뉜 조각마다 머리글 행을 되풀이해 앞에 붙인다.
  (한 행이 ROW_MAX를 넘는 표는 칸 안에 서술문을 넣은 것이라 문단처럼 문장 경계에서 자른다.)
- 문단은 문장 경계에서 자르고, 문장이 한도보다 길면 공백에서 자른다.
- 너무 짧은 조각, '해당사항 없음' 같은 상투 조각, 확인서·목차 같은 형식 구절, 투자 질문과 먼 목차(LOW_VALUE_TITLES)는 버린다. 남은 조각에 0부터 순서 번호를 붙인다(같은 입력이면 항상 같다).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby
from typing import Iterable, Sequence

MAX_CHARS = 700  # 조각 하나의 글자 수 한도(큰 행 하나는 넘을 수 있다). 한글 1.7자가 1토큰이라 이 정도여야 벡터 입력 한도(512토큰)에 거의 다 들어간다
MIN_CHARS = 50  # 이보다 짧은 조각은 버린다
TAIL_CHARS = 150  # 한 목차의 마지막 조각이 이보다 짧으면 앞 조각에 붙인다
ROW_MAX = 1500  # 표의 한 행이 이보다 길면 칸 안의 서술문이라 보고 문단처럼 자른다(벡터 입력은 512토큰까지만 읽는다)
SEPARATOR = " > "

# 목차 경로의 어느 단계라도 이 제목(공백 제거)이면 그 아래 조각은 쓰지 않는다. 내용이 없는 형식 구절이다.
DROP_TITLES = frozenset({"목차", "【대표이사등의확인】", "대표이사등의확인", "【전문가의확인】", "전문가의확인", "전문가와의이해관계"})

# 투자 판단이나 가치·차환 질문과 거리가 먼 목차(지배구조, 임직원, 자본변동표·현금흐름표)는 벡터를 만드는 시간(전체의 약 20%)을 아끼려고 기본으로 뺀다.
# 제목(공백 제거)에 아래 글이 들어 있으면 그 아래 조각을 쓰지 않는다. chunk_blocks(skip_titles=())로 모두 담을 수 있다.
LOW_VALUE_TITLES = ("이사회등회사의기관에관한사항", "임원및직원등에관한사항", "임원의보수", "자본변동표", "현금흐름표")

_SENTENCE_END = re.compile(r"(?<=[가-힣A-Za-z\)\]%][.?!])\s+")
_NO_CONTENT = re.compile(r"해당\s*(사항)?\s*(은|이|가)?\s*(전혀\s*)?(없|무)")


@dataclass(frozen=True)
class Block:
    """같은 목차 경로 아래의 문단 하나(kind='text', lines는 길이 1) 또는 표 하나(kind='table', lines는 행마다 ' | '로 이은 글)."""

    path: tuple[str, ...]
    kind: str
    lines: tuple[str, ...]
    header_rows: int = 0  # 표에서 맨 앞 몇 행이 머리글인지


@dataclass(frozen=True)
class Passage:
    ordinal: int
    section: str | None
    text: str


def split_text(text: str, limit: int) -> list[str]:
    """limit 안으로 문장 경계에서 자른다. 문장 하나가 limit보다 길면 공백에서, 공백이 없으면 limit 글자에서 자른다."""
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            head, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                pieces.append(current)
                current = ""
            pieces.append(head)
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def _pack(blocks: Iterable[Block], max_chars: int) -> list[str]:
    """같은 경로의 블록들을 조각 글로 묶는다."""
    chunks: list[tuple[list[str], list[str]]] = []  # (되풀이한 머리글 줄, 본문 줄)
    head: list[str] = []
    body: list[str] = []
    size = 0
    repeat: list[str] = []  # 표 한가운데에서 조각이 나뉘면 다음 조각 앞에 붙일 머리글 행

    def flush() -> None:
        nonlocal head, body, size
        if body:
            chunks.append((head, body))
        head, body, size = [], [], 0

    def add(line: str, *, repeating: bool) -> None:
        nonlocal head, size
        cost = len(line) + 1
        # 머리글 행만 담은 조각은 만들지 않는다: 첫 본문 행이 한도를 넘겨도 머리글과 함께 둔다.
        if body and size + cost > max_chars and not (repeating and body == repeat):
            flush()
        if not body and repeating:
            head = list(repeat)
            size = sum(len(h) + 1 for h in head)
        body.append(line)
        size += cost

    for block in blocks:
        if block.kind == "text":
            for line in block.lines:
                for piece in split_text(line, max_chars):
                    add(piece, repeating=False)
            continue
        header = list(block.lines[: block.header_rows])
        if sum(len(h) + 1 for h in header) > max_chars // 2:
            header = []  # 머리글이 너무 길면 되풀이하면 본문이 밀려난다
        repeat = []
        for index, row in enumerate(block.lines):
            if index == block.header_rows:
                repeat = header
            repeating = index >= block.header_rows and bool(header)
            for piece in split_text(row, max_chars) if len(row) > ROW_MAX else [row]:
                add(piece, repeating=repeating)
        repeat = []
    flush()

    # 한 목차의 꼬리가 짧으면 앞 조각의 본문에 붙인다(꼬리에 되풀이된 머리글은 앞 조각에 이미 있다).
    if len(chunks) >= 2:
        tail_body = "\n".join(chunks[-1][1])
        previous = "\n".join(chunks[-2][0] + chunks[-2][1])
        if len(tail_body) < TAIL_CHARS and len(previous) + 1 + len(tail_body) <= max_chars * 5 // 4:
            chunks[-2][1].extend(chunks[-1][1])
            chunks.pop()
    return ["\n".join(h + b) for h, b in chunks]


def _is_filler(path: Sequence[str], text: str, min_chars: int, skip_titles: Sequence[str]) -> bool:
    if len(text) < min_chars:
        return True
    compact_titles = [re.sub(r"\s+", "", title) for title in path]
    if any(title in DROP_TITLES for title in compact_titles):
        return True
    if any(word in title for title in compact_titles for word in skip_titles):
        return True
    compact = len(re.sub(r"[\s|]+", "", text))
    return compact < 120 and _NO_CONTENT.search(text) is not None


def chunk_blocks(
    blocks: Iterable[Block],
    *,
    max_chars: int = MAX_CHARS,
    min_chars: int = MIN_CHARS,
    skip_titles: Sequence[str] = LOW_VALUE_TITLES,
) -> list[Passage]:
    """Block 목록(원문 순서) -> Passage 목록. 같은 입력이면 항상 같은 결과다."""
    texts: list[tuple[tuple[str, ...], str]] = []
    for path, group in groupby(blocks, key=lambda b: b.path):
        texts.extend((path, text) for text in _pack(group, max_chars))
    kept = [(path, text) for path, text in texts if not _is_filler(path, text, min_chars, skip_titles)]
    return [Passage(i, SEPARATOR.join(path) or None, text) for i, (path, text) in enumerate(kept)]


def embedding_text(report_name: str, passage_section: str | None, text: str) -> str:
    """벡터를 만들 글. 보고서 이름과 목차 경로를 앞에 붙여 조각만으로는 모르는 맥락을 알려 준다."""
    head = report_name if not passage_section else f"{report_name}{SEPARATOR}{passage_section}"
    return f"{head}\n{text}"

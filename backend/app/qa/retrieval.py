"""공시 문단 검색: 벡터(pgvector 코사인) + 낱말(strpos) 두 길을 따로 찾아 역순위 합(RRF)으로 합친다.

- 벡터 길은 뜻이 비슷한 문단을 찾는다. 하지만 "151호", "Illini Tower", "3.67%", "2026.06.30"처럼 글자 그대로 맞아야 하는 말에는 약하다.
- 낱말 길은 질문에서 뽑은 낱말(숫자·영문·한글 명사)이 문단, 목차 제목, 리츠 이름, 보고서 이름에 그대로 들어 있는지 strpos로 보고, 드문 낱말일수록
  무겁게(IDF) 더해 순위를 매긴다. 한글 조사는 떼고, 날짜는 "2026-06-30", "2026.06.30", "2026년 6월 30일"을 모두 같은 낱말로 본다.
  (pg_trgm의 word_similarity, ts_rank 'simple'과 견준 결과는 tools/qa_retrieval_bench.py와 보고서에 있다.)
- 합칠 때는 두 길 모두 앞 10개(FUSION_DEPTH)만 본다. 후보를 40개씩 다 합치면 낱말 길이 확실히 맞힌 1~3등이 벡터 길의 낮은 순위 후보에 밀려
  72문항에서 hit@3이 91.7%에서 77.8%로 떨어졌다. 5~10개 사이는 차이가 1~2문항이라 10으로 두었다.
- 질문은 모두 바인드 인자로만 SQL에 들어가고, strpos라서 %, _ 같은 글자가 특별한 뜻을 갖지 않는다.

Hit.score는 클수록 관련이 크다. hybrid는 RRF 점수를 이론상 최댓값으로 나눠 0~1로, dense는 코사인 유사도, keyword는 IDF 합을 최대 가능 합으로 나눈 0~1이다.
"""
from __future__ import annotations

import argparse
import logging
import math
import operator
import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import date
from functools import reduce
from typing import Sequence

from sqlalchemy import Select, case, desc, func, or_, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from app.models import Chunk, Disclosure, Reit
from app.qa.embedding import Embedder, ModelMissing, get_embedder

log = logging.getLogger(__name__)

MAX_QUERY_CHARS = 1000  # 이보다 긴 질문은 앞부분만 쓴다
MAX_TERMS = 12
CANDIDATES = 40  # 두 길이 각각 이만큼 후보를 가져온다
FUSION_DEPTH = 10  # 합칠 때는 각 길의 앞 10개만 본다. 40개까지 보면 낱말 길의 확실한 1~3등이 벡터 길의 40개 후보에 묻힌다(tools/qa_retrieval_bench.py --fusion)
RRF_K = 60
EF_SEARCH = 100
MODES = ("hybrid", "dense", "keyword")


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    rcept_no: str
    reit_id: int
    reit: str
    report_name: str
    kind: str | None
    filed_at: date | None
    section: str | None
    text: str
    url: str | None
    score: float


# --- 질문에서 낱말 뽑기 ----------------------------------------------------------------------------------------------

_PARTICLES = (
    "에서는", "으로는", "에서도", "으로도", "에게는", "까지는", "부터는", "이라는", "라는", "에서", "으로", "에게", "까지", "부터", "보다", "처럼", "이나", "이며", "이고",
    "인지", "인가", "이다", "입니다", "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만", "나", "며", "고",
)
_STOPWORDS = frozenset(
    "무엇 뭐 얼마 언제 어디 어떤 어떻게 몇 알려줘 알려주세요 알려 있나요 있는지 있나 인가요 입니까 해줘 대한 관한 관련 내용 정보 이번 최근 현재 어느 누구 얼마나 "
    "무슨 왜 그리고 또는 하는 하고 해서 한다 합니까 되나요 되는지 인지 있는 있습니까 얼마인가요 어떻게 되나 해당 모든 각각 대해 위한 따른 통해".split()
)
_DATE = re.compile(r"(?<!\d)(\d{4})\s*[.\-/년]\s*(\d{1,2})\s*[.\-/월]\s*(\d{1,2})\s*일?(?!\d)")
_TRIM = " \t\r\n\"'“”‘’()[]{}<>?!,;:~·.…"  # 낱말 가장자리에서만 뗀다: 문장 끝 마침표("Tower.", "3.67%.")는 떼고 숫자 안의 점은 그대로 둔다
# 공백 말고도 쉼표, 가운뎃점, 빗금으로 이어 쓴 낱말("롯데리츠,한화리츠", "L7/홍대")을 가른다. 숫자 사이의 쉼표와 빗금(3,210억)은 가르지 않는다.
_SPLIT = re.compile(r"[\s;·…]+|(?<!\d),|,(?!\d)|(?<!\d)/|/(?!\d)")


_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)(원|%|억원|억|만원|백만원|천원|주|배|회|년|개|명|건|일)?")


@dataclass(frozen=True)
class Term:
    label: str
    patterns: tuple[str, ...]  # 하나라도 들어 있으면 맞은 것
    regexes: tuple[str, ...] = ()  # 이 정규식 중 하나가 문단에 맞아도 맞은 것(숫자는 앞뒤가 숫자가 아닐 때만 센다)


_MIXED_PARTICLE = re.compile(r"(.*[0-9A-Za-z%호원억만천조주층동실㎡])(?:에서|으로|부터|까지|은|는|이|가|을|를|의|에|로|와|과|도|만|인|이나|이며)")


def _strip_particle(word: str) -> str:
    """한글 단어 끝의 조사를 뗀다(남는 글자가 2자 이상일 때만). 숫자나 영문이 든 낱말은 단위(호, 원, % ...)로 끝나는 앞부분만 남긴다."""
    if re.search(r"[0-9A-Za-z]", word):
        match = _MIXED_PARTICLE.fullmatch(word)
        return match.group(1) if match else word
    for particle in _PARTICLES:
        if word.endswith(particle) and len(word) - len(particle) >= 2:
            return word[: -len(particle)]
    return word


# 질문은 NFKC로 정규화되지만(㎡ -> m2, ㈜ -> (주)) 색인된 본문에는 원래 글자가 그대로 있다. 질문 쪽에서 원래 꼴도 함께 찾아, 다시 색인하지 않고도 맞게 한다.
_COMPAT_SPELLINGS = (("m2", ("㎡", "m²")), ("m3", ("㎥", "m³")), ("km2", ("㎢", "km²")), ("km", ("㎞",)), ("kg", ("㎏",)), ("(주)", ("㈜",)))


def _spellings(value: str) -> tuple[str, ...]:
    out = [value]
    if value.startswith("주)"):  # '(주)한화'의 앞 괄호는 낱말 가장자리라서 이미 떼였다
        out.append("㈜" + value[2:])
    if value.endswith("(주"):
        out.append(value[:-2] + "㈜")
    for source, replacements in _COMPAT_SPELLINGS:
        if re.search(re.escape(source), value, re.IGNORECASE):
            out.extend(re.sub(re.escape(source), replacement, value, flags=re.IGNORECASE) for replacement in replacements)
    return tuple(dict.fromkeys(out))


def _variants(value: str) -> tuple[str, ...]:
    """영문이 든 낱말은 대소문자 몇 가지를 함께 찾는다(ILIKE보다 strpos가 8배쯤 빨라서, 소문자·대문자·첫 글자만 대문자인 꼴로 대신한다)."""
    if not re.search(r"[A-Za-z]", value):
        return (value,)
    return tuple(dict.fromkeys((value, value.lower(), value.upper(), value.title(), value.capitalize())))


def query_terms(query: str, *, limit: int = MAX_TERMS) -> list[Term]:
    """질문에서 글자 그대로 찾을 낱말을 뽑는다(중복 없이, 앞에서부터 limit개)."""
    query = unicodedata.normalize("NFKC", query)[:MAX_QUERY_CHARS]
    terms: list[Term] = []
    seen: set[str] = set()

    def add(label: str, *patterns: str, regexes: Sequence[str] = ()) -> None:
        key = label.lower()
        if key not in seen and len(terms) < limit:
            seen.add(key)
            terms.append(Term(label, tuple(dict.fromkeys(v for p in patterns for spelling in _spellings(p) for v in _variants(spelling))), tuple(regexes)))

    for y, m, d in _DATE.findall(query):
        mi, di = int(m), int(d)
        add(
            f"{y}-{mi:02d}-{di:02d}",
            f"{y}-{mi:02d}-{di:02d}",
            f"{y}.{mi:02d}.{di:02d}",
            f"{y}. {mi:02d}. {di:02d}",
            f"{y}년 {mi:02d}월 {di:02d}일",
            f"{y}년 {mi}월 {di}일",
            f"{y}년{mi:02d}월{di:02d}일",
            f"{y}/{mi:02d}/{di:02d}",
        )
    query = _DATE.sub(" ", query)
    for raw in _SPLIT.split(query):
        word = raw.strip(_TRIM)
        if not word:
            continue
        word = _strip_particle(word.strip(_TRIM))
        if word in _STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        if re.fullmatch(r"[가-힣]+", word):
            if len(word) >= 2:
                add(word, word)
            continue
        number = _NUMBER.fullmatch(word)
        if number:
            # "72원", "1.35%"처럼 단위가 붙은 숫자는 서식에서 단위 없이 칸에 적힌 경우가 많다. 숫자만 따로, 앞뒤가 숫자가 아닐 때만 맞춘다.
            core = re.escape(number.group(1))
            regex = rf"(^|[^0-9.,]){core}($|[^0-9.,]|[.,]($|[^0-9]))"  # 72는 72, 72원, 72. 에 맞고 72,500, 72.5, 172에는 맞지 않는다
            add(word, *([word] if number.group(2) else []), regexes=[regex])
            continue
        # 영문이 들어간 낱말은 그대로, 쉼표 없는 숫자도 같이 찾는다
        patterns = [word]
        if re.fullmatch(r"[\d,]+\.?\d*[가-힣%]*", word) and "," in word:
            patterns.append(word.replace(",", ""))
        add(word, *patterns)
    return terms


# --- 후보 찾기 -------------------------------------------------------------------------------------------------------


def _filters(model_name: str | None, reit_id: int | None, kinds: Sequence[str] | None) -> list:
    conditions = []
    if model_name is not None:
        conditions += [Chunk.embedding.is_not(None), Chunk.embedding_model == model_name]
    if reit_id is not None:
        conditions.append(Chunk.reit_id == reit_id)
    if kinds:
        conditions.append(Disclosure.kind.in_(list(kinds)))
    return conditions


def _base(*columns) -> Select:
    return select(*columns).select_from(Chunk).join(Disclosure, Disclosure.id == Chunk.disclosure_id).join(Reit, Reit.id == Chunk.reit_id)


def dense_candidates(
    session: Session, embedder: Embedder, query: str, *, reit_id: int | None, kinds: Sequence[str] | None, n: int = CANDIDATES
) -> list[tuple[int, float]]:
    """(chunk id, 코사인 유사도), 가까운 순. 같은 임베딩 모델로 만든 벡터만 비교한다."""
    vector = embedder.embed([query[:MAX_QUERY_CHARS]])[0]
    distance = Chunk.embedding.cosine_distance(vector)
    # 리츠나 종류로 좁히면 HNSW가 후보를 적게 돌려줄 수 있어, 조건에 맞는 것을 더 찾아 나가게 한다(pgvector 0.8 이상).
    try:
        with session.begin_nested():
            session.execute(text("SELECT set_config('hnsw.ef_search', :v, true)"), {"v": str(EF_SEARCH)})
            session.execute(text("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"))
    except DBAPIError:  # pgvector 0.8 미만에는 iterative_scan이 없다
        pass
    rows = session.execute(
        _base(Chunk.id, distance.label("distance")).where(*_filters(embedder.model_name, reit_id, kinds)).order_by(distance).limit(n)
    ).all()
    return [(row.id, 1.0 - float(row.distance)) for row in sorted(rows, key=lambda r: r.distance)]


def _match(term: Term):
    """낱말이 문단, 목차 제목, 리츠 이름, 보고서 이름 중 어디에든 들어 있으면 맞은 것. 리츠 이름은 질문에 리츠를 적으면 그 리츠 문단을 앞세우는 역할도 한다."""
    columns = (Chunk.text, Chunk.section, Reit.name, Disclosure.report_name)
    return or_(
        *[func.strpos(column, pattern) > 0 for pattern in term.patterns for column in columns],
        *[Chunk.text.op("~")(regex) for regex in term.regexes],
    )


def keyword_candidates(
    session: Session, query: str, *, reit_id: int | None, kinds: Sequence[str] | None, n: int = CANDIDATES
) -> list[tuple[int, float]]:
    """(chunk id, 점수 0~1), 높은 순. 질문의 낱말이 많이, 그리고 드문 낱말이 들어 있을수록 높다."""
    terms = query_terms(query)
    if not terms:
        return []
    # 낱말의 드문 정도는 리츠·종류로 좁히기 전의 전체 문단에서 센다(좁힌 뒤에는 문단이 몇 개 안 남아 모든 낱말이 흔해 보인다).
    counts = session.execute(_base(func.count(), *[func.count().filter(_match(t)) for t in terms])).one()
    total = counts[0]
    weights: list[tuple[Term, float]] = []
    for term, df in zip(terms, counts[1:]):
        # 어디에나 있는 낱말(문단의 절반 이상)과 어디에도 없는 낱말은 점수에 보태지 않는다.
        if 0 < df <= total / 2:
            weights.append((term, math.log(1 + total / df)))
    if not weights:
        return []
    score = reduce(operator.add, [case((_match(t), w), else_=0.0) for t, w in weights])
    best = sum(w for _, w in weights)
    filters = _filters(None, reit_id, kinds)
    rows = session.execute(
        _base(Chunk.id, score.label("score")).where(*filters, or_(*[_match(t) for t, _ in weights])).order_by(desc("score"), Chunk.id).limit(n)
    ).all()
    return [(row.id, min(1.0, float(row.score) / best)) for row in rows]  # 부동소수점 오차로 1을 넘지 않게


def rrf(legs: Sequence[Sequence[tuple[int, float]]], *, k: int = RRF_K) -> list[tuple[int, float]]:
    """각 길의 순위만 보고 합친다: 점수 = 길마다 1/(k+순위)의 합. 이론상 최댓값(모든 길에서 1등)으로 나눠 0~1로 둔다."""
    fused: dict[int, float] = {}
    for leg in legs:
        for rank, (chunk_id, _) in enumerate(leg, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    best = len(legs) / (k + 1) if legs else 1.0
    return sorted(((i, s / best) for i, s in fused.items()), key=lambda pair: (-pair[1], pair[0]))


def fuse(legs: Sequence[Sequence[tuple[int, float]]], k: int) -> list[tuple[int, float]]:
    """각 길의 앞 FUSION_DEPTH개를 RRF로 합친다. 그래도 k개가 안 되면 더 깊은 후보로 채우되 점수는 앞 순위보다 높지 않게 둔다."""
    fused = rrf([leg[:FUSION_DEPTH] for leg in legs])
    if len(fused) >= k:
        return fused[:k]
    taken = {chunk_id for chunk_id, _ in fused}
    floor = fused[-1][1] if fused else 1.0
    rest = [(chunk_id, min(score, floor)) for chunk_id, score in rrf(legs) if chunk_id not in taken]
    return (fused + rest)[:k]


def load_hits(session: Session, scored: Sequence[tuple[int, float]]) -> list[Hit]:
    if not scored:
        return []
    rows = session.execute(
        select(Chunk, Disclosure, Reit.name)
        .join(Disclosure, Disclosure.id == Chunk.disclosure_id)
        .join(Reit, Reit.id == Chunk.reit_id)
        .where(Chunk.id.in_([i for i, _ in scored]))
    ).all()
    by_id = {chunk.id: (chunk, disclosure, name) for chunk, disclosure, name in rows}
    hits = []
    for chunk_id, score in scored:
        found = by_id.get(chunk_id)
        if found is None:  # 후보를 찾은 뒤 다시 색인되어 사라진 조각
            continue
        chunk, disclosure, name = found
        hits.append(
            Hit(chunk.id, disclosure.rcept_no, chunk.reit_id, name, disclosure.report_name, disclosure.kind, disclosure.filed_at, chunk.section, chunk.text, disclosure.url, score)
        )
    return hits


def search(
    session: Session,
    embedder: Embedder,
    query: str,
    *,
    reit_id: int | None = None,
    kinds: Sequence[str] | None = None,
    k: int = 6,
    mode: str = "hybrid",
) -> list[Hit]:
    """질문과 관련 있는 문단 k개, 관련이 큰 순. 질문이 비었거나 k가 0 이하면 빈 목록."""
    if mode not in MODES:
        raise ValueError(f"mode는 {', '.join(MODES)} 중 하나여야 한다")
    query = unicodedata.normalize("NFKC", query or "").strip()
    if not query or k <= 0:
        return []
    n = max(CANDIDATES, k)
    legs = []
    if mode in ("hybrid", "dense"):
        try:
            legs.append(dense_candidates(session, embedder, query, reit_id=reit_id, kinds=kinds, n=n))
        except (ModelMissing, ImportError) as exc:
            if mode == "dense":
                raise
            # 모델 파일이나 onnxruntime이 없는 서버: 질문을 벡터로 바꿀 수 없으니 낱말 길만으로 찾는다(72문항에서 hit@3 81.9%)
            log.warning("임베딩 모델을 쓸 수 없어 낱말 검색만 쓴다: %s", exc)
            mode = "keyword"
    if mode in ("hybrid", "keyword"):
        legs.append(keyword_candidates(session, query, reit_id=reit_id, kinds=kinds, n=n))
    scored = legs[0][:k] if mode != "hybrid" else fuse(legs, k)
    return load_hits(session, scored)


# --- 명령줄 ----------------------------------------------------------------------------------------------------------


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("query", help="질문")
    parser.add_argument("--reit", help="이 리츠만(이름 또는 이름의 일부)")
    parser.add_argument("--kinds", help="쉼표로 구분한 공시 종류")
    parser.add_argument("-k", type=int, default=6)
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--width", type=int, default=300, help="본문을 보여 줄 글자 수")


def run(args: argparse.Namespace) -> int:
    from app.db import get_engine
    from app.qa.corpus import find_reit
    from app.qa.embedding import ModelMissing

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()] if args.kinds else None
    with Session(get_engine()) as session:
        reit_id = find_reit(session, args.reit).id if args.reit else None
        try:
            hits = search(session, get_embedder(), args.query, reit_id=reit_id, kinds=kinds, k=args.k, mode=args.mode)
        except ModelMissing as exc:
            print(f"중단: {exc}", file=sys.stderr)
            return 2
    if not hits:
        print("찾은 문단이 없다")
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.score:.3f}] {hit.reit} {hit.report_name} ({hit.filed_at}) {hit.kind}")
        print(f"   {hit.section or '-'}  rcept_no={hit.rcept_no}  chunk={hit.chunk_id}")
        print("   " + " ".join(hit.text.split())[: args.width])
    return 0

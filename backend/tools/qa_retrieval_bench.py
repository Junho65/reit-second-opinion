"""공시 문단 검색의 hit@1/3/6을 벡터만, 낱말만, 합친 것으로 비교한다.

질문과 정답은 DB에 이미 있는 구조화 자료에서 만든다. 자산(asset)과 공시(disclosure.parsed)의 취득가액·배당기준일·차입 목적, 사업보고서의 목차,
공시 본문에 나온 영문 건물 이름을 질문에 넣고, 정답은 그 값이 나온 공시(접수번호)와 필요하면 목차다. 정답을 공시 단위로 보는 까닭은 같은 건을 정정한
공시가 따로 있고, 어느 쪽을 찾아도 답이 같기 때문이다.

비교하는 낱말 길(모두 후보 40개를 뽑고, 벡터 길과 합칠 때는 retrieval.fuse와 같이 각 길의 앞 10개만 RRF로 합친다)
  ilike     질문의 낱말을 strpos로 맞추고 IDF로 무겁게 센다(retrieval.py가 쓰는 것. 처음에는 ILIKE였다가 8배 빠른 strpos로 바꿨다)
  trgm_q    pg_trgm word_similarity(질문 전체, 문단)
  trgm_t    낱말마다 word_similarity를 더한다
  tsrank    to_tsvector('simple') 접두어 검색의 ts_rank

실행: cd backend && PYTHONUTF8=1 PYTHONPATH=. .venv/Scripts/python tools/qa_retrieval_bench.py [--json 결과.json] [--show-misses]
먼저 python -m app.qa index로 색인해야 한다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from sqlalchemy import Float, case, desc, func, literal, or_, select, text
from sqlalchemy.orm import Session

from app.db import get_engine
from app.models import Asset, Chunk, Disclosure, Reit
from app.qa.embedding import Embedder, get_embedder
from app.qa.retrieval import CANDIDATES, _base, _filters, dense_candidates, fuse, keyword_candidates, load_hits, query_terms, rrf

KS = (1, 3, 6)


@dataclass
class Question:
    category: str
    text: str
    reit: str | None
    gold: frozenset[str]  # 정답 공시의 접수번호
    section_re: str | None = None  # 있으면 목차도 맞아야 한다

    def is_hit(self, rcept_no: str, section: str | None) -> bool:
        return rcept_no in self.gold and (self.section_re is None or re.search(self.section_re, section or "") is not None)


# --- 질문 만들기 ----------------------------------------------------------------------------------------------------


def _rcepts(session: Session, reit: str, kind: str | None = None, like: str | None = None) -> frozenset[str]:
    """리츠(와 종류, 문단에 든 글)로 좁힌 공시의 접수번호."""
    query = select(Disclosure.rcept_no).join(Reit, Reit.id == Disclosure.reit_id).where(Reit.name == reit)
    if kind:
        query = query.where(Disclosure.kind == kind)
    if like:
        query = query.where(select(Chunk.id).where(Chunk.disclosure_id == Disclosure.id, Chunk.text.ilike(f"%{like}%")).exists())
    return frozenset(session.scalars(query))


def building_key(name: str) -> str | None:
    """자산 이름에서 질문에 쓸 짧은 이름. 주소만 있으면 동·지번이나 건물 이름과 호수를 쓴다."""
    name = re.sub(r"\s*건물\s*및\s*토지$", "", name).strip()
    if len(name) <= 14:
        return name
    for pattern in (r"\S*(?:빌딩|타워)\s*제?\d+호", r"\S+동\s*\d+-\d+"):
        match = re.search(pattern, name)
        if match:
            return match.group(0)
    tokens = name.split()
    return " ".join(tokens[:2]) if len(tokens) > 1 and not re.search(r"(시|도|구)$", tokens[0]) else None


def acquisition_questions(session: Session) -> list[Question]:
    out: list[Question] = []
    rows = session.execute(
        select(Asset.name, Reit.name).join(Reit, Reit.id == Asset.reit_id).where(Asset.disclosure_id.is_not(None)).order_by(Asset.acquired_at, Asset.id)
    ).all()
    for index, (asset, reit) in enumerate(rows):
        key = building_key(asset)
        gold = _rcepts(session, reit, "acquisition", key) if key else frozenset()
        if not gold:
            continue
        out.append(Question("취득", f"{reit} {key} 취득가액은 얼마인가요?", reit, gold))
        if index % 2 == 0:
            out.append(Question("취득", f"{reit}가 {key}를 언제 사들이기로 했나요", reit, gold))
    return out


def dividend_questions(session: Session) -> list[Question]:
    rows = session.execute(
        select(Reit.name, Disclosure.parsed)
        .join(Reit, Reit.id == Disclosure.reit_id)
        .where(Disclosure.kind == "dividend_decision", Disclosure.parsed.is_not(None))
        .order_by(Disclosure.filed_at.desc(), Disclosure.rcept_no.desc())
    ).all()
    out: list[Question] = []
    seen: set[str] = set()
    for reit, parsed in rows:
        if reit in seen or not parsed.get("record_date") or not parsed.get("dps_common"):
            continue
        seen.add(reit)
        same = frozenset(
            session.scalars(
                select(Disclosure.rcept_no)
                .join(Reit, Reit.id == Disclosure.reit_id)
                .where(Reit.name == reit, Disclosure.kind == "dividend_decision", Disclosure.parsed["record_date"].astext == parsed["record_date"])
            )
        )
        out.append(Question("배당", f"{reit} 배당기준일 {parsed['record_date']} 1주당 배당금과 시가배당률", reit, same))
        if len(seen) <= 4 and parsed.get("yield_pct") is not None:
            gold = frozenset(
                session.scalars(
                    select(Disclosure.rcept_no).where(
                        Disclosure.kind == "dividend_decision",
                        Disclosure.parsed["dps_common"].astext.cast(Float) == parsed["dps_common"],
                        Disclosure.parsed["yield_pct"].astext.cast(Float) == parsed["yield_pct"],
                    )
                )
            )
            out.append(Question("숫자", f"1주당 배당금 {parsed['dps_common']:g}원 시가배당률 {parsed['yield_pct']:g}% 금전배당 결정", None, gold))
        if len(seen) >= 8:
            break
    return out


def borrowing_questions(session: Session) -> list[Question]:
    rows = session.execute(
        select(Reit.name, Disclosure.parsed)
        .join(Reit, Reit.id == Disclosure.reit_id)
        .where(Disclosure.kind == "borrowing", Disclosure.parsed.is_not(None))
        .order_by(Disclosure.filed_at.desc(), Disclosure.rcept_no.desc())
    ).all()
    out: list[Question] = []
    seen: set[tuple[str, str]] = set()
    for reit, parsed in rows:
        purpose = (parsed.get("purpose") or "").strip()
        amount, maturity = parsed.get("amount_krw"), parsed.get("maturity_date")
        if not purpose or (reit, purpose) in seen or not amount or not maturity:
            continue
        seen.add((reit, purpose))
        gold = frozenset(
            session.scalars(
                select(Disclosure.rcept_no)
                .join(Reit, Reit.id == Disclosure.reit_id)
                .where(
                    Reit.name == reit,
                    Disclosure.kind == "borrowing",
                    Disclosure.parsed["amount_krw"].astext.cast(Float) == amount,
                    Disclosure.parsed["maturity_date"].astext == maturity,
                )
            )
        )
        out.append(Question("차입", f"{reit} {purpose} 차입 만기일은 언제인가요?", reit, gold))
        if len(seen) % 2 == 0:
            out.append(Question("차입", f"{reit} {amount / 1e8:,.0f}억원 차입 상환일 {maturity}", reit, gold))
        if len(seen) >= 8:
            break
    return out


# (질문 틀, 목차 정규식). 사업보고서(리츠마다 가장 최근 1건)의 그 목차 문단이 나와야 맞다.
SECTION_TEMPLATES = [
    ("{reit} 배당에 관한 사항 주당 배당금과 배당 정책", r"배당에 관한 사항"),
    ("{reit} 증권의 발행을 통한 자금조달 실적 회사채 미상환 잔액", r"증권의 발행을 통한 자금조달"),
    ("{reit} 투자부동산 공정가치 평가와 장부금액", r"투자부동산"),
    ("{reit} 차입금 및 사채의 만기와 담보 내용", r"차입금|사채"),
    ("{reit} 이사의 경영진단 및 분석의견 유동성과 자금조달", r"경영진단"),
    ("{reit} 요약재무정보 자산총계 부채총계", r"요약재무정보"),
]


def section_questions(session: Session) -> list[Question]:
    out: list[Question] = []
    big = {}
    for rcept_no, reit in session.execute(
        select(Disclosure.rcept_no, Reit.name)
        .join(Reit, Reit.id == Disclosure.reit_id)
        .where(Disclosure.kind.in_(("annual", "semiannual")), select(Chunk.id).where(Chunk.disclosure_id == Disclosure.id).exists())
        .order_by(Disclosure.filed_at, Disclosure.rcept_no)
    ):
        big[reit] = rcept_no
    names = sorted(big)
    for number, (template, pattern) in enumerate(SECTION_TEMPLATES):
        picked = 0
        for reit in names[number::3] + names:
            if picked >= 3 or any(q.text == template.format(reit=reit) for q in out):
                continue
            exists = session.scalar(
                select(Chunk.id).join(Disclosure, Disclosure.id == Chunk.disclosure_id).where(Disclosure.rcept_no == big[reit], Chunk.section.op("~")(pattern)).limit(1)
            )
            if exists:
                out.append(Question("보고서 목차", template.format(reit=reit), reit, frozenset({big[reit]}), pattern))
                picked += 1
    return out


def identifier_questions(session: Session) -> list[Question]:
    """공시 본문에 나온 영문 건물 이름(Illini Tower 같은)을 질문에 그대로 넣는다."""
    pattern = r"[A-Z][A-Za-z0-9&.]+(?: [A-Z][A-Za-z0-9&.]+){0,3} (?:Tower|Plaza|Center|Centre|Building|Park|Square)"
    rows = session.execute(
        select(Chunk.text, Reit.name)
        .join(Reit, Reit.id == Chunk.reit_id)
        .join(Disclosure, Disclosure.id == Chunk.disclosure_id)
        .where(Chunk.text.op("~")(pattern), Disclosure.kind.in_(("annual", "semiannual")))
        .order_by(Reit.name, Chunk.id)
    ).all()
    out: list[Question] = []
    seen: set[str] = set()
    for body, reit in rows:
        match = re.search(pattern, body)
        name = match.group(0) if match else None
        if not name or name in seen or len(seen) >= 6:
            continue
        gold = frozenset(
            session.scalars(select(Disclosure.rcept_no).where(select(Chunk.id).where(Chunk.disclosure_id == Disclosure.id, Chunk.text.ilike(f"%{name}%")).exists()))
        )
        if len(gold) > 6:  # 여러 리츠가 같은 이름을 쓰면 정답이 흐려진다
            continue
        seen.add(name)
        out.append(Question("식별어", f"{name} 임차인과 임대차 내용", None, gold))
    return out


# (질문, 리츠, 종류, 문단에 든 글): 풀어 쓴 말로 묻고, 정답은 DB에서 찾는다.
PARAPHRASES = [
    ("한화리츠 이마트타워 취득 예정일", "한화리츠", "acquisition", "이마트타워"),
    ("롯데리츠 롯데호텔 L7 홍대 취득가액은", "롯데리츠", "acquisition", "L7"),
    ("삼성FN리츠가 유상증자로 모은 돈을 어디에 쓰나요", "삼성FN리츠", "equity_offering", None),
    ("제이알글로벌리츠가 법원에 신청한 회생절차 내용", "제이알글로벌리츠", "major", "회생"),
    ("신한알파리츠 최근 자금 차입 조건", "신한알파리츠", "borrowing", None),
    ("SK리츠가 판교 사옥을 얼마에 샀나", "SK리츠", "acquisition", "판교사옥"),
    ("코람코라이프인프라리츠가 팔기로 한 부동산", "코람코라이프인프라리츠", "disposal", None),
    ("케이탑리츠가 사들인 오피스 호실의 매입 가격", "케이탑리츠", "acquisition", None),
    ("롯데리츠가 단기사채를 갚으려고 새로 찍은 담보부사채 금리", "롯데리츠", "borrowing", "단기사채"),
]


def paraphrase_questions(session: Session) -> list[Question]:
    out = []
    for question, reit, kind, like in PARAPHRASES:
        gold = _rcepts(session, reit, kind, like)
        if gold:
            out.append(Question("풀어 쓴 말", question, reit, gold))
    return out


def build_questions(session: Session) -> list[Question]:
    questions: list[Question] = []
    for build in (acquisition_questions, dividend_questions, borrowing_questions, section_questions, identifier_questions, paraphrase_questions):
        questions += build(session)
    return questions



# --- 대안 낱말 길 ---------------------------------------------------------------------------------------------------


def trgm_query_leg(session: Session, query: str, *, reit_id, kinds, n: int = CANDIDATES) -> list[tuple[int, float]]:
    session.execute(text("SELECT set_config('pg_trgm.word_similarity_threshold', '0.3', true)"))
    score = func.word_similarity(query, Chunk.text)
    rows = session.execute(_base(Chunk.id, score.label("s")).where(*_filters(None, reit_id, kinds), literal(query).op("<%")(Chunk.text)).order_by(desc("s"), Chunk.id).limit(n)).all()
    return [(r.id, float(r.s)) for r in rows]


def trgm_terms_leg(session: Session, query: str, *, reit_id, kinds, n: int = CANDIDATES) -> list[tuple[int, float]]:
    terms = [t.label for t in query_terms(query)]
    if not terms:
        return []
    session.execute(text("SELECT set_config('pg_trgm.word_similarity_threshold', '0.5', true)"))
    parts = [case((literal(t).op("<%")(Chunk.text), func.word_similarity(t, Chunk.text)), else_=0.0) for t in terms]
    score = sum(parts[1:], parts[0])
    rows = session.execute(_base(Chunk.id, score.label("s")).where(*_filters(None, reit_id, kinds), or_(*[literal(t).op("<%")(Chunk.text) for t in terms])).order_by(desc("s"), Chunk.id).limit(n)).all()
    return [(r.id, float(r.s)) for r in rows]


def tsrank_leg(session: Session, query: str, *, reit_id, kinds, n: int = CANDIDATES) -> list[tuple[int, float]]:
    words = [re.sub(r"[^0-9A-Za-z가-힣.]", "", t.label) for t in query_terms(query)]
    words = [w.strip(".") for w in words if len(w.strip(".")) >= 2]
    if not words:
        return []
    tsquery = func.to_tsquery("simple", " | ".join(f"{w}:*" for w in words))
    vector = func.to_tsvector("simple", Chunk.text)
    rows = session.execute(
        _base(Chunk.id, func.ts_rank(vector, tsquery).label("s")).where(*_filters(None, reit_id, kinds), vector.op("@@")(tsquery)).order_by(desc("s"), Chunk.id).limit(n)
    ).all()
    return [(r.id, float(r.s)) for r in rows]


LEGS: dict[str, Callable] = {
    "ilike": lambda s, q, **kw: keyword_candidates(s, q, **kw),
    "trgm_q": trgm_query_leg,
    "trgm_t": trgm_terms_leg,
    "tsrank": tsrank_leg,
}
VARIANTS = ["dense", "ilike", "trgm_q", "trgm_t", "tsrank", "dense+ilike", "dense+trgm_q", "dense+trgm_t", "dense+tsrank", "dense+ilike(깊이40)"]


# --- 평가 ----------------------------------------------------------------------------------------------------------


@dataclass
class Result:
    variant: str
    scope: str
    hits: dict[str, list[int]] = field(default_factory=dict)  # 종류 -> k별 맞힌 질문 수
    counts: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0


def evaluate(session: Session, embedder: Embedder, questions: Sequence[Question], scope: str, show_misses: bool = False) -> list[Result]:
    reit_ids = {name: rid for rid, name in session.execute(select(Reit.id, Reit.name))}
    results = {v: Result(v, scope) for v in VARIANTS}
    misses: dict[str, list[str]] = {v: [] for v in VARIANTS}
    for q in questions:
        reit_id = reit_ids.get(q.reit) if scope == "scoped" and q.reit else None
        kw = dict(reit_id=reit_id, kinds=None)
        legs: dict[str, list[tuple[int, float]]] = {}
        spent: dict[str, float] = {}
        t0 = time.perf_counter()
        legs["dense"] = dense_candidates(session, embedder, q.text, **kw)
        spent["dense"] = time.perf_counter() - t0
        for name, leg in LEGS.items():
            t0 = time.perf_counter()
            legs[name] = leg(session, q.text, **kw)
            spent[name] = time.perf_counter() - t0
        for variant in VARIANTS:
            if variant.endswith("(깊이40)"):
                ranked = rrf([legs["dense"], legs["ilike"]])  # 각 길의 40개를 다 합친 처음 방식
            elif "+" in variant:
                ranked = fuse([legs["dense"], legs[variant.split("+")[1]]], max(KS))  # retrieval.search와 같다(각 길의 앞 10개)
            else:
                ranked = legs[variant]
            top = load_hits(session, ranked[: max(KS)])
            flags = [any(q.is_hit(h.rcept_no, h.section) for h in top[:k]) for k in KS]
            result = results[variant]
            result.counts[q.category] = result.counts.get(q.category, 0) + 1
            row = result.hits.setdefault(q.category, [0] * len(KS))
            for i, flag in enumerate(flags):
                row[i] += flag
            result.seconds += sum(spent[p.split("(")[0]] for p in variant.split("+"))
            if show_misses and not flags[-1]:
                misses[variant].append(q.text)
    if show_misses:
        for variant in ("dense", "ilike", "dense+ilike"):
            print(f"\n[{scope}] {variant}가 6위 안에서 못 찾은 질문")
            for text_ in misses[variant]:
                print("  -", text_)
    return list(results.values())


def report(results: Sequence[Result], total: int) -> None:
    for scope in dict.fromkeys(r.scope for r in results):
        subset = [r for r in results if r.scope == scope]
        print(f"\n== {scope} (질문 {total}개) ==")
        print(f"{'변형':14s} " + " ".join(f"hit@{k:<2d}" for k in KS) + "   ms/질문")
        for r in subset:
            sums = [sum(row[i] for row in r.hits.values()) for i in range(len(KS))]
            print(f"{r.variant:14s} " + " ".join(f"{s / total:6.1%}" for s in sums) + f"   {1000 * r.seconds / total:6.0f}")
        categories = sorted(subset[0].counts)
        print("\n종류별 hit@3  " + "  ".join(f"{c}({subset[0].counts[c]})" for c in categories))
        for r in subset:
            print(f"{r.variant:14s} " + "  ".join(f"{r.hits[c][1] / r.counts[c]:>{len(c) + 4}.0%}" for c in categories))


# --- 합치는 방식 비교 -------------------------------------------------------------------------------------------------


def weighted_rrf(legs, weights, *, k: int = 60, depth: int = CANDIDATES):
    fused: dict[int, float] = {}
    for leg, weight in zip(legs, weights):
        for rank, (chunk_id, _) in enumerate(leg[:depth], start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


def blend(dense, keyword, alpha: float):
    """벡터 코사인(0.3~0.7를 0~1로 편 값)과 낱말 점수(0~1)의 가중 평균. 한쪽 길에 없는 문단은 그쪽 점수를 0으로 본다."""
    scores: dict[int, float] = {}
    for chunk_id, cos in dense:
        scores[chunk_id] = alpha * min(1.0, max(0.0, (cos - 0.3) / 0.4))
    for chunk_id, score in keyword:
        scores[chunk_id] = scores.get(chunk_id, 0.0) + (1 - alpha) * score
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


FUSIONS: dict[str, Callable] = {
    "dense": lambda d, k: d,
    "keyword": lambda d, k: k,
    "rrf k=60 깊이40": lambda d, k: weighted_rrf([d, k], [1, 1]),
    "rrf k=60 깊이20": lambda d, k: weighted_rrf([d, k], [1, 1], depth=20),
    "rrf k=60 깊이15": lambda d, k: weighted_rrf([d, k], [1, 1], depth=15),
    "rrf k=60 깊이10": lambda d, k: weighted_rrf([d, k], [1, 1], depth=10),
    "rrf k=60 깊이8": lambda d, k: weighted_rrf([d, k], [1, 1], depth=8),
    "rrf k=60 깊이5": lambda d, k: weighted_rrf([d, k], [1, 1], depth=5),
    "rrf k=30 깊이10": lambda d, k: weighted_rrf([d, k], [1, 1], k=30, depth=10),
    "rrf 낱말x1.5 깊이10": lambda d, k: weighted_rrf([d, k], [1, 1.5], depth=10),
    "rrf 낱말x1.5 깊이15": lambda d, k: weighted_rrf([d, k], [1, 1.5], depth=15),
    "rrf 낱말x2 깊이10": lambda d, k: weighted_rrf([d, k], [1, 2], depth=10),
    "blend 0.3": lambda d, k: blend(d, k, 0.3),
    "blend 0.5": lambda d, k: blend(d, k, 0.5),
    "blend 0.7": lambda d, k: blend(d, k, 0.7),
}


def fusion_report(session: Session, embedder: Embedder, questions: Sequence[Question], scopes: Sequence[str]) -> None:
    reit_ids = {name: rid for rid, name in session.execute(select(Reit.id, Reit.name))}
    for scope in scopes:
        legs = []
        for q in questions:
            reit_id = reit_ids.get(q.reit) if scope == "scoped" and q.reit else None
            legs.append((dense_candidates(session, embedder, q.text, reit_id=reit_id, kinds=None), keyword_candidates(session, q.text, reit_id=reit_id, kinds=None)))
        categories = sorted({q.category for q in questions})
        print(f"\n== 합치는 방식 ({scope}, 질문 {len(questions)}개) ==")
        print(f"{'방식':16s} hit@1  hit@3  hit@6   종류별 hit@3: " + " ".join(categories))
        for name, method in FUSIONS.items():
            sums = [0, 0, 0]
            per_cat = {c: [0, 0] for c in categories}
            for q, (dense, keyword) in zip(questions, legs):
                top = load_hits(session, method(dense, keyword)[: max(KS)])
                flags = [any(q.is_hit(h.rcept_no, h.section) for h in top[:k]) for k in KS]
                for i, flag in enumerate(flags):
                    sums[i] += flag
                per_cat[q.category][0] += flags[1]
                per_cat[q.category][1] += 1
            cats = " ".join(f"{per_cat[c][0] / per_cat[c][1]:>{len(c) + 1}.0%}" for c in categories)
            print(f"{name:16s} " + " ".join(f"{s / len(questions):5.1%}" for s in sums) + "   " + cats)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", help="결과와 질문 목록을 이 파일에 쓴다")
    parser.add_argument("--show-misses", action="store_true")
    parser.add_argument("--fusion", action="store_true", help="낱말 길을 바꾸지 않고 벡터 길과 합치는 방식만 비교한다(빠르다)")
    parser.add_argument("--scopes", default="unscoped,scoped", help="unscoped: 리츠 이름만 질문에 적음, scoped: 리츠로 좁혀 찾음")
    args = parser.parse_args()
    embedder = get_embedder()
    with Session(get_engine()) as session:
        indexed = session.scalar(select(func.count()).select_from(Chunk).where(Chunk.embedding_model == embedder.model_name))
        print(f"색인된 문단 {indexed}개 ({embedder.model_name})")
        questions = build_questions(session)
        by_category = {}
        for q in questions:
            by_category[q.category] = by_category.get(q.category, 0) + 1
        print(f"질문 {len(questions)}개: {by_category}")
        if args.fusion:
            fusion_report(session, embedder, questions, args.scopes.split(","))
            return 0
        results: list[Result] = []
        for scope in args.scopes.split(","):
            results += evaluate(session, embedder, questions, scope, args.show_misses)
    report(results, len(questions))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(
                {"model": embedder.model_name, "questions": [dict(asdict(q), gold=sorted(q.gold)) for q in questions], "results": [asdict(r) for r in results]},
                handle, ensure_ascii=False, indent=1,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""색인할 공시를 고르고, 원문을 받아 목차 단위로 자르고, 벡터를 만들어 chunk에 넣는다. 실행은 `python -m app.qa index`.

고르는 법: 리츠마다 가장 최근 사업보고서·반기보고서 1건(수백 쪽짜리 본체)과, 자금차입·부동산 취득·처분·금전배당 결정·유상증자·
주요사항·유형자산 취득 결정 공시 전부(짧은 서식).
같은 명령을 다시 돌려도 된다: 지금 쓰는 임베딩 모델로 이미 벡터가 들어 있는 공시는 건너뛴다(--rebuild면 다시 만든다).
공시마다 따로 저장(commit)하고, 한 건이 실패해도(OpenDART 오류 등) 기록만 남기고 다음으로 넘어간다.
받은 원문은 backend/artifacts/dart-docs/에 gzip으로 남겨 두어 자르는 규칙을 고쳐 다시 돌릴 때 OpenDART를 또 부르지 않는다.
"""
from __future__ import annotations

import argparse
import gzip
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Collection, Sequence

from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session

from app.config import MissingKey
from app.models import Chunk, Disclosure, Reit
from app.qa.chunking import LOW_VALUE_TITLES, Passage, chunk_blocks, embedding_text
from app.qa.documents import fetch_document, parse_document
from app.qa.embedding import Embedder, ModelMissing, get_embedder
from app.sources.http import Fetch, fetch

BIG_KINDS = ("annual", "semiannual")
SHORT_KINDS = ("borrowing", "acquisition", "disposal", "dividend_decision", "equity_offering", "major", "tangible_asset_decision")
DEFAULT_KINDS = BIG_KINDS + SHORT_KINDS
CACHE_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "dart-docs"
PAUSE_SECONDS = 0.1  # OpenDART를 연달아 부르지 않도록 사이를 둔다
EMBED_BATCH = 32  # 진행 표시를 위해 큰 보고서는 이만큼씩 나누어 벡터를 만든다
MAX_CONSECUTIVE_FAILURES = 8  # 연달아 이만큼 실패하면 한도 초과나 장애로 보고 멈춘다


@dataclass(frozen=True)
class Target:
    disclosure_id: int
    rcept_no: str
    reit_id: int
    reit: str
    report_name: str
    kind: str
    filed_at: date | None

    def label(self) -> str:
        return f"{self.reit} {self.report_name} [{self.kind}] {self.filed_at}"


@dataclass
class Prepared:
    passages: list[Passage]
    texts: list[str]  # 벡터를 만들 글(보고서 이름 + 목차 경로 + 본문)
    cached: bool


PERIOD = re.compile(r"\((\d{4})\.(\d{2})\)")


def report_period(report_name: str, filed_at: date | None) -> tuple[int, int]:
    """보고서가 다루는 기간(이름 끝의 '(2026.06)')의 (연, 월). 이름에 없으면 접수 연월."""
    match = PERIOD.search(report_name or "")
    if match:
        return int(match[1]), int(match[2])
    return (filed_at.year, filed_at.month) if filed_at else (0, 0)


def find_reit(session: Session, name: str) -> Reit:
    """이름이 같은 리츠, 없으면 이름에 그 글이 들어 있는 리츠가 하나일 때 그것."""
    exact = session.scalar(select(Reit).where(Reit.name == name))
    if exact:
        return exact
    found = session.scalars(select(Reit).where(Reit.name.ilike(f"%{name}%")).order_by(Reit.name)).all()
    if len(found) == 1:
        return found[0]
    if not found:
        raise SystemExit(f"리츠를 찾지 못했다: {name}")
    raise SystemExit(f"리츠가 여럿이다: {', '.join(r.name for r in found)}")


def select_targets(
    session: Session, *, reit: str | None = None, kinds: Sequence[str] | None = None, reports_per_reit: int = 1
) -> list[Target]:
    """색인 대상 공시, 접수일이 최근인 것부터. 사업·반기보고서는 리츠마다 최근 reports_per_reit건만 쓴다."""
    kinds = tuple(kinds or DEFAULT_KINDS)
    query = (
        select(Disclosure, Reit.name)
        .join(Reit, Reit.id == Disclosure.reit_id)
        .where(Disclosure.kind.in_(kinds))
        .order_by(Disclosure.filed_at.desc().nulls_last(), Disclosure.rcept_no.desc())
    )
    if reit:
        query = query.where(Reit.id == find_reit(session, reit).id)
    rows = session.execute(query).all()

    # 사업·반기보고서는 접수일이 아니라 보고서가 다루는 기간으로 최근 것을 고른다. 지난 기간의 보고서를 늦게 정정해 접수하면(기재정정) 접수일만으로는 그것이 앞선다.
    chosen: set[int] = set()
    big_seen: Counter[int] = Counter()
    for disclosure, _ in sorted(
        (row for row in rows if row[0].kind in BIG_KINDS),
        key=lambda row: (report_period(row[0].report_name, row[0].filed_at), row[0].filed_at or date.min, row[0].rcept_no),
        reverse=True,
    ):
        if big_seen[disclosure.reit_id] < reports_per_reit:
            big_seen[disclosure.reit_id] += 1
            chosen.add(disclosure.id)

    targets: list[Target] = []
    for disclosure, reit_name in rows:
        if disclosure.kind in BIG_KINDS and disclosure.id not in chosen:
            continue
        targets.append(
            Target(disclosure.id, disclosure.rcept_no, disclosure.reit_id, reit_name, disclosure.report_name, disclosure.kind or "", disclosure.filed_at)
        )
    return targets


def indexed_disclosure_ids(session: Session, model_name: str) -> set[int]:
    """이 임베딩 모델의 벡터가 이미 들어 있는 공시."""
    return set(
        session.scalars(
            select(Chunk.disclosure_id).where(Chunk.embedding_model == model_name, Chunk.embedding.is_not(None)).distinct()
        )
    )


def load_document(rcept_no: str, *, cache_dir: Path | None = CACHE_DIR, fetcher: Fetch = fetch, pause: float = PAUSE_SECONDS) -> tuple[str, bool]:
    """공시 본문 글. 받아 둔 것이 있으면 그것을 쓴다. (글, 캐시에서 읽었는지)."""
    cache = cache_dir / f"{rcept_no}.xml.gz" if cache_dir else None
    if cache and cache.is_file():
        try:
            with gzip.open(cache, "rt", encoding="utf-8") as handle:
                return handle.read(), True
        except (OSError, EOFError):  # 받다가 끊긴 파일
            cache.unlink(missing_ok=True)
    xml = fetch_document(rcept_no, fetcher=fetcher)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temp = cache.with_name(cache.name + ".part")
        with gzip.open(temp, "wt", encoding="utf-8") as handle:
            handle.write(xml)
        temp.replace(cache)
    time.sleep(pause)
    return xml, False


def prepare(
    target: Target,
    *,
    cache_dir: Path | None = CACHE_DIR,
    fetcher: Fetch = fetch,
    pause: float = PAUSE_SECONDS,
    skip_titles: Sequence[str] = LOW_VALUE_TITLES,
) -> Prepared:
    xml, cached = load_document(target.rcept_no, cache_dir=cache_dir, fetcher=fetcher, pause=pause)
    passages = chunk_blocks(parse_document(xml), skip_titles=skip_titles)
    # 거래소 서식 본문에는 회사 이름이 없는 것이 많아 보고서 이름 앞에 리츠 이름을 붙인다.
    name = f"{target.reit} {target.report_name}"
    return Prepared(passages, [embedding_text(name, p.section, p.text) for p in passages], cached)


def embed_all(embedder: Embedder, texts: Sequence[str], *, on_batch: Callable[[int, int], None] | None = None) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        vectors.extend(embedder.embed(texts[start : start + EMBED_BATCH]))
        if on_batch:
            on_batch(len(vectors), len(texts))
    return vectors


def store(session: Session, target: Target, prepared: Prepared, vectors: Sequence[Sequence[float]], model_name: str) -> int:
    """공시의 조각을 통째로 바꿔 넣고 commit한다."""
    session.execute(delete(Chunk).where(Chunk.disclosure_id == target.disclosure_id))
    rows = [
        dict(
            disclosure_id=target.disclosure_id,
            reit_id=target.reit_id,
            ordinal=p.ordinal,
            section=p.section,
            text=p.text,
            embedding=list(v),
            embedding_model=model_name,
        )
        for p, v in zip(prepared.passages, vectors)
    ]
    if rows:
        session.execute(insert(Chunk), rows)
    session.commit()
    return len(rows)


def prune_superseded(session: Session, reit_ids: Collection[int], keep_ids: Collection[int]) -> int:
    """reit_ids의 리츠에서 keep_ids에 없는 사업·반기보고서의 조각을 지우고 지운 개수를 돌려준다(새 기간의 보고서가 색인된 뒤 옛 기간 것을 치워, 두 시점의 같은 항목이 한 검색에 섞이지 않게)."""
    if not reit_ids:
        return 0
    stale = select(Disclosure.id).where(Disclosure.reit_id.in_(list(reit_ids)), Disclosure.kind.in_(BIG_KINDS), Disclosure.id.not_in(list(keep_ids)))
    removed = session.execute(delete(Chunk).where(Chunk.disclosure_id.in_(stale))).rowcount
    session.commit()
    return removed


def measure_speed(embedder: Embedder, texts: Sequence[str], sample: int = 24) -> float | None:
    """texts에서 고르게 sample개를 뽑아 초당 조각 수를 잰다. 첫 호출(모델 열기)은 빼고 잰다."""
    if not texts:
        return None
    step = max(1, len(texts) // sample)
    picked = list(texts[::step][:sample])
    embedder.embed(picked[:2])
    start = time.perf_counter()
    embedder.embed(picked)
    return len(picked) / (time.perf_counter() - start)


def _format_seconds(seconds: float) -> str:
    return f"{seconds / 60:.1f}분" if seconds >= 90 else f"{seconds:.0f}초"


def _summary(done: dict[str, list[int]], failures: list[tuple[Target, str]], skipped: int, started: float) -> list[str]:
    lines = [f"끝: {sum(len(v) for v in done.values())}건 색인, {skipped}건 건너뜀, {len(failures)}건 실패, {_format_seconds(time.time() - started)}"]
    for kind in sorted(done):
        lines.append(f"  {kind:24s} 공시 {len(done[kind]):4d}건, 조각 {sum(done[kind]):6d}개")
    lines.append(f"  {'합계':24s} 공시 {sum(len(v) for v in done.values()):4d}건, 조각 {sum(sum(v) for v in done.values()):6d}개")
    for target, reason in failures:
        lines.append(f"  실패: {target.label()} ({target.rcept_no}): {reason}")
    return lines


def run_index(
    session: Session,
    embedder: Embedder,
    targets: Sequence[Target],
    *,
    rebuild: bool = False,
    dry_run: bool = False,
    cache_dir: Path | None = CACHE_DIR,
    fetcher: Fetch = fetch,
    pause: float = PAUSE_SECONDS,
    skip_titles: Sequence[str] = LOW_VALUE_TITLES,
    keep_ids: Collection[int] | None = None,
    prune: bool = True,
    out: Callable[[str], None] = lambda text: print(text, flush=True),
) -> tuple[dict[str, list[int]], list[tuple[Target, str]]]:
    """targets를 차례로 색인한다. (종류 -> 공시별 조각 수, 실패 목록)을 돌려준다. dry_run이면 받아 자르기만 하고 저장하지 않는다.

    새 사업·반기보고서가 색인되면(이번에 넣었거나 이미 들어 있으면) 그 리츠의 이전 사업·반기보고서 조각은 지운다. keep_ids는 지우지 않을 공시
    (기본은 targets; --limit처럼 targets를 줄여 넘길 때는 줄이기 전 대상을 넘겨야 한다). prune=False면 지우지 않는다.
    """
    started = time.time()
    already = set() if rebuild else indexed_disclosure_ids(session, embedder.model_name)
    stored: set[int] = set()
    todo = [t for t in targets if t.disclosure_id not in already]
    skipped = len(targets) - len(todo)
    by_kind = Counter(t.kind for t in todo)
    out(f"대상 공시 {len(targets)}건 중 이미 색인된 {skipped}건을 빼고 {len(todo)}건 ({', '.join(f'{k} {n}' for k, n in sorted(by_kind.items()))})")
    done: dict[str, list[int]] = defaultdict(list)
    failures: list[tuple[Target, str]] = []
    streak = 0
    all_texts: list[str] = []

    # 받기와 자르기는 다른 스레드에서 한 건 앞서 미리 해 둔다(받는 동안 벡터를 만든다).
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures: list[Future[Prepared]] = []

        def submit(index: int) -> None:
            if index < len(todo):
                futures.append(pool.submit(prepare, todo[index], cache_dir=cache_dir, fetcher=fetcher, pause=pause, skip_titles=skip_titles))

        submit(0)
        submit(1)
        for index, target in enumerate(todo):
            tag = f"[{index + 1}/{len(todo)}] {target.label()}"
            t0 = time.time()
            future = futures[index]
            submit(index + 2)  # 이 건이 어떻게 끝나든 두 건 앞까지 미리 받아 둔다
            try:
                prepared = future.result()
                streak = 0
                if dry_run:
                    all_texts.extend(prepared.texts)
                    out(f"{tag}: 조각 {len(prepared.passages)}개{' (받아 둔 것)' if prepared.cached else ''}")
                    done[target.kind].append(len(prepared.passages))
                    continue
                if not prepared.passages:
                    out(f"{tag}: 조각 없음")
                    done[target.kind].append(0)
                    continue
                vectors = embed_all(embedder, prepared.texts)
                count = store(session, target, prepared, vectors, embedder.model_name)
                stored.add(target.disclosure_id)
                done[target.kind].append(count)
                out(f"{tag}: 조각 {count}개, {time.time() - t0:.1f}초")
            except (MissingKey, ModelMissing):
                session.rollback()
                raise
            except Exception as exc:  # 공시 한 건의 실패(OpenDART 오류, 형식 문제)는 기록하고 다음으로 간다
                session.rollback()
                failures.append((target, f"{type(exc).__name__}: {exc}"))
                out(f"{tag}: 실패 - {type(exc).__name__}: {exc}")
                streak += 1
                if streak >= MAX_CONSECUTIVE_FAILURES:
                    out(f"연달아 {streak}건 실패해서 멈춘다(OpenDART 일일 한도나 장애일 수 있다)")
                    break
    if prune and not dry_run:
        indexed_now = stored | already
        current_reits = {t.reit_id for t in targets if t.kind in BIG_KINDS and t.disclosure_id in indexed_now}
        removed = prune_superseded(session, current_reits, {t.disclosure_id for t in targets} if keep_ids is None else keep_ids)
        if removed:
            out(f"새 보고서로 바뀐 이전 사업·반기보고서의 조각 {removed}개를 지웠다")
    if dry_run:
        total = sum(sum(v) for v in done.values())
        out(f"예상 조각 {total}개")
        rate = None
        try:
            rate = measure_speed(embedder, all_texts)
        except ModelMissing as exc:
            out(f"속도를 재지 못했다: {exc}")
        if rate:
            out(f"벡터 속도 {rate:.1f}개/초 -> 예상 {_format_seconds(total / rate)}")
    for line in _summary(done, failures, skipped, started):
        out(line)
    return done, failures


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reit", help="이 리츠만(이름 또는 이름의 일부)")
    parser.add_argument("--kinds", help=f"쉼표로 구분한 공시 종류. 기본: {','.join(DEFAULT_KINDS)}")
    parser.add_argument("--limit", type=int, help="이번에 처리할 최대 공시 수(최근 접수 순)")
    parser.add_argument("--reports", type=int, default=1, help="리츠마다 색인할 사업·반기보고서 수(기본 1: 가장 최근)")
    parser.add_argument("--rebuild", action="store_true", help="이미 색인된 공시도 다시 만든다")
    parser.add_argument("--dry-run", action="store_true", help="저장하지 않고 받아서 잘라 보기만 한다(조각 수와 예상 시간)")
    parser.add_argument("--all-sections", action="store_true", help="지배구조·임직원·자본변동표·현금흐름표 같은 목차도 담는다(기본은 뺀다)")
    parser.add_argument("--no-cache", action="store_true", help="받아 둔 원문(artifacts/dart-docs)을 쓰지도 남기지도 않는다")


def run(args: argparse.Namespace) -> int:
    from app.db import get_engine

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()] if args.kinds else None
    unknown = set(kinds or ()) - set(DEFAULT_KINDS)
    if unknown:
        print(f"모르는 공시 종류: {', '.join(sorted(unknown))} (가능: {', '.join(DEFAULT_KINDS)})", file=sys.stderr)
        return 2
    embedder = get_embedder()
    with Session(get_engine()) as session:
        targets = select_targets(session, reit=args.reit, kinds=kinds, reports_per_reit=args.reports)
        keep_ids = {t.disclosure_id for t in targets}  # 줄이기 전 대상: 이전 보고서를 지울 때 지키는 목록
        # --limit은 색인할 건수라서 이미 색인된 것을 센 뒤에 자른다.
        if args.limit is not None:
            already = set() if args.rebuild else indexed_disclosure_ids(session, embedder.model_name)
            pending = [t for t in targets if t.disclosure_id not in already]
            targets = pending[: args.limit]
        try:
            _, failures = run_index(
                session, embedder, targets, rebuild=args.rebuild, dry_run=args.dry_run, cache_dir=None if args.no_cache else CACHE_DIR,
                skip_titles=() if args.all_sections else LOW_VALUE_TITLES, keep_ids=keep_ids,
                prune=kinds is None or set(BIG_KINDS) <= set(kinds),  # 사업보고서만(또는 반기보고서만) 고른 실행은 다른 쪽을 건드리지 않는다
            )
        except MissingKey as exc:
            print(f"중단: {exc}", file=sys.stderr)
            return 2
        except ModelMissing as exc:
            print(f"중단: {exc}", file=sys.stderr)
            return 2
        total = session.scalar(select(func.count()).select_from(Chunk))
        print(f"chunk 표 전체 {total}개")
    return 1 if failures else 0

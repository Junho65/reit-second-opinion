"""자금차입 공시의 자유 문장(금리, 차입기관 등)을 LLM으로 읽어 debt_extraction에 쌓는다. 실행은 `python -m app.extraction`.

흐름: 후보 공시 고르기(차입 목록의 공시 기준일보다 새로운 자금차입) -> OpenDART 원문 받기 -> 모델이 정해진 모양으로 답함 ->
근거 문장과 숫자를 원문과 맞춰 보기(checks.py) -> debt_extraction에 pending으로 저장. debt 표는 여기서 바꾸지 않는다(사람이 확인한 뒤에 반영).

모델을 부르는 방법은 backends.py: 기본은 Anthropic API 키(크레딧 차감), `--backend claude-code`는 `claude -p`(Claude 구독 사용량).
한 공시마다 저장하고 커밋하므로 중간에 멈춰도 이어서 할 수 있다.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.extraction.backends import DEFAULT_CLI_MODEL, Fatal, Transient, make_backend
from app.extraction.checks import verify
from app.extraction.prompt import PROMPT_VERSION, SYSTEM, user_message
from app.extraction.schema import Extraction
from app.models import Debt, DebtExtraction, Disclosure, Reit
from app.sources import opendart
from app.sources.http import Fetch, SourceError, fetch


@dataclass
class Run:
    stored: int = 0
    ok: int = 0
    needs_review: int = 0  # 검증에서 오류가 나 사람이 먼저 봐야 하는 것
    failed: dict[str, str] = field(default_factory=dict)  # 접수번호 -> 이유
    input_tokens: int = 0
    output_tokens: int = 0


def candidates(session: Session, *, names: Sequence[str] | None = None, include_older: bool = False, limit: int | None = None) -> list[Disclosure]:
    """아직 읽지 않은(또는 실패한) 자금차입 공시. 기본은 리츠의 차입 목록 기준일보다 새로운 것만."""
    done = select(DebtExtraction.disclosure_id).where(DebtExtraction.status != "failed")
    query = (
        select(Disclosure)
        .join(Reit, Reit.id == Disclosure.reit_id)
        .where(Disclosure.kind == "borrowing", Disclosure.id.not_in(done))
        .order_by(Disclosure.filed_at, Disclosure.rcept_no)
    )
    if names:
        query = query.where(Reit.name.in_(names))
    snapshots = {reit_id: snapshot for reit_id, snapshot in session.execute(select(Debt.reit_id, func.max(Debt.snapshot_as_of)).group_by(Debt.reit_id))}
    out = []
    for disclosure in session.scalars(query):
        parsed = disclosure.parsed or {}
        if not parsed or "error" in parsed:
            continue  # 서식에서 금액조차 못 읽은 공시는 건너뛴다
        snapshot = snapshots.get(disclosure.reit_id)
        if not include_older and snapshot is not None and disclosure.filed_at is not None and disclosure.filed_at <= snapshot:
            continue
        out.append(disclosure)
    return out[:limit] if limit else out


def read_document(disclosure: Disclosure, *, fetcher: Fetch, key: str | None) -> str:
    return "\n".join(opendart.document_lines(disclosure.rcept_no, key=key, fetcher=fetcher))


def save(session: Session, disclosure: Disclosure, **values: Any) -> DebtExtraction:
    """공시 하나당 한 행. 실패한 행이 있으면 그 행을 덮어쓴다."""
    row = session.scalar(select(DebtExtraction).where(DebtExtraction.disclosure_id == disclosure.id))
    if row is None:
        row = DebtExtraction(disclosure_id=disclosure.id, reit_id=disclosure.reit_id)
        session.add(row)
    for key, value in values.items():
        setattr(row, key, value)
    session.flush()
    return row


def extract_one(session: Session, backend: Any, disclosure: Disclosure, *, reit: str, fetcher: Fetch = fetch, key: str | None = None) -> DebtExtraction:
    text = read_document(disclosure, fetcher=fetcher, key=key)
    base = dict(model=backend.label, prompt_version=PROMPT_VERSION, source_text=text, result=None, checks=None, usage=None, error=None)
    message = user_message(reit=reit, report_name=disclosure.report_name, filed_at=disclosure.filed_at.isoformat() if disclosure.filed_at else "", text=text)
    try:
        result = backend.extract(system=SYSTEM, user=message)
    except Transient as exc:
        return save(session, disclosure, status="failed", **{**base, "error": str(exc)})

    base["usage"] = result.usage
    if result.parsed is None or result.stop_reason in ("refusal", "max_tokens"):
        return save(session, disclosure, status="failed", **{**base, "error": f"모델이 결과를 내지 못했다(stop_reason={result.stop_reason})"})
    checks = verify(result.parsed, text, disclosure.parsed)
    return save(session, disclosure, status="pending", **{**base, "result": result.parsed.model_dump(), "checks": checks})


def extract_all(
    session: Session,
    backend: Any,
    *,
    names: Sequence[str] | None = None,
    include_older: bool = False,
    limit: int | None = None,
    fetcher: Fetch = fetch,
    key: str | None = None,
    log=print,
) -> Run:
    run = Run()
    reits = {r.id: r.name for r in session.scalars(select(Reit))}
    todo = candidates(session, names=names, include_older=include_older, limit=limit)
    log(f"읽을 공시 {len(todo)}건 ({backend.label})")
    for number, disclosure in enumerate(todo, 1):
        try:
            row = extract_one(session, backend, disclosure, reit=reits[disclosure.reit_id], fetcher=fetcher, key=key)
        except SourceError as exc:
            run.failed[disclosure.rcept_no] = f"원문을 받지 못했다: {exc}"
            continue
        session.commit()  # 한 건씩 저장해 중간에 멈춰도 이어서 할 수 있다
        run.stored += 1
        if row.status == "failed":
            run.failed[disclosure.rcept_no] = row.error or "실패"
        else:
            run.ok += bool(row.checks and row.checks["ok"])
            run.needs_review += not (row.checks and row.checks["ok"])
        usage = row.usage or {}
        run.input_tokens += usage.get("input_tokens", 0)
        run.output_tokens += usage.get("output_tokens", 0)
        if number % 10 == 0:
            log(f"  {number}/{len(todo)}")
    return run


def recheck(session: Session, *, names: Sequence[str] | None = None) -> tuple[int, int]:
    """저장해 둔 결과를 현재의 검증 규칙으로 다시 대조한다(모델을 부르지 않으므로 비용이 없다). 확인 대기(pending) 건만 바꾼다.
    돌려주는 값: (다시 본 건수, 검증 결과가 달라진 건수)."""
    query = select(DebtExtraction, Disclosure).join(Disclosure, Disclosure.id == DebtExtraction.disclosure_id).where(DebtExtraction.status == "pending")
    if names:
        query = query.join(Reit, Reit.id == DebtExtraction.reit_id).where(Reit.name.in_(names))
    seen = changed = 0
    for row, disclosure in session.execute(query):
        checks = verify(Extraction.model_validate(row.result), row.source_text, disclosure.parsed)
        seen += 1
        if checks != row.checks:
            row.checks = checks
            changed += 1
    session.commit()
    return seen, changed


def describe(row: DebtExtraction, reit: str, filed_at: Any) -> list[str]:
    """한 건을 읽기 쉽게 줄로 만든다."""
    head = f"[{row.id}] {reit} {filed_at} {row.status} ({row.model})"
    if row.status == "failed":
        return [f"{head}: {row.error}"]
    checks = row.checks or {}
    lines = [f"{head} {'검증 통과' if checks.get('ok') else '확인 필요'}"]
    for tranche in (row.result or {}).get("tranches", []):
        if tranche["rate_type"] == "fixed":
            rate = f"고정 {tranche['fixed_rate_pct']}%"
        elif tranche["rate_type"] == "floating":
            rate = f"변동 {tranche['benchmark']}+{tranche['spread_pct']}%p"
        else:
            rate = tranche["rate_type"]
        amount = f"{tranche['amount_krw'] / 1e8:,.0f}억" if tranche["amount_krw"] else "금액 ?"
        when = tranche["maturity_date"] or (f"{tranche['term_months']}개월" if tranche["term_months"] else "만기 ?")
        lines.append(f"    {tranche['label']} | {amount} | {rate} | {when} | {', '.join(tranche['lenders']) or '기관 ?'}")
    for issue in checks.get("issues", []):
        lines.append(f"    ! {issue['level']} {issue['field']}: {issue['message']}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    from app.db import make_engine

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="자금차입 공시의 금리와 차입기관을 LLM으로 읽어 debt_extraction에 쌓는다")
    parser.add_argument("--backend", choices=["claude-code", "api"], default=os.environ.get("EXTRACTION_BACKEND", "api"), help="api: Anthropic API(크레딧 차감, 기본), claude-code: claude -p(구독 사용량)")
    parser.add_argument("--model", default=os.environ.get("EXTRACTION_MODEL"), help=f"기본: api는 claude-opus-5-5, claude-code는 {DEFAULT_CLI_MODEL}")
    parser.add_argument("--reit", nargs="*", help="이 리츠만(이름)")
    parser.add_argument("--limit", type=int, help="이번에 읽을 최대 건수")
    parser.add_argument("--all", action="store_true", help="차입 목록 기준일보다 오래된 공시도 읽는다")
    parser.add_argument("--dry-run", action="store_true", help="모델을 부르지 않고 읽을 공시만 센다")
    parser.add_argument("--show", action="store_true", help="모델을 부르지 않고 저장된 결과를 보여 준다(--reit로 좁힐 수 있다)")
    parser.add_argument("--recheck", action="store_true", help="모델을 부르지 않고 저장된 결과(확인 대기)를 현재의 검증 규칙으로 다시 대조한다")
    args = parser.parse_args(argv)

    engine = make_engine()
    with Session(engine) as session:
        if args.recheck:
            seen, changed = recheck(session, names=args.reit)
            print(f"다시 대조 {seen}건, 검증 결과가 달라진 것 {changed}건")
            return 0
        if args.show:
            query = (
                select(DebtExtraction, Reit.name, Disclosure.filed_at)
                .join(Reit, Reit.id == DebtExtraction.reit_id)
                .join(Disclosure, Disclosure.id == DebtExtraction.disclosure_id)
                .order_by(Reit.name, Disclosure.filed_at, DebtExtraction.id)
            )
            if args.reit:
                query = query.where(Reit.name.in_(args.reit))
            for row, reit, filed_at in session.execute(query):
                print("\n".join(describe(row, reit, filed_at)))
            return 0
        if args.dry_run:
            print(f"읽을 공시 {len(candidates(session, names=args.reit, include_older=args.all, limit=args.limit))}건")
            return 0
        try:
            run = extract_all(session, make_backend(args.backend, args.model), names=args.reit, include_older=args.all, limit=args.limit)
        except Fatal as exc:
            session.rollback()
            print(f"멈춤: {exc}")
            return 1
        print(f"저장 {run.stored}건: 검증 통과 {run.ok}, 확인 필요 {run.needs_review}, 실패 {len(run.failed)}")
        print(f"토큰 입력 {run.input_tokens:,}, 출력 {run.output_tokens:,}")
        for rcept_no, why in run.failed.items():
            print(f"  실패 {rcept_no}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

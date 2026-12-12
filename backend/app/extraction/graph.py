"""자금차입 공시 추출을 LangGraph StateGraph로 다시 짠 흐름. 실행은 `python -m app.extraction.graph`.

run.py(한 번 읽고 저장)와 review.py(사람이 승인)를 하나의 그래프로 잇는다. 두 명령은 그대로 두고, 이 모듈은 그 함수들을 노드에서 부른다.

    fetch -> extract -> verify --(통과)--> save -> review(interrupt) -> apply
                ^          |                ^
                +--(오류, 3회 미만)          +--(3회를 다 써도 오류: 확인 필요로 저장)

- 상태(State)에는 JSON으로 바꿀 수 있는 값만 담는다. DB 세션, 모델(backend), 원문 받기 함수, API 키는 Deps로 묶어 config["configurable"]로 넘긴다.
- verify에서 오류가 나면 걸린 항목을 입력 뒤에 붙여 다시 읽힌다(평가자-최적화 반복). 다시 읽히는 기준은 오류(error)뿐이다.
  서식의 차입금액과 덩어리 합이 다른 것은 checks.py에서 경고(warn)라 다시 읽히지 않고, 확인 화면에만 나온다.
- review는 interrupt()로 멈춘다. 체크포인터(CLI는 SQLite, 테스트는 메모리)가 멈춘 자리를 thread_id "disclosure-<공시 id>"로 기억하고,
  사람이 resume으로 결정을 넘기면 apply가 review.approve나 review.reject를 부른다. 승인이 막히면(--force 필요 등) 다시 review에서 멈춘다.
- 쓰기가 있는 노드는 끝에서 커밋한다. 체크포인트(SQLite)와 추출 행(Postgres)이 다른 곳에 있어서, 멈춘 뒤 프로세스가 끝나도 행이 남아 있어야 한다.
"""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.extraction.backends import DEFAULT_CLI_MODEL, Fatal, Transient, make_backend
from app.extraction.checks import verify
from app.extraction.prompt import PROMPT_VERSION, SYSTEM, feedback_block, user_message
from app.extraction.review import ApprovalError, approve, build_plan, describe_plan, parse_replace, pending_ids, reject
from app.extraction.run import candidates, read_document, save
from app.extraction.schema import Extraction
from app.models import DebtExtraction, Disclosure, Reit
from app.sources.http import Fetch, SourceError, fetch as download

MAX_ATTEMPTS = 3  # 기획서: 대조 실패 시 재탐색 최대 3회
CHECKPOINT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "extraction-graph.sqlite"


class State(TypedDict, total=False):
    disclosure_id: int
    reit: str
    source_text: str | None
    attempts: int  # 모델에 읽힌 횟수
    result: dict[str, Any] | None  # 마지막 답(Extraction.model_dump())
    checks: dict[str, Any] | None  # 마지막 답의 원문 대조 결과
    feedback: str | None  # 다음 시도에 붙일 글(앞선 답이 걸린 항목)
    usage: dict[str, int]  # 시도를 모두 더한 토큰
    model: str | None
    trail: list[dict[str, Any]]  # 시도마다 {"attempt", "ok", "errors"}
    extraction_id: int | None
    status: str  # running, failed, pending, approved, rejected
    error: str | None
    decision: dict[str, Any] | None  # resume으로 받은 사람의 결정
    outcome: dict[str, Any] | None


def initial_state(disclosure_id: int, reit: str) -> State:
    """같은 thread를 다시 돌리면 입력에 없는 키는 앞선 실행의 값이 남는다. 그래서 모든 키를 처음 값으로 넣는다."""
    return State(
        disclosure_id=disclosure_id, reit=reit, source_text=None, attempts=0, result=None, checks=None, feedback=None, usage={}, model=None,
        trail=[], extraction_id=None, status="running", error=None, decision=None, outcome=None,
    )


def thread_id(disclosure_id: int) -> str:
    return f"disclosure-{disclosure_id}"


@dataclass
class Deps:
    """노드가 쓰는, JSON으로 바꿀 수 없는 것들. 상태가 아니라 config["configurable"]["deps"]로 넘긴다.
    하나의 객체로 감싸는 까닭: configurable에 문자열(API 키 등)을 바로 넣으면 LangGraph가 체크포인트 메타데이터에 복사해 SQLite 파일에 남긴다."""

    session: Session
    backend: Any = None
    fetcher: Fetch | None = None
    key: str | None = None
    today: date | None = None


def thread_config(disclosure_id: int, deps: Deps | None = None) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": thread_id(disclosure_id)}
    if deps is not None:
        configurable["deps"] = deps
    return {"configurable": configurable}


def _deps(config: RunnableConfig) -> Deps:
    return config["configurable"]["deps"]


def _disclosure(state: State, config: RunnableConfig) -> Disclosure:
    return _deps(config).session.get(Disclosure, state["disclosure_id"])


def prompt_version(attempts: int) -> str:
    """첫 시도는 PROMPT_VERSION 그대로, 다시 읽힌 답은 뒤에 +retryN을 붙여 지시문이 달랐음을 남긴다."""
    return PROMPT_VERSION if attempts <= 1 else f"{PROMPT_VERSION}+retry{attempts - 1}"


def _add_usage(total: dict[str, int], more: dict[str, Any] | None) -> dict[str, int]:
    out = dict(total)
    for name in ("input_tokens", "output_tokens"):
        out[name] = out.get(name, 0) + int((more or {}).get(name, 0) or 0)
    return out


# --- 노드 ---------------------------------------------------------------------


def fetch_source(state: State, config: RunnableConfig) -> State:
    deps = _deps(config)
    try:
        text = read_document(_disclosure(state, config), fetcher=deps.fetcher or download, key=deps.key)
    except SourceError as exc:
        # run.extract_all처럼 행을 남기지 않는다. 후보에 그대로 남아 다음 실행에서 다시 받는다
        return {"status": "failed", "error": f"원문을 받지 못했다: {exc}"}
    return {"source_text": text}


def _save_failed(state: State, config: RunnableConfig, attempt: int, usage: dict[str, int], error: str) -> State:
    deps = _deps(config)
    session, backend = deps.session, deps.backend
    row = save(
        session, _disclosure(state, config), status="failed", model=backend.label, prompt_version=prompt_version(attempt),
        source_text=state["source_text"], result=None, checks=None, usage=usage or None, error=error,
    )
    session.commit()
    return {"attempts": attempt, "usage": usage, "extraction_id": row.id, "status": "failed", "error": error}


def extract(state: State, config: RunnableConfig) -> State:
    """모델에 읽힌다. 다시 읽힐 때는 앞선 답이 걸린 항목(feedback)을 붙인다. Fatal(인증, 한도)은 잡지 않고 실행을 멈춘다."""
    deps = _deps(config)
    backend, disclosure = deps.backend, _disclosure(state, config)
    attempt = state["attempts"] + 1
    message = user_message(
        reit=state["reit"], report_name=disclosure.report_name, filed_at=disclosure.filed_at.isoformat() if disclosure.filed_at else "", text=state["source_text"]
    )
    if state.get("feedback"):
        message += state["feedback"]
    try:
        result = backend.extract(system=SYSTEM, user=message)
    except Transient as exc:
        return _save_failed(state, config, attempt, state.get("usage") or {}, str(exc))
    usage = _add_usage(state.get("usage") or {}, result.usage)
    if result.parsed is None or result.stop_reason in ("refusal", "max_tokens"):
        return _save_failed(state, config, attempt, usage, f"모델이 결과를 내지 못했다(stop_reason={result.stop_reason})")
    return {"attempts": attempt, "usage": usage, "model": backend.label, "result": result.parsed.model_dump()}


def check_answer(state: State, config: RunnableConfig) -> State:
    """평가자: 모델을 다시 부르지 않고 checks.verify로 근거 문장과 숫자를 원문에 맞춰 본다."""
    checks = verify(Extraction.model_validate(state["result"]), state["source_text"], _disclosure(state, config).parsed)
    errors = sum(issue["level"] == "error" for issue in checks["issues"])
    trail = [*(state.get("trail") or []), {"attempt": state["attempts"], "ok": checks["ok"], "errors": errors}]
    feedback = None if checks["ok"] else feedback_block(state["attempts"], checks["issues"])
    return {"checks": checks, "feedback": feedback, "trail": trail}


def save_pending(state: State, config: RunnableConfig) -> State:
    """run.save와 같은 행(공시 하나당 한 행)을 확인 대기로 남긴다. 3회를 다 써도 오류면 checks.ok가 false인 채로 저장된다."""
    session = _deps(config).session
    row = save(
        session, _disclosure(state, config), status="pending", model=state["model"], prompt_version=prompt_version(state["attempts"]),
        source_text=state["source_text"], result=state["result"], checks=state["checks"],
        usage={**(state.get("usage") or {}), "attempts": state["attempts"]}, error=None,
    )
    session.commit()
    return {"extraction_id": row.id, "status": "pending"}


def summary(state: State, lines: list[str]) -> dict[str, Any]:
    """interrupt로 사람에게 보여 줄 값. 체크포인트에 저장되므로 JSON으로 바꿀 수 있는 값만 담는다."""
    checks = state.get("checks") or {}
    return {
        "disclosure_id": state["disclosure_id"],
        "extraction_id": state["extraction_id"],
        "reit": state["reit"],
        "attempts": state["attempts"],
        "needs_review": not checks.get("ok"),
        "issues": checks.get("issues", []),
        "lines": lines,
        "last_error": state.get("error"),
    }


def plan_lines(session: Session, extraction_id: int, *, today: date | None = None) -> list[str]:
    """review.describe_plan의 줄. 계획을 만들 수 없으면(차입 종류를 정할 수 없는 덩어리 등) 그 까닭 한 줄을 돌려준다.
    run.py도 이런 답을 확인 대기로 저장하므로, 여기서 멈추지 않고 사람에게 보여 거절하게 한다."""
    try:
        return describe_plan(build_plan(session, extraction_id, today=today))
    except ApprovalError as exc:
        return [f"[{extraction_id}] 대체 제안을 만들 수 없다: {exc}"]


def review_node(state: State, config: RunnableConfig) -> State:
    """사람의 결정을 기다린다. resume하면 이 노드가 처음부터 다시 돌기 때문에 읽기만 하고, 쓰기는 apply에서 한다."""
    deps = _deps(config)
    decision = interrupt(summary(state, plan_lines(deps.session, state["extraction_id"], today=deps.today)))
    return {"decision": decision if isinstance(decision, dict) else {"decision": decision}}


def _replace(value: Any) -> dict[int, list[int]]:
    """resume 값은 직렬화를 거쳐 키가 문자열이 될 수 있어 정수로 맞춘다."""
    return {int(index): [int(debt_id) for debt_id in ids] for index, ids in (value or {}).items()}


def apply_decision(state: State, config: RunnableConfig) -> State:
    deps = _deps(config)
    session = deps.session
    decision = state.get("decision") or {}
    row = session.get(DebtExtraction, state["extraction_id"])
    if row is None or row.status != "pending":
        # 예전 review CLI로 이미 처리한 행: 아무것도 바꾸지 않고 끝낸다
        status = row.status if row else "missing"
        return {"status": status, "error": None, "outcome": {"note": f"추출 {state['extraction_id']}번은 이미 {status} 상태라 바꾸지 않았다"}}
    kind = decision.get("decision")
    try:
        if kind == "approve":
            done = approve(session, row.id, replace=_replace(decision.get("replace")), force=bool(decision.get("force")), note=decision.get("note"), today=deps.today)
            session.commit()
            outcome = {"created": done["created"], "superseded": [list(item) for item in done["superseded"]], "rejected": done["rejected"]}
            return {"status": "approved", "error": None, "outcome": outcome}
        if kind == "reject":
            reject(session, row.id, note=decision.get("note"))
            session.commit()
            return {"status": "rejected", "error": None, "outcome": {"note": decision.get("note")}}
        raise ApprovalError(f"결정은 approve나 reject여야 한다(받은 값: {kind})")
    except ApprovalError as exc:
        session.rollback()
        return {"status": "pending", "error": str(exc), "outcome": None}  # 다시 review에서 멈춰 사람이 고칠 수 있게 한다


# --- 엣지 ---------------------------------------------------------------------


def after_fetch(state: State) -> Literal["source", "unavailable"]:
    return "unavailable" if state.get("status") == "failed" else "source"


def after_extract(state: State) -> Literal["answered", "failed"]:
    return "failed" if state.get("status") == "failed" else "answered"


def after_verify(state: State) -> Literal["pass_or_exhausted", "retry"]:
    """조건부 엣지: 통과면 저장, 오류인데 횟수가 남았으면 다시 읽기, 다 썼으면 확인 필요로 저장.
    통과와 소진은 같은 save로 가므로 한 이름으로 묶는다(둘로 나누면 그림에서 한 화살표가 지워진다)."""
    if (state.get("checks") or {}).get("ok") or state["attempts"] >= MAX_ATTEMPTS:
        return "pass_or_exhausted"
    return "retry"


def after_apply(state: State) -> Literal["done", "blocked"]:
    return "blocked" if state.get("status") == "pending" else "done"


def build_graph(checkpointer: Any = None):
    graph = StateGraph(State)
    graph.add_node("fetch", fetch_source)
    graph.add_node("extract", extract)
    graph.add_node("verify", check_answer)
    graph.add_node("save", save_pending)
    graph.add_node("review", review_node)
    graph.add_node("apply", apply_decision)
    graph.add_edge(START, "fetch")
    graph.add_conditional_edges("fetch", after_fetch, {"source": "extract", "unavailable": END})
    graph.add_conditional_edges("extract", after_extract, {"answered": "verify", "failed": END})
    graph.add_conditional_edges("verify", after_verify, {"pass_or_exhausted": "save", "retry": "extract"})
    graph.add_edge("save", "review")
    graph.add_edge("review", "apply")
    graph.add_conditional_edges("apply", after_apply, {"done": END, "blocked": "review"})
    return graph.compile(checkpointer=checkpointer)


# --- 실행 ---------------------------------------------------------------------


def run_one(graph: Any, session: Session, backend: Any, disclosure: Disclosure, *, reit: str, fetcher: Any = None, key: str | None = None) -> Any:
    """공시 하나를 처음부터 돌린다. 저장까지 가면 review에서 멈추고, 돌려주는 StateSnapshot의 next가 ("review",)가 된다."""
    config = thread_config(disclosure.id, Deps(session, backend, fetcher, key))
    graph.invoke(initial_state(disclosure.id, reit), config)
    return graph.get_state(config)


def waiting(graph: Any, disclosure_id: int) -> dict[str, Any] | None:
    """review에서 멈춰 있으면 interrupt로 보여 준 값, 아니면 None."""
    snapshot = graph.get_state(thread_config(disclosure_id))
    if snapshot.next != ("review",) or not snapshot.interrupts:
        return None
    return snapshot.interrupts[0].value


def resume(graph: Any, session: Session, disclosure_id: int, decision: dict[str, Any], *, today: date | None = None) -> Any:
    config = thread_config(disclosure_id, Deps(session, today=today))
    graph.invoke(Command(resume=decision), config)
    return graph.get_state(config)


@contextmanager
def sqlite_checkpointer(path: Path = CHECKPOINT_PATH) -> Iterator[Any]:
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(path)) as saver:
        yield saver


def trail_text(trail: list[dict[str, Any]] | None) -> str:
    """시도마다 통과했는지: "1회 오류 2건, 2회 통과"."""
    return ", ".join(f"{t['attempt']}회 " + ("통과" if t["ok"] else f"오류 {t['errors']}건") for t in trail or [])


def show_waiting(payload: dict[str, Any], plan_text: list[str]) -> list[str]:
    """시도 횟수와 대조 결과는 멈출 때의 값, 대체 제안(plan_text)은 지금 다시 만든 값을 쓴다(그 사이 다른 승인이 있었을 수 있다)."""
    head = f"  공시 {payload['disclosure_id']} 시도 {payload['attempts']}회 {'확인 필요' if payload['needs_review'] else '검증 통과'}"
    lines = [head, *(f"  {line}" for line in plan_text)]
    if payload.get("last_error"):
        lines.append(f"  ! 지난 결정이 막힘: {payload['last_error']}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="자금차입 공시 추출을 LangGraph로: 원문 받기, 읽기, 대조와 재시도, 저장, 사람 승인")
    sub = parser.add_subparsers(dest="command", required=True)

    go = sub.add_parser("run", help="후보 공시를 읽고 확인 대기에서 멈춘다")
    go.add_argument("--backend", choices=["claude-code", "api"], default=os.environ.get("EXTRACTION_BACKEND", "api"))
    go.add_argument("--model", default=os.environ.get("EXTRACTION_MODEL"), help=f"기본: api는 claude-opus-5-5, claude-code는 {DEFAULT_CLI_MODEL}")
    go.add_argument("--reit", nargs="*", help="이 리츠만(이름)")
    go.add_argument("--limit", type=int, help="이번에 읽을 최대 건수")
    go.add_argument("--all", action="store_true", help="차입 목록 기준일보다 오래된 공시도 읽는다")

    show = sub.add_parser("pending", help="사람의 결정을 기다리는 건")
    show.add_argument("--reit", nargs="*", help="이 리츠만(이름)")

    back = sub.add_parser("resume", help="멈춘 그래프에 결정을 넘겨 이어서 돌린다")
    back.add_argument("disclosure_id", type=int)
    choice = back.add_mutually_exclusive_group(required=True)
    choice.add_argument("--approve", action="store_true")
    choice.add_argument("--reject", action="store_true")
    back.add_argument("--replace", action="append", metavar="덩어리:차입,차입", help="이 덩어리가 대체하는 차입을 직접 정한다")
    back.add_argument("--force", action="store_true", help="원문 대조 오류나 기준일 이전 접수 경고가 있어도 승인한다")
    back.add_argument("--note")
    back.add_argument("--today", type=date.fromisoformat, default=date.today())

    sub.add_parser("draw", help="그래프를 Mermaid로 출력한다")
    args = parser.parse_args(argv)

    if args.command == "draw":
        print(build_graph().get_graph().draw_mermaid())
        return 0

    from app.db import make_engine

    with sqlite_checkpointer() as saver, Session(make_engine()) as session:
        graph = build_graph(saver)
        if args.command == "run":
            todo = candidates(session, names=args.reit, include_older=args.all, limit=args.limit)
            reits = {r.id: r.name for r in session.scalars(select(Reit))}
            backend = make_backend(args.backend, args.model)
            print(f"읽을 공시 {len(todo)}건 ({backend.label})")
            for disclosure in todo:
                try:
                    snapshot = run_one(graph, session, backend, disclosure, reit=reits[disclosure.reit_id])
                except Fatal as exc:
                    session.rollback()
                    print(f"멈춤: {exc}")
                    return 1
                values = snapshot.values
                print(f"공시 {disclosure.id} {disclosure.rcept_no}: {values.get('status')} {trail_text(values.get('trail'))} {values.get('error') or ''}".rstrip())
            return 0
        if args.command == "pending":
            ids = pending_ids(session, args.reit)
            print(f"확인 대기 {len(ids)}건")
            for extraction_id in ids:
                row = session.get(DebtExtraction, extraction_id)
                payload = waiting(graph, row.disclosure_id)
                if payload is None:
                    print(f"  [{extraction_id}] 공시 {row.disclosure_id}: 그래프 밖에서 만든 확인 대기(python -m app.extraction.review로 처리)")
                else:
                    print("\n".join(show_waiting(payload, plan_lines(session, extraction_id))))
            return 0
        if args.command == "resume":
            if waiting(graph, args.disclosure_id) is None:
                print(f"공시 {args.disclosure_id}: 결정을 기다리는 그래프가 없다")
                return 1
            if args.reject and not args.note:
                print("거절에는 --note가 필요하다")
                return 1
            try:
                replace = parse_replace(args.replace)
            except ApprovalError as exc:
                print(f"멈춤: {exc}")
                return 1
            decision = {"decision": "approve" if args.approve else "reject", "replace": replace, "force": args.force, "note": args.note}
            snapshot = resume(graph, session, args.disclosure_id, decision, today=args.today)
            values = snapshot.values
            if snapshot.next == ("review",):
                print(f"승인이 막혀 다시 기다린다: {values.get('error')}")
                return 1
            print(f"공시 {args.disclosure_id}: {values.get('status')} {values.get('outcome')}")
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""LangGraph로 다시 짠 추출 흐름: 대조 실패 시 다시 읽기(최대 3회), 확인 대기에서 멈춤(interrupt), 사람의 결정으로 이어 가기.

가짜 모델과 가짜 원문(test_extraction.py와 같은 것), 임시 Postgres를 쓴다. 체크포인터는 메모리(MemorySaver)이고,
CLI가 쓰는 SQLite 체크포인터는 마지막 테스트에서 따로 확인한다. 실제 API는 부르지 않는다.
"""
import sqlite3
from contextlib import closing

import anthropic
import httpx2 as httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.extraction.backends import ApiBackend
from app.extraction.graph import MAX_ATTEMPTS, build_graph, resume, run_one, thread_config, waiting
from app.extraction.prompt import PROMPT_VERSION, user_message
from app.extraction.review import reject
from app.extraction.run import candidates
from app.models import Debt, DebtExtraction, Disclosure
from test_extraction import BORROWING_KORAMCO, documents, extraction, fake_client, make_fetcher, reply, seeded, tranche  # noqa: F401  seeded는 픽스처

BAD = tranche(fixed_rate_pct=6.5)  # 근거 문장은 연 6.0%라 원문 대조에서 오류가 난다
BAD_MESSAGE = "고정금리 6.5%가 근거 문장에 없다"


def start(engine, *replies, fetcher=None, checkpointer=None):
    """NEW1 공시 하나를 그래프로 돌린다. (그래프, 가짜 클라이언트, 공시 id, 멈춘 상태)를 돌려준다."""
    graph = build_graph(checkpointer or MemorySaver())
    client = fake_client(*replies)
    with Session(engine) as session:
        disclosure = session.scalar(select(Disclosure).where(Disclosure.rcept_no == "NEW1"))
        snapshot = run_one(graph, session, ApiBackend(client, "m-test"), disclosure, reit="테스트리츠", fetcher=fetcher or documents("NEW1"), key="K")
        return graph, client, disclosure.id, snapshot


def decide(graph, engine, disclosure_id, **decision):
    with Session(engine) as session:
        return resume(graph, session, disclosure_id, decision)


def stored(engine):
    with Session(engine) as session:
        return session.scalar(select(DebtExtraction))


def test_a_good_first_answer_is_saved_waits_for_a_person_and_approval_adds_debt_rows(seeded):
    graph, client, disclosure_id, snapshot = start(seeded, reply(extraction()))
    assert snapshot.next == ("review",) and len(client.messages.calls) == 1
    payload = waiting(graph, disclosure_id)
    assert payload["needs_review"] is False and payload["attempts"] == 1 and payload["issues"] == []
    assert any("덩어리 0: 제10회 무보증 사모사채" in line for line in payload["lines"])
    row = stored(seeded)
    assert row.status == "pending" and row.prompt_version == PROMPT_VERSION and row.usage == {"input_tokens": 900, "output_tokens": 300, "attempts": 1}

    with Session(seeded) as session:
        old = session.scalar(select(Debt.id).where(Debt.extraction_id.is_(None)))
    # resume 값은 직렬화를 거치므로 덩어리 번호가 문자열로 와도 받는다
    done = decide(graph, seeded, disclosure_id, decision="approve", replace={"0": [old]}, note="확인")
    assert done.next == () and done.values["status"] == "approved"
    with Session(seeded) as session:
        row = session.get(DebtExtraction, row.id)
        new = session.scalars(select(Debt).where(Debt.extraction_id == row.id)).all()
        assert row.status == "approved" and row.review_note == "확인"
        assert [(d.import_source, float(d.rate_pct), d.lender) for d in new] == [(f"extraction:{row.id}", 6.0, "삼성증권(주)")]
        assert session.get(Debt, old).superseded_by_id == new[0].id
    assert done.values["outcome"]["created"] == [new[0].id]


def test_a_failed_check_is_sent_back_with_the_issues_and_the_second_answer_is_kept(seeded):
    graph, client, disclosure_id, snapshot = start(seeded, reply(extraction(BAD)), reply(extraction()))
    first, second = (call["messages"][0]["content"] for call in client.messages.calls)
    with Session(seeded) as session:
        disclosure = session.get(Disclosure, disclosure_id)
        plain = user_message(reit="테스트리츠", report_name=disclosure.report_name, filed_at="2026-10-16", text=snapshot.values["source_text"])
    assert first == plain  # 첫 시도는 run.py와 같은 입력
    assert second.startswith(plain) and "<previous_attempt_review" in second and BAD_MESSAGE in second and "fixed_rate" in second
    assert [(t["attempt"], t["ok"]) for t in snapshot.values["trail"]] == [(1, False), (2, True)]
    assert snapshot.next == ("review",) and waiting(graph, disclosure_id)["needs_review"] is False
    row = stored(seeded)
    assert row.checks["ok"] is True and row.result["tranches"][0]["fixed_rate_pct"] == 6.0
    assert row.prompt_version == f"{PROMPT_VERSION}+retry1" and row.usage == {"input_tokens": 1800, "output_tokens": 600, "attempts": 2}


def test_answers_that_keep_failing_stop_after_three_attempts_and_still_reach_review_as_needs_review(seeded):
    graph, client, disclosure_id, snapshot = start(seeded, *[reply(extraction(BAD)) for _ in range(MAX_ATTEMPTS)])
    assert len(client.messages.calls) == MAX_ATTEMPTS == 3
    assert snapshot.next == ("review",)
    payload = waiting(graph, disclosure_id)
    assert payload["needs_review"] is True and payload["attempts"] == 3 and any(i["message"] == BAD_MESSAGE for i in payload["issues"])
    assert stored(seeded).status == "pending" and stored(seeded).checks["ok"] is False

    # 확인 필요 건은 --force 없이 승인되지 않는다: 오류를 보여 주며 다시 review에서 멈춘다
    blocked = decide(graph, seeded, disclosure_id, decision="approve")
    assert blocked.next == ("review",) and "--force" in blocked.values["error"]
    assert "--force" in waiting(graph, disclosure_id)["last_error"] and stored(seeded).status == "pending"
    done = decide(graph, seeded, disclosure_id, decision="approve", force=True, note="원문 직접 확인")
    assert done.values["status"] == "approved" and stored(seeded).status == "approved"


def test_a_dropped_connection_saves_a_failed_row_without_waiting_for_a_person(seeded):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    graph, client, disclosure_id, snapshot = start(seeded, anthropic.APIConnectionError(request=request))
    assert snapshot.next == () and snapshot.values["status"] == "failed" and waiting(graph, disclosure_id) is None
    row = stored(seeded)
    assert row.status == "failed" and "APIConnectionError" in row.error and row.result is None
    with Session(seeded) as session:
        assert "NEW1" in [d.rcept_no for d in candidates(session)]  # 다음 실행에서 다시 읽는다

    # 같은 thread를 다시 돌리면 앞선 실행의 횟수와 상태를 이어받지 않고 처음부터 돈다
    with Session(seeded) as session:
        disclosure = session.get(Disclosure, disclosure_id)
        again = run_one(graph, session, ApiBackend(fake_client(reply(extraction())), "m-test"), disclosure, reit="테스트리츠", fetcher=documents("NEW1"), key="K")
    assert again.next == ("review",) and again.values["attempts"] == 1 and again.values["error"] is None
    assert stored(seeded).status == "pending"


def test_a_refusal_is_saved_as_failed(seeded):
    graph, _, _, snapshot = start(seeded, reply(None, stop="refusal"))
    assert snapshot.next == () and "stop_reason=refusal" in stored(seeded).error


def test_a_document_that_cannot_be_downloaded_leaves_no_row(seeded):
    graph, client, _, snapshot = start(seeded, fetcher=make_fetcher(documents={}, down={"NEW1"}))
    assert snapshot.next == () and snapshot.values["status"] == "failed" and "원문을 받지 못했다" in snapshot.values["error"]
    assert client.messages.calls == [] and stored(seeded) is None


def test_rejecting_marks_the_row_and_adds_no_debt(seeded):
    graph, _, disclosure_id, _ = start(seeded, reply(extraction()))
    done = decide(graph, seeded, disclosure_id, decision="reject", note="금액 오기")
    assert done.next == () and done.values["status"] == "rejected"
    row = stored(seeded)
    assert row.status == "rejected" and row.review_note == "금액 오기"
    with Session(seeded) as session:
        assert session.scalars(select(Debt).where(Debt.extraction_id.is_not(None))).all() == []


def test_a_row_already_decided_with_the_old_review_command_ends_the_graph_without_changes(seeded):
    graph, _, disclosure_id, _ = start(seeded, reply(extraction()))
    with Session(seeded) as session:
        reject(session, stored(seeded).id, note="review CLI로 처리")
        session.commit()
    done = decide(graph, seeded, disclosure_id, decision="approve")
    assert done.next == () and done.values["status"] == "rejected" and "이미 rejected 상태" in done.values["outcome"]["note"]
    row = stored(seeded)
    assert row.status == "rejected" and row.review_note == "review CLI로 처리"
    with Session(seeded) as session:
        assert session.scalars(select(Debt).where(Debt.extraction_id.is_not(None))).all() == []


def test_an_answer_whose_kind_cannot_be_mapped_still_pauses_for_review_and_can_be_rejected(seeded):
    """기업어음처럼 instrument가 other이고 이름에 '사채'가 없으면 review.build_plan이 ApprovalError를 낸다.
    run.py처럼 확인 대기로 남기고, 그래프는 그 까닭을 보여 주며 멈춘다. 승인은 막히고 거절은 된다."""
    paper = tranche(label="기업어음", instrument="other", bond_type=None)
    graph, _, disclosure_id, snapshot = start(seeded, reply(extraction(paper)))
    assert snapshot.next == ("review",) and stored(seeded).status == "pending"
    payload = waiting(graph, disclosure_id)
    assert payload is not None and any("차입 종류를 정할 수 없다" in line for line in payload["lines"])

    blocked = decide(graph, seeded, disclosure_id, decision="approve", force=True)
    assert blocked.next == ("review",) and "차입 종류를 정할 수 없다" in blocked.values["error"] and stored(seeded).status == "pending"
    done = decide(graph, seeded, disclosure_id, decision="reject", note="기업어음은 따로 처리")
    assert done.next == () and done.values["status"] == "rejected" and stored(seeded).status == "rejected"


def test_the_sqlite_checkpointer_keeps_the_pause_across_processes(seeded, tmp_path):
    """CLI 경로: 세션과 모델은 설정(configurable)으로만 넘기므로 체크포인트에 들어가지 않고, 새 연결에서 이어서 돌릴 수 있다."""
    path = tmp_path / "graph.sqlite"
    with closing(sqlite3.connect(path, check_same_thread=False)) as conn:
        _, _, disclosure_id, snapshot = start(seeded, reply(extraction(BAD)), reply(extraction()), checkpointer=SqliteSaver(conn))
        assert snapshot.next == ("review",)
    with closing(sqlite3.connect(path, check_same_thread=False)) as conn:  # 프로세스를 새로 띄운 것처럼 새 연결과 새 그래프
        saver = SqliteSaver(conn)
        graph = build_graph(saver)
        assert waiting(graph, disclosure_id)["attempts"] == 2
        # 원문 받기 키("K")는 Deps 안에 있어 체크포인트 메타데이터로 복사되지 않는다
        metadata = [checkpoint.metadata for checkpoint in saver.list(thread_config(disclosure_id))]
        assert metadata and not any("key" in m or "deps" in m or "K" in m.values() for m in metadata)
        done = decide(graph, seeded, disclosure_id, decision="approve")
        assert done.values["status"] == "approved"
    assert stored(seeded).status == "approved"


def test_the_graph_draws_the_retry_loop_and_the_review_pause():
    text = build_graph().get_graph().draw_mermaid()
    for edge in ("verify -. &nbsp;retry&nbsp; .-> extract", "verify -. &nbsp;pass_or_exhausted&nbsp; .-> save", "save --> review", "review --> apply", "apply -. &nbsp;blocked&nbsp; .-> review"):
        assert edge in text


def test_retry_feedback_lists_only_errors_not_warnings():
    from app.extraction.prompt import feedback_block

    text = feedback_block(1, [
        {"level": "error", "tranche": 0, "field": "spread", "message": "근거 문장에 0.9가 없다"},
        {"level": "warn", "tranche": None, "field": "amount", "message": "서식 금액과 합계가 다르다"},
    ])
    assert "spread" in text and "근거 문장에 0.9가 없다" in text
    assert "서식 금액과 합계가 다르다" not in text

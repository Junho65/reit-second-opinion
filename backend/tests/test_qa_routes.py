"""POST /qa (SSE)와 GET /qa/status. 가짜 클라이언트와 임시 Postgres로 요청부터 이벤트 줄까지 확인한다."""
import json
import logging
from datetime import date, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.main import app
from app.models import Asset, Chunk, Disclosure, QaLog, Reit
from app.qa import tools
from app.routes import qa as qa_routes
from qa_fakes import FakeClient, reply, text, tool_use


@pytest.fixture
def db(migrated_engine):
    with Session(migrated_engine) as s:
        reit = Reit(name="한화리츠", corp_code="00000001")
        s.add(reit)
        s.commit()
        s.add(Asset(reit_id=reit.id, name="한화빌딩", acquisition_price=Decimal("321000000000"), currency="KRW", acquired_at=date(2025, 3, 1)))
        s.commit()
    return migrated_engine


@pytest.fixture
def client_for(db, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("QA_DAILY_COST_CAP_USD", "50")
    monkeypatch.setattr(
        tools,
        "latest_valuations",
        lambda s, reit_name=None: [
            dict(
                asset_id=s.scalar(select(Asset.id)),
                estimated_value=330e9,
                land_value=200e9,
                building_value=130e9,
                range_low=290e9,
                range_high=375e9,
                fsd=0.12,
                purchase_percentile=42.5,
                within_range=True,
                model_version="2026-10",
                computed_at=datetime(2026, 11, 1, 9, 0),
            )
        ],
    )

    def make(fake):
        app.dependency_overrides[qa_routes.get_session_factory] = lambda: (lambda: Session(db))
        app.dependency_overrides[qa_routes.get_client] = lambda: fake
        app.dependency_overrides[qa_routes.get_embedder_dep] = lambda: None
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


def events_of(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    out = []
    for block in response.text.split("\n\n"):
        if block.strip():
            assert block.startswith("data: ")
            out.append(json.loads(block[len("data: ") :]))
    return out


def test_post_streams_the_events_as_sse(client_for, db):
    fake = FakeClient(reply(tool_use("get_valuation", {}, id="t1")), reply(text("한화빌딩 편입가는 3,210억 원이다 [S1].")))
    with client_for(fake) as client:
        response = client.post("/qa", json={"question": "한화빌딩 편입가는?", "reit_id": 1})

    events = events_of(response)
    assert [e["type"] for e in events] == ["start", "tool", "tool_result", "text", "sources", "notice", "done"]
    assert events[0]["qa_id"] > 0 and "한화빌딩 편입가는 3,210억 원이다" in events[3]["delta"]
    assert response.headers["cache-control"] == "no-cache"
    with Session(db) as s:
        assert s.scalars(select(QaLog)).one().status == "ok"


def test_korean_text_is_not_escaped(client_for):
    with client_for(FakeClient(reply(text("리츠는 부동산투자회사다.")))) as client:
        response = client.post("/qa", json={"question": "리츠가 뭐야?"})
    assert "부동산투자회사" in response.text  # ensure_ascii=False


def test_solicitation_is_answered_with_a_blocked_event(client_for):
    fake = FakeClient()
    with client_for(fake) as client:
        events = events_of(client.post("/qa", json={"question": "한화리츠 지금 사도 될까요?"}))
    assert [e["type"] for e in events] == ["start", "blocked", "notice", "done"]
    assert fake.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "가"},
        {"question": "가" * 501},
        {"question": "     "},  # 공백만
        {"question": " \n\t  가 \n"},  # 다듬으면 한 글자
        {"question": "배당은?", "reit_id": "abc"},
    ],
)
def test_bad_requests_are_rejected_before_any_model_call(client_for, body):
    fake = FakeClient()
    with client_for(fake) as client:
        assert client.post("/qa", json=body).status_code == 422
    assert fake.calls == []


@pytest.mark.parametrize(
    "history",
    [
        "앞선 대화",  # 목록이 아님
        [{"question": "편입가는?"}],  # 답이 없음
        [{"question": "편입가는?", "answer": 3210}],  # 글이 아님
        [{"question": "편입가는?", "answer": "3,210억 원", "sources": []}],  # 모르는 키
        [["편입가는?", "3,210억 원"]],  # 쌍을 객체가 아닌 목록으로
    ],
)
def test_malformed_history_is_rejected_before_any_model_call(client_for, history):
    fake = FakeClient()
    with client_for(fake) as client:
        assert client.post("/qa", json={"question": "그럼 롯데리츠는?", "history": history}).status_code == 422
    assert fake.calls == []


def test_history_is_trimmed_to_the_last_turns_and_cut_not_rejected(client_for, db):
    history = [{"question": f"질문 {i}번", "answer": f"답 {i}번 [S{i}]"} for i in range(1, 6)]
    history[-1]["answer"] = "다" * 5000  # 길면 자르기만 한다
    fake = FakeClient(reply(text("리츠는 부동산투자회사다.")))
    with client_for(fake) as client:
        events = events_of(client.post("/qa", json={"question": "그 중 가장 큰 건?", "history": history}))

    assert events[-1]["type"] == "done"
    sent = fake.calls[0]["messages"][: fake.calls[0]["n_messages"]]
    assert [m["content"] for m in sent] == ["질문: 질문 3번", "답 3번", "질문: 질문 4번", "답 4번", "질문: 질문 5번", "다" * 1500, "질문: 그 중 가장 큰 건?"]
    with Session(db) as s:
        assert s.scalars(select(QaLog)).one().history_turns == 3


def test_without_history_the_request_is_a_single_message(client_for):
    fake = FakeClient(reply(text("리츠는 부동산투자회사다.")))
    with client_for(fake) as client:
        client.post("/qa", json={"question": "리츠가 뭐야?", "history": []})
    assert fake.calls[0]["n_messages"] == 1


def test_without_an_api_key_the_endpoint_says_so(db, monkeypatch):
    monkeypatch.setattr(qa_routes, "api_key", lambda: None)  # 로컬 PC의 .env에 키가 있어도 없는 것으로
    app.dependency_overrides[qa_routes.get_session_factory] = lambda: (lambda: Session(db))
    try:
        with TestClient(app) as client:
            response = client.post("/qa", json={"question": "배당은 얼마야?"})
            status = client.get("/qa/status").json()
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503 and "ANTHROPIC_API_KEY" in response.json()["detail"]
    assert status["enabled"] is False


def test_status_reports_index_size_and_spend(client_for, db):
    with Session(db) as s:
        reit = s.scalars(select(Reit)).one()
        disclosure = Disclosure(rcept_no="20260101000001", reit_id=reit.id, report_name="투자설명서", kind="borrowing", filed_at=date(2026, 1, 5))
        s.add(disclosure)
        s.commit()
        s.add_all([Chunk(disclosure_id=disclosure.id, reit_id=reit.id, ordinal=i, text=f"문단 {i}") for i in range(3)])
        s.add(QaLog(question="이전 질문", status="ok", cost_usd=Decimal("0.4321")))
        s.commit()

    with client_for(FakeClient()) as client:
        status = client.get("/qa/status").json()

    assert status == {
        "enabled": True,
        "chunks": 3,
        "reits": 1,
        "model": "claude-opus-5-5",
        "daily_cost_cap_usd": 50.0,
        "spent_today_usd": 0.4321,
    }


def test_status_is_disabled_while_the_index_is_empty(client_for):
    with client_for(FakeClient()) as client:
        status = client.get("/qa/status").json()
    assert status["chunks"] == 0 and status["enabled"] is False


def test_an_error_the_agent_did_not_catch_ends_the_stream_cleanly_and_is_logged(client_for, monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise RuntimeError("agent bug")
        yield  # 제너레이터로 만든다

    monkeypatch.setattr(qa_routes.agent, "answer", boom)
    monkeypatch.setattr(qa_routes.log, "disabled", False)  # 마이그레이션 fixture가 쓴 alembic fileConfig가 기존 로거를 꺼 두었을 수 있다
    with caplog.at_level(logging.ERROR, logger=qa_routes.log.name), client_for(FakeClient()) as client:
        events = events_of(client.post("/qa", json={"question": "배당은 얼마야?"}))

    assert [e["type"] for e in events] == ["error"] and "agent bug" not in json.dumps(events, ensure_ascii=False)
    assert any("예기치 못한 오류" in r.getMessage() and r.exc_info for r in caplog.records)

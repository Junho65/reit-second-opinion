"""Q&A 에이전트: 도구 호출 반복, 답 검사, 기록, 비용 한도, 오류. 가짜 클라이언트(qa_fakes)로 모델 응답을 정해 두고 임시 Postgres에서 확인한다."""
import logging
import threading
from datetime import date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from sqlalchemy import select, text as sql_text
from sqlalchemy.orm import Session

from app.models import Asset, QaLog, Reit
from app.qa import agent, guard, tools
from qa_fakes import FakeClient, reply, text, tool_use


@pytest.fixture
def session(migrated_engine):
    with Session(migrated_engine) as s:
        yield s


@pytest.fixture
def han(session):
    reit = Reit(name="한화리츠", corp_code="00000001")
    session.add(reit)
    session.commit()
    session.add(Asset(reit_id=reit.id, name="한화빌딩", acquisition_price=Decimal("321000000000"), currency="KRW", acquired_at=date(2025, 3, 1)))
    session.commit()
    return reit


@pytest.fixture(autouse=True)
def stub_calculations(monkeypatch, han, session):
    asset_id = session.scalar(select(Asset.id).where(Asset.reit_id == han.id))
    row = dict(
        asset_id=asset_id,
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
    monkeypatch.setattr(tools, "latest_valuations", lambda s, reit_name=None: [row])


def hit(chunk_id=1):
    return SimpleNamespace(
        chunk_id=chunk_id,
        rcept_no="20260101000001",
        reit_id=1,
        reit="한화리츠",
        report_name="투자설명서",
        kind="borrowing",
        filed_at=date(2026, 1, 5),
        section="3. 자금 차입",
        text="차입금은 3년 만기 변동금리로 조달한다.",
        url="https://dart.fss.or.kr/x",
        score=0.9,
    )


def run(session, question, client, *, reit_id=None, config=None, searcher=None, history=None):
    config = config or agent.Config(daily_cap_usd=10, question_cap_usd=5)
    return list(agent.answer(session, question, reit_id=reit_id, history=history, client=client, embedder=None, searcher=searcher, config=config))


def kinds(events):
    return [e["type"] for e in events]


def joined(events):
    return "".join(e["delta"] for e in events if e["type"] == "text")


def test_tool_loop_then_cited_answer(session, han):
    client = FakeClient(
        reply(tool_use("get_valuation", {}, id="t1")),
        reply(text("한화빌딩 편입가는 3,210억 원이고 모델 추정 범위는 2,900억 원 ~ 3,750억 원이다 [S1].")),
    )

    events = run(session, "한화빌딩 편입가가 추정 범위 안이야?", client, reit_id=han.id)

    assert kinds(events) == ["start", "tool", "tool_result", "text", "sources", "notice", "done"]
    assert events[1]["name"] == "get_valuation" and events[1]["label"] == "편입가 검증 조회"
    assert events[2] == {"type": "tool_result", "id": "t1", "ok": True, "summary": "자산 1건 중 추정 1건"}
    assert "3,210억 원" in joined(events)
    sources = next(e for e in events if e["type"] == "sources")["items"]
    assert [s["id"] for s in sources] == ["S1"] and sources[0]["kind"] == "valuation"
    assert events[-2]["text"] == guard.NOTICE
    assert events[-1]["steps"] == 2 and events[-1]["usage"]["cost_usd"] > 0

    log = session.scalars(select(QaLog)).one()
    assert log.status == "ok" and log.steps == 2 and log.reit_id == han.id
    assert log.answer.startswith("한화빌딩 편입가")
    assert [t["name"] for t in log.tools] == ["get_valuation"]
    assert log.sources[0]["id"] == "S1" and log.warnings == []
    assert log.input_tokens == 2000 and log.output_tokens == 400 and float(log.cost_usd) > 0


def test_request_shape_and_assistant_turn_is_passed_back_unchanged(session, han):
    first = reply(tool_use("get_valuation", {}, id="t1"))
    client = FakeClient(first, reply(text("확인했다 [S1].")))

    run(session, "한화빌딩은?", client, reit_id=han.id)

    one, two = client.calls
    assert one["model"] == "claude-opus-5-5" and one["output_config"] == {"effort": "medium"}
    assert "thinking" not in one and "tool_choice" not in one
    assert one["betas"] == [agent.FALLBACK_BETA] and one["fallbacks"] == "default"
    assert {t["name"] for t in one["tools"]} == {"get_valuation", "get_refinancing", "search_disclosures", "get_ownership", "compare_refinancing"}
    assert one["system"][0]["cache_control"] == {"type": "ephemeral"} and "한화리츠" in one["system"][0]["text"]
    assert "[화면에서 고른 리츠: 한화리츠]" in one["messages"][0]["content"]
    # 두 번째 요청: 모델의 응답 블록을 그대로 돌려주고, 도구 결과가 이어진다
    assert two["n_messages"] == 3
    assistant, results = two["messages"][1], two["messages"][2]
    assert assistant["content"] is first.content
    assert results["content"][0]["type"] == "tool_result" and results["content"][0]["tool_use_id"] == "t1"
    assert "한화빌딩" in results["content"][0]["content"]


def test_fallbacks_are_only_sent_for_models_that_support_them(session, han):
    client = FakeClient(reply(text("질문과 상관없는 답")))
    run(session, "배당은?", client, config=agent.Config(model="claude-haiku-5-5", daily_cap_usd=10))
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_last_step_cannot_call_tools(session, han):
    loop = [reply(tool_use("get_valuation", {}, id=f"t{i}")) for i in range(1, 5)]
    client = FakeClient(*loop, reply(text("여기까지 확인된 내용만 답한다 [S1].")))

    events = run(session, "한화빌딩은?", client, reit_id=han.id)

    assert [c.get("tool_choice") for c in client.calls] == [None, None, None, None, {"type": "none"}]
    assert events[-1]["steps"] == 5 and kinds(events).count("tool") == 4


def test_question_asking_for_advice_never_reaches_the_model(session, han):
    client = FakeClient()

    events = run(session, "한화리츠 지금 사도 될까요?", client, reit_id=han.id)

    assert kinds(events) == ["start", "blocked", "notice", "done"]
    assert events[1]["text"] == guard.BLOCKED_QUESTION and events[-1]["steps"] == 0
    assert client.calls == []
    assert session.scalars(select(QaLog)).one().status == "blocked"


def test_an_answer_that_reads_as_advice_is_withheld(session, han):
    client = FakeClient(reply(tool_use("get_valuation", {})), reply(text("편입가가 범위 안에 있으니 매수를 추천합니다 [S1].")))

    events = run(session, "한화빌딩은?", client, reit_id=han.id)

    assert "text" not in kinds(events) and "sources" not in kinds(events)
    assert "blocked" in kinds(events)
    log = session.scalars(select(QaLog)).one()
    assert log.status == "blocked" and log.answer == guard.BLOCKED_ANSWER


def test_unknown_markers_unfounded_numbers_and_assertive_words_become_warnings(session, han):
    client = FakeClient(
        reply(tool_use("get_valuation", {})),
        reply(text("편입가는 3,210억 원이고 모델 추정은 4,567억 원이라 고가 매입으로 보인다 [S1][S7].")),
    )

    events = run(session, "한화빌딩은?", client, reit_id=han.id)

    answer = joined(events)
    assert "[S7]" not in answer and "[S1]" in answer
    warnings = next(e for e in events if e["type"] == "warnings")["items"]
    assert any("S7" in w for w in warnings)
    assert any("4,567" in w for w in warnings)
    assert any("고가 매입" in w for w in warnings)
    assert session.scalars(select(QaLog)).one().warnings == warnings


def test_answer_without_tools_is_flagged_as_unfounded(session, han):
    events = run(session, "리츠가 뭐야?", FakeClient(reply(text("리츠는 부동산투자회사다."))))
    warnings = next(e for e in events if e["type"] == "warnings")["items"]
    assert any("근거 없이" in w for w in warnings)
    assert next(e for e in events if e["type"] == "sources")["items"] == []


def test_a_long_answer_streams_in_pieces_that_rejoin_to_the_original(session, han):
    body = "한화빌딩은 편입가가 추정 범위 안에 있다 [S1].\n" * 30
    client = FakeClient(reply(tool_use("get_valuation", {})), reply(text(body)))

    events = run(session, "한화빌딩은?", client, reit_id=han.id)

    pieces = [e["delta"] for e in events if e["type"] == "text"]
    assert len(pieces) > 3 and all(len(p) <= agent.CHUNK_CHARS for p in pieces)
    assert "".join(pieces) == body.strip()


def test_daily_cost_cap_stops_before_calling_the_model(session, han):
    session.add(QaLog(question="이전 질문", status="ok", cost_usd=Decimal("3.5")))
    session.commit()
    client = FakeClient()

    events = run(session, "한화빌딩은?", client, config=agent.Config(daily_cap_usd=3.0))

    assert kinds(events) == ["start", "error"] and "한도" in events[1]["message"] and "한국 시간" in events[1]["message"]
    assert client.calls == []
    assert session.scalars(select(QaLog).order_by(QaLog.id.desc())).first().status == "limit"


def test_evaluation_runs_do_not_count_toward_the_daily_cap(session, han):
    session.add(QaLog(question="평가 질문", status="ok", source="eval", cost_usd=Decimal("9.0")))
    session.commit()
    client = FakeClient(reply(text("리츠는 부동산투자회사다.")))

    events = run(session, "리츠가 뭐야?", client, config=agent.Config(daily_cap_usd=3.0))

    assert kinds(events)[-1] == "done"
    assert agent.spent_today(session) < 1


def test_per_question_cap_stops_a_runaway_conversation(session, han):
    client = FakeClient(reply(tool_use("get_valuation", {}), input_tokens=1_000_000, output_tokens=100_000), reply(text("도달하지 않는다")))

    events = run(session, "한화빌딩은?", client, config=agent.Config(daily_cap_usd=100, question_cap_usd=1.0))

    assert kinds(events)[-1] == "error" and len(client.calls) == 1
    log = session.scalars(select(QaLog)).one()
    assert log.status == "error" and "한도" in log.error and float(log.cost_usd) > 1


def request():
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    "failure, shown",
    [
        (anthropic.APIConnectionError(request=request()), "잠시 뒤에"),
        (anthropic.AuthenticationError("bad key", response=httpx.Response(401, request=request()), body=None), "설정에 문제"),
        (anthropic.InternalServerError("overloaded", response=httpx.Response(529, request=request()), body=None), "잠시 뒤에"),
    ],
)
def test_api_failures_become_error_events_and_are_logged(session, han, failure, shown):
    events = run(session, "한화빌딩은?", FakeClient(failure), reit_id=han.id)

    assert kinds(events) == ["start", "error"] and shown in events[1]["message"]
    assert "sk-ant" not in str(events)  # 키나 내부 문장을 내보내지 않는다
    log = session.scalars(select(QaLog)).one()
    assert log.status == "error" and type(failure).__name__ in log.error


def test_refusal_and_cut_off_answers_are_reported(session, han):
    refusal = reply(text("답하지 않겠다"), stop="refusal")
    events = run(session, "한화빌딩은?", FakeClient(refusal), reit_id=han.id)
    assert kinds(events)[-1] == "error" and "답하지 않았다" in events[-1]["message"]

    cut = reply(stop="max_tokens")
    events = run(session, "한화빌딩은?", FakeClient(cut), reit_id=han.id)
    assert kinds(events)[-1] == "error" and "끊겼다" in events[-1]["message"]


def test_unexpected_bug_does_not_crash_the_stream(session, han):
    class Broken:
        beta = SimpleNamespace(messages=SimpleNamespace(stream=lambda **_: (_ for _ in ()).throw(KeyError("boom"))))

    events = run(session, "한화빌딩은?", Broken(), reit_id=han.id)

    assert kinds(events) == ["start", "error"] and "boom" not in events[1]["message"]
    assert "KeyError" in session.scalars(select(QaLog)).one().error


def test_closing_the_stream_early_still_closes_the_log(session, han):
    gen = agent.answer(session, "한화빌딩은?", reit_id=han.id, client=FakeClient(reply(text("[S1]"))), embedder=None, config=agent.Config(daily_cap_usd=10))
    assert next(gen)["type"] == "start"
    gen.close()  # 브라우저를 닫은 경우

    log = session.scalars(select(QaLog)).one()
    assert log.status == "error" and "끊겨" in log.error


def test_cost_arithmetic_uses_the_model_price():
    usage = agent.Usage(model="claude-opus-5-5")
    usage.add(SimpleNamespace(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=500_000, cache_creation_input_tokens=0))
    assert usage.cost_usd == pytest.approx(4.0 + 2.0 + 0.1)
    assert agent.Usage(model="some-new-model").cost_usd == 0
    unknown = agent.Usage(model="some-new-model")
    unknown.add(SimpleNamespace(input_tokens=1_000_000, output_tokens=0))
    assert unknown.cost_usd == pytest.approx(10.0)  # 모르는 모델은 가장 비싼 값으로 센다


def test_split_text_never_loses_characters():
    sample = "가나다 라마바\n" * 80 + "끝"
    assert "".join(agent.split_text(sample)) == sample
    assert agent.split_text("") == []
    assert all(len(p) <= agent.CHUNK_CHARS for p in agent.split_text("x" * 1000))


# --- 비용 예약, 동시성, 하루 경계 -----------------------------------------------------------------------------


def test_questions_in_flight_count_toward_the_daily_cap(session, han):
    session.add(QaLog(question="진행 중인 질문", status="error", error=agent.IN_PROGRESS, cost_usd=Decimal("0.3")))
    session.commit()
    client = FakeClient()

    events = run(session, "한화빌딩은?", client, config=agent.Config(daily_cap_usd=0.3))

    assert kinds(events) == ["start", "error"] and client.calls == []


def test_the_reservation_is_visible_while_the_model_works_and_is_replaced_by_the_real_cost(session, han):
    engine = session.get_bind()
    seen = []

    class Peek(FakeClient):
        def _stream(self, **params):
            with Session(engine) as other:  # 다른 연결에서 본다: 진행 중인 질문이 한도에 보이는지, 이쪽이 연결을 붙잡고 있지 않은지
                row = other.scalars(select(QaLog)).one()
                seen.append((row.status, row.error, float(row.cost_usd), session.in_transaction()))
            return super()._stream(**params)

    client = Peek(reply(tool_use("get_valuation", {}, id="t1"), input_tokens=200_000, output_tokens=0), reply(text("확인했다 [S1]."), input_tokens=1000, output_tokens=200))

    run(session, "한화빌딩은?", client, reit_id=han.id, config=agent.Config(daily_cap_usd=10, question_cap_usd=5))

    assert seen[0] == ("error", agent.IN_PROGRESS, agent.RESERVE_USD, False)
    assert seen[1][2] == pytest.approx(0.8)  # 첫 호출에 이미 0.8달러를 썼으니 미리 잡은 값보다 크게 고쳐 둔다
    assert seen[1][3] is False
    log = session.scalars(select(QaLog)).one()
    assert log.status == "ok" and float(log.cost_usd) == pytest.approx(0.8 + 0.008)


def test_a_short_question_is_replaced_by_its_small_real_cost(session, han):
    run(session, "리츠가 뭐야?", FakeClient(reply(text("리츠는 부동산투자회사다."))))
    assert 0 < float(session.scalars(select(QaLog)).one().cost_usd) < agent.RESERVE_USD


def test_concurrent_questions_wait_for_each_other_at_the_daily_cap(migrated_engine, han):
    """한도에 한 건만 남았을 때 동시에 온 두 질문이 둘 다 지나가지 못한다: 둘째는 첫째가 잡아 둔 비용을 보고 멈춘다."""
    results = {}

    def worker():
        with Session(migrated_engine) as other:
            results["events"] = list(
                agent.answer(other, "한화빌딩은?", client=FakeClient(), embedder=None, config=agent.Config(daily_cap_usd=agent.RESERVE_USD, question_cap_usd=5))
            )

    holder = Session(migrated_engine)  # 첫 질문이 한도를 확인하는 도중이라고 보고 잠금을 쥔다
    holder.execute(sql_text("SELECT pg_advisory_xact_lock(:key)"), {"key": agent.CAP_LOCK_KEY})
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(0.6)
    assert thread.is_alive() and "events" not in results  # 둘째 질문은 잠금에서 기다린다

    holder.add(QaLog(question="먼저 온 질문", status="error", error=agent.IN_PROGRESS, cost_usd=Decimal(str(agent.RESERVE_USD))))
    holder.commit()  # 잡아 둔 비용을 저장하면서 잠금이 풀린다
    thread.join(10)
    holder.close()

    assert not thread.is_alive()
    assert kinds(results["events"]) == ["start", "error"] and "한도" in results["events"][1]["message"]


def test_the_daily_window_starts_at_midnight_in_korea(session, han):
    start = session.scalar(sql_text("select timezone('Asia/Seoul', date_trunc('day', timezone('Asia/Seoul', now())))"))
    session.add_all(
        [
            QaLog(question="어제 밤", status="ok", cost_usd=Decimal("1.0"), created_at=start - timedelta(minutes=1)),
            QaLog(question="오늘 새벽", status="ok", cost_usd=Decimal("2.0"), created_at=start + timedelta(seconds=1)),
        ]
    )
    session.commit()

    assert agent.spent_today(session) == pytest.approx(2.0)


def test_evaluation_questions_are_not_stopped_by_the_daily_cap(session, han):
    session.add(QaLog(question="이전 질문", status="ok", cost_usd=Decimal("9")))
    session.commit()

    events = list(agent.answer(session, "리츠가 뭐야?", client=FakeClient(reply(text("리츠는 부동산투자회사다."))), embedder=None, config=agent.Config(daily_cap_usd=3.0), source="eval"))

    assert kinds(events)[-1] == "done"


def test_a_final_answer_is_not_thrown_away_for_exceeding_the_question_cap(session, han):
    client = FakeClient(reply(text("리츠는 부동산투자회사다."), input_tokens=1_000_000, output_tokens=100_000))

    events = run(session, "리츠가 뭐야?", client, config=agent.Config(daily_cap_usd=100, question_cap_usd=0.5))

    assert kinds(events)[-1] == "done" and "text" in kinds(events)
    log = session.scalars(select(QaLog)).one()
    assert log.status == "ok" and float(log.cost_usd) > 0.5


@pytest.mark.parametrize("stop", ["max_tokens", "model_context_window_exceeded"])
def test_a_cut_off_answer_is_an_error_even_when_it_has_some_text(session, han, stop):
    events = run(session, "한화빌딩은?", FakeClient(reply(text("편입가는 3,210억 원이고 추정 범위는"), stop=stop)), reit_id=han.id)

    assert kinds(events) == ["start", "error"] and "끊겼다" in events[1]["message"]
    log = session.scalars(select(QaLog)).one()
    assert log.status == "error" and log.error == stop and log.answer is None


def test_zero_width_characters_do_not_hide_an_advice_question(session, han):
    client = FakeClient()

    events = run(session, "한화리츠 지금 사\u200b도 될까요?", client, reit_id=han.id)

    assert kinds(events) == ["start", "blocked", "notice", "done"] and client.calls == []
    assert "\u200b" not in session.scalars(select(QaLog)).one().question


def test_combined_citation_markers_still_produce_sources(session, han):
    searcher = lambda *args, **kwargs: [hit(1), hit(2)]  # noqa: E731
    client = FakeClient(reply(tool_use("search_disclosures", {"query": "차입"}, id="t1")), reply(text("차입금은 3년 만기 변동금리다 [S1, S2].")))

    events = run(session, "차입 조건은?", client, searcher=searcher)

    sources = next(e for e in events if e["type"] == "sources")["items"]
    assert [s["id"] for s in sources] == ["S1", "S2"]
    assert "[S1][S2]" in joined(events) and "warnings" not in kinds(events)


# --- 앞선 대화(단기 메모리) ---------------------------------------------------------------------------------


def sent_messages(call):
    """그 요청을 보낸 순간의 messages. 가짜 클라이언트는 목록을 참조로 두므로 뒤에 붙은 차례는 잘라 낸다."""
    return call["messages"][: call["n_messages"]]


def test_a_single_question_still_sends_one_user_message(session, han):
    client = FakeClient(reply(tool_use("get_valuation", {}, id="t1")), reply(text("확인했다 [S1].")))

    run(session, "한화빌딩은?", client, reit_id=han.id)

    assert sent_messages(client.calls[0]) == [{"role": "user", "content": "[화면에서 고른 리츠: 한화리츠]\n질문: 한화빌딩은?"}]
    assert session.scalars(select(QaLog)).one().history_turns == 0


def test_history_goes_before_the_new_question_in_order_without_source_markers(session, han):
    history = [
        ("한화리츠 편입가는?", "한화빌딩 편입가는 3,210억 원입니다 [S1]. 추정 범위 안입니다[S1, S2]."),
        ("차입은?", "1년 안 만기 차입은 2건입니다 [S3]."),
    ]
    client = FakeClient(reply(text("리츠는 부동산투자회사다.")))

    run(session, "그 중 가장 큰 건?", client, reit_id=han.id, history=history)

    assert sent_messages(client.calls[0]) == [
        {"role": "user", "content": "질문: 한화리츠 편입가는?"},
        {"role": "assistant", "content": "한화빌딩 편입가는 3,210억 원입니다. 추정 범위 안입니다."},
        {"role": "user", "content": "질문: 차입은?"},
        {"role": "assistant", "content": "1년 안 만기 차입은 2건입니다."},
        {"role": "user", "content": "[화면에서 고른 리츠: 한화리츠]\n질문: 그 중 가장 큰 건?"},
    ]
    assert "앞선 질문과 답은" in client.calls[0]["system"][0]["text"]
    assert session.scalars(select(QaLog)).one().history_turns == 2


def test_only_the_most_recent_turns_are_kept(session, han):
    history = [(f"질문 {i}번", f"답 {i}번") for i in range(1, 6)]
    client = FakeClient(reply(text("리츠는 부동산투자회사다.")))

    run(session, "그럼 마지막은?", client, history=history)

    sent = sent_messages(client.calls[0])
    assert [m["content"] for m in sent if m["role"] == "assistant"] == ["답 3번", "답 4번", "답 5번"]
    assert len(sent) == 2 * agent.MAX_HISTORY_TURNS + 1


def test_history_turns_that_could_not_have_happened_are_dropped(session, han):
    """권유를 묻는 질문은 처음에 막혀 답이 없고, 권유하는 답은 내보내지 않았다. 그런 쌍이 오면 화면이 아니라 손으로 만든 것이라 뺀다."""
    def sent_with(history):
        client = FakeClient(reply(text("리츠는 부동산투자회사다.")))
        run(session, "그럼 이유는?", client, history=history)
        return [m["content"] for m in sent_messages(client.calls[0])]

    kept = ("편입가 위치는?", "추정 범위 안입니다 [S1].")
    expected = ["질문: 편입가 위치는?", "추정 범위 안입니다.", "질문: 그럼 이유는?"]
    # 질문만 걸리는 쌍(답은 멀쩡함), 답만 걸리는 쌍(질문은 멀쩡함), 빈 질문을 따로 시험한다. 셋 다 최근 3개 안에 있다
    assert sent_with([("한화리츠 지금 사도 될까요?", "추정 범위 안입니다."), kept]) == expected
    assert sent_with([("편입가는?", "편입가가 범위 안이니 매수를 추천합니다 [S1]."), kept]) == expected
    assert sent_with([("   ", "빈 질문에 붙은 답"), kept]) == expected
    assert [log.history_turns for log in session.scalars(select(QaLog).order_by(QaLog.id))] == [1, 1, 1]


def test_the_new_question_is_still_guarded_with_history(session, han):
    client = FakeClient()

    events = run(session, "그럼 지금 사도 될까요?", client, history=[("편입가 위치는?", "추정 범위 안입니다.")])

    assert kinds(events) == ["start", "blocked", "notice", "done"] and client.calls == []
    assert session.scalars(select(QaLog)).one().history_turns == 0  # 모델을 부르지 않았다


def test_numbers_only_found_in_history_are_not_counted_as_grounded(session, han):
    """앞선 답의 숫자를 다시 쓰려면 이번에 도구를 불러 확인해야 한다. 이번 질문에 쓴 숫자는 근거로 친다."""
    client = FakeClient(reply(text("앞서 말한 4,567억 원과 질문의 1,234억 원입니다.")))

    events = run(session, "1,234억 원과 비교하면?", client, history=[("편입가는?", "편입가는 4,567억 원입니다 [S1].")])

    warnings = next(e for e in events if e["type"] == "warnings")["items"]
    unfounded = next(w for w in warnings if "근거에서 찾지 못한" in w)
    assert "4,567억" in unfounded and "1,234억" not in unfounded


def test_markers_copied_from_history_are_dropped_from_the_answer(session, han):
    client = FakeClient(reply(tool_use("get_valuation", {}, id="t1")), reply(text("편입가는 3,210억 원이다 [S1][S4].")))

    events = run(session, "다시 확인해 줘", client, reit_id=han.id, history=[("차입은?", "차입은 2건입니다 [S4].")])

    assert "[S4]" not in joined(events) and "[S1]" in joined(events)
    assert [s["id"] for s in next(e for e in events if e["type"] == "sources")["items"]] == ["S1"]


def test_prepare_history_cuts_long_text_and_accepts_nothing():
    assert agent.prepare_history(None) == [] and agent.prepare_history([]) == []
    [(question, answer_text)] = agent.prepare_history([("가" * 900, "나" * 3000)])
    assert len(question) == agent.HISTORY_QUESTION_CHARS and len(answer_text) == agent.HISTORY_ANSWER_CHARS


def test_unexpected_errors_are_logged_on_the_server(session, han, caplog, monkeypatch):
    class Broken:
        beta = SimpleNamespace(messages=SimpleNamespace(stream=lambda **_: (_ for _ in ()).throw(KeyError("boom"))))

    monkeypatch.setattr(agent.logger, "disabled", False)  # 이 프로세스에서 alembic이 fileConfig로 기존 로거를 꺼 두었을 수 있다(마이그레이션 fixture)
    with caplog.at_level(logging.ERROR, logger="app.qa.agent"):
        run(session, "한화빌딩은?", Broken(), reit_id=han.id)

    assert any("예기치 못한 오류" in record.getMessage() and record.exc_info for record in caplog.records)

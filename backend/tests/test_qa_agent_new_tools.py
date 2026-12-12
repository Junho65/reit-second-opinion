"""Q&A 에이전트가 새 도구(get_ownership, compare_refinancing)를 부르는 흐름. 가짜 클라이언트로 모델 응답을 정해 두고 임시 Postgres에서 확인한다.

도구 결과에 있는 반올림한 지분율과 순위, 금액만 답에 쓰면 근거 없는 숫자 경고가 붙지 않아야 한다.
"""
from datetime import date, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Debt, QaLog, Reit
from app.ownership import curated
from app.qa import agent, tools
from qa_fakes import FakeClient, reply, text, tool_use

IGIS_JSON = Path(curated.DATA_DIR) / "igis_residence.json"


@pytest.fixture
def session(migrated_engine):
    with Session(migrated_engine) as s:
        yield s


def run(session, question, client, *, reit_id=None):
    config = agent.Config(daily_cap_usd=10, question_cap_usd=5)
    return list(agent.answer(session, question, reit_id=reit_id, client=client, embedder=None, config=config))


def joined(events):
    return "".join(e["delta"] for e in events if e["type"] == "text")


def test_ownership_question_gets_a_cited_answer_without_number_warnings(session):
    reit = Reit(name="이지스레지던스리츠", corp_code="01436628")
    session.add(reit)
    session.flush()
    curated.load_file(session, IGIS_JSON)
    session.add(
        Debt(
            reit_id=reit.id, instrument="loan", amount_million_krw=101_388, maturity_date=date.today() + timedelta(days=100),
            snapshot_as_of=date(2026, 6, 30), matched_assets=["이지스458호"], consolidation_scope="non_consolidated_lookthrough", lookthrough_only=True,
        )
    )
    session.commit()
    client = FakeClient(
        reply(tool_use("get_ownership", {"reit": "이지스레지던스리츠"}, id="t1")),
        reply(
            text(
                "이지스레지던스리츠는 이지스 151호를 직접 46%, 이지스 166호를 거쳐 10% 더 가져 실질 지분이 51%입니다 [S1][S2]. "
                "Illini Tower의 실질 지분은 99% 초과이고, 배정된 차입 1,014억 원이 1년 안에 만기가 옵니다 [S1]."
            )
        ),
    )

    events = run(session, "이지스레지던스리츠의 실질 지분 구조는?", client)

    tool = next(e for e in events if e["type"] == "tool")
    assert tool["name"] == "get_ownership" and tool["label"] == "지분 구조 조회"
    assert "51%" in joined(events)
    sources = next(e for e in events if e["type"] == "sources")["items"]
    assert sources and all(s["kind"] == "ownership" and s["url"].startswith("https://dart.fss.or.kr") for s in sources)
    assert not any(e["type"] == "warnings" for e in events)
    log = session.scalars(select(QaLog)).one()
    assert log.status == "ok" and log.warnings == []
    # 시스템 프롬프트가 새 도구와 지분율 규칙을 알린다
    system = client.calls[0]["system"][0]["text"]
    assert "get_ownership" in system and "compare_refinancing" in system and "정수 %" in system
    assert {d["name"] for d in client.calls[0]["tools"]} >= {"get_ownership", "compare_refinancing"}


def test_comparison_question_may_say_most_because_the_tool_compared(session, monkeypatch):
    reits = [Reit(name=name) for name in ("가리츠", "나리츠", "다리츠")]
    session.add_all(reits)
    session.commit()

    def row(reit, principal):
        scenario = dict(shift_pct=0.0, extra_interest_low=1e9, extra_interest_high=3e9, dps_low=90.0, dps_high=96.0, price_low=None, price_high=None)
        return dict(
            reit_id=reit.id, reit=reit.name, as_of=date(2026, 11, 13), current_dps=100.0, excluded=[], scenarios=[scenario],
            loans=[dict(name="대출", principal_krw=principal, share=1.0, maturity_date="2027-04-01")] if principal else [],
        )

    rows = [row(reits[0], 150e9), row(reits[1], 321e9), row(reits[2], 0)]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)
    client = FakeClient(
        reply(tool_use("compare_refinancing", {"metric": "debt_due_1y"}, id="t1")),
        reply(
            text(
                "1년 안에 만기가 오는 차입은 비교한 3곳 중 나리츠가 3,210억 원으로 가장 많고, 가리츠가 1,500억 원입니다 [S1]. "
                "다리츠는 1년 안에 만기가 오는 차입이 없어 0원입니다 [S1]."
            )
        ),
    )

    events = run(session, "1년 안에 만기가 오는 차입이 가장 많은 리츠는?", client)

    tool = next(e for e in events if e["type"] == "tool")
    assert tool["label"] == "리츠 비교" and tool["input"] == {"metric": "1년 안 만기 차입"}
    result = next(e for e in events if e["type"] == "tool_result")
    # 1년 안 만기 차입이 없는 다리츠는 빠지지 않고 0원으로 순위에 든다
    assert result["ok"] and result["summary"] == "3곳 비교, 0곳 빠짐"
    (source,) = next(e for e in events if e["type"] == "sources")["items"]
    assert source["kind"] == "refinancing" and source["title"] == "차환 후 배당 계산: 리츠 3곳 비교 (금리 기준일 2026-11-13)"
    assert not any(e["type"] == "warnings" for e in events)
    assert session.scalars(select(QaLog)).one().warnings == []
    # 비교 도구의 순위일 때만 '가장'을 쓰도록 프롬프트가 허락하고, 도구가 1위를 단정할 수 없다고 적으면 막는다
    system = client.calls[0]["system"][0]["text"]
    assert "compare_refinancing 결과의 순위만은" in system and f"'{tools.UNSETTLED}'가 있으면 '가장'을 쓰지 않고" in system
    tool_message = next(
        block["content"] for m in client.calls[1]["messages"] if isinstance(m["content"], list)
        for block in m["content"] if isinstance(block, dict) and block.get("type") == "tool_result"
    )
    assert tools.SETTLED in tool_message and tools.UNSETTLED not in tool_message


def test_a_made_up_comparison_number_is_still_flagged(session, monkeypatch):
    reit = Reit(name="가리츠")
    session.add(reit)
    session.commit()
    scenario = dict(shift_pct=0.0, extra_interest_low=1e9, extra_interest_high=3e9, dps_low=90.0, dps_high=96.0, price_low=None, price_high=None)
    rows = [dict(reit_id=reit.id, reit="가리츠", as_of=date(2026, 11, 13), current_dps=100.0, excluded=[], scenarios=[scenario],
                 loans=[dict(name="대출", principal_krw=150e9, share=1.0)])]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)
    client = FakeClient(
        reply(tool_use("compare_refinancing", {"metric": "debt_due_1y"}, id="t1")),
        reply(text("가리츠의 1년 안 만기 차입은 1,750억 원입니다 [S1].")),
    )

    events = run(session, "1년 안에 만기가 오는 차입이 가장 많은 리츠는?", client)

    warnings = next(e for e in events if e["type"] == "warnings")["items"]
    assert any("1,750억" in w for w in warnings)

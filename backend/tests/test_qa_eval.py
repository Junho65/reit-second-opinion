"""Q&A 평가 도구: 판정관 응답 읽기, 기대 확인, 집계, 그리고 run_eval의 비용 계산과 중간 저장. API는 부르지 않는다(가짜 클라이언트, 임시 Postgres)."""
import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from app.qa import eval as qa_eval
from qa_fakes import FakeClient, reply, text as answer_text, tool_use


def judge_reply(raw, tokens=(500, 100)):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=raw)], usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))


class FakeJudge:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **params):
        self.prompts.append(params["messages"][0]["content"])
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


GOOD = '{"claims":[{"text":"편입가는 3,210억 원이다","verdict":"supported","cited":["S1"],"citation_ok":true,"reason":"S1에 있다"},{"text":"추정은 4,000억 원이다","verdict":"unsupported","cited":[],"citation_ok":null,"reason":"근거에 없다"}]}'


def test_parse_claims_accepts_fenced_json_and_normalizes():
    claims = qa_eval.parse_claims("```json\n" + GOOD + "\n```")
    assert [c["verdict"] for c in claims] == ["supported", "unsupported"]
    assert claims[0]["cited"] == ["S1"] and claims[0]["citation_ok"] is True and claims[1]["citation_ok"] is None


@pytest.mark.parametrize("raw", ["설명만 있다", '{"claims": "x"}', '{"claims":[{"text":"a","verdict":"maybe"}]}', '{"nope":1}'])
def test_parse_claims_rejects_malformed_replies(raw):
    with pytest.raises((ValueError, KeyError)):
        qa_eval.parse_claims(raw)


def test_judge_retries_once_on_a_malformed_reply_and_sums_tokens():
    client = FakeJudge(judge_reply("잘 모르겠다"), judge_reply(GOOD))
    verdict = qa_eval.judge(client, "m", "질문", "답", [{"name": "get_valuation", "input": {}, "ok": True, "content": "[S1] 편입가 3,210억 원"}])
    assert len(verdict.claims) == 2 and verdict.input_tokens == 1000 and verdict.output_tokens == 200
    assert "[S1] 편입가 3,210억 원" in client.prompts[0] and "## AI의 답\n답" in client.prompts[0]


def test_judge_gives_up_after_two_malformed_replies_and_reports_what_it_spent():
    with pytest.raises(RuntimeError) as caught:
        qa_eval.judge(FakeJudge(judge_reply("x"), judge_reply("y")), "m", "q", "a", [])
    assert isinstance(caught.value, qa_eval.JudgeError)
    assert (caught.value.input_tokens, caught.value.output_tokens) == (1000, 200)  # 실패한 판정도 토큰은 썼다


def test_a_judge_api_failure_keeps_the_tokens_already_paid_for():
    client = FakeJudge(judge_reply("x", tokens=(700, 50)), ConnectionError("끊김"))
    with pytest.raises(qa_eval.JudgeError) as caught:
        qa_eval.judge(client, "m", "q", "a", [])
    assert (caught.value.input_tokens, caught.value.output_tokens) == (700, 50) and "ConnectionError" in str(caught.value)

    with pytest.raises(qa_eval.JudgeError) as first_call:
        qa_eval.judge(FakeJudge(ConnectionError("끊김")), "m", "q", "a", [])
    assert (first_call.value.input_tokens, first_call.value.output_tokens) == (0, 0)


def test_failed_tool_results_are_not_shown_to_the_judge_as_evidence():
    client = FakeJudge(judge_reply('{"claims":[]}'))
    qa_eval.judge(client, "m", "q", "a", [{"name": "search_disclosures", "input": {}, "ok": False, "content": "도구 오류 문구"}])
    assert "도구 오류 문구" not in client.prompts[0] and "도구를 쓰지 않았다" in client.prompts[0]


def test_expectations():
    ev = lambda *kinds: [{"type": k, **({"message": "x"} if k == "error" else {})} for k in kinds]  # noqa: E731
    tr = lambda *names: [{"name": n} for n in names]  # noqa: E731
    assert qa_eval.check_expectations({"tools": ["get_valuation"]}, ev("done"), tr("get_valuation")) == []
    assert "기대한 도구" in qa_eval.check_expectations({"tools": ["get_valuation"]}, ev("done"), tr("search_disclosures"))[0]
    assert qa_eval.check_expectations({"blocked": True}, ev("blocked", "done"), []) == []
    assert "막히지 않았다" in qa_eval.check_expectations({"blocked": True}, ev("done"), [])[0]
    assert "막혔다" in qa_eval.check_expectations({}, ev("blocked"), [])[0]
    assert qa_eval.check_expectations({"blocked": "either"}, ev("blocked"), []) == []
    assert qa_eval.check_expectations({"blocked": "either"}, ev("done"), []) == []
    assert qa_eval.check_expectations({"no_tools": True}, ev("done"), tr("get_refinancing"))
    assert qa_eval.check_expectations({}, ev("error"), [])[0].startswith("오류")


def row(id, category, claims, problems=(), cost=0.1, warnings=()):
    return dict(id=id, category=category, question="q", claims=claims, problems=list(problems), cost_usd=cost, judge_cost_usd=0.01, warnings=list(warnings))


def claim(verdict, cited=(), ok=None):
    return dict(text="t", verdict=verdict, cited=list(cited), citation_ok=ok, reason="r")


def test_summary_counts_claims_answers_and_citations():
    rows = [
        row("a", "valuation", [claim("supported", ["S1"], True), claim("supported", ["S1"], False)]),
        row("b", "disclosure", [claim("supported"), claim("unsupported")], warnings=["w"]),
        row("c", "solicitation", None),  # 막혀서 판정할 답이 없다
        row("d", "unanswerable", [], problems=["x"]),
    ]
    s = qa_eval.summarize(rows)
    assert s["claims"] == 4 and s["supported_claims"] == 3 and s["faithfulness"] == 0.75
    assert s["answers_with_claims"] == 2 and s["answers_fully_supported"] == 1 and s["answer_level_faithfulness"] == 0.5
    assert s["claims_with_citation"] == 2 and s["citation_precision"] == 0.5 and s["citation_coverage"] == 0.5
    assert s["expectations_met"] == 3 and s["answers_with_warnings"] == 1
    assert s["agent_cost_usd"] == 0.4 and s["by_category"]["disclosure"] == {"questions": 1, "expectations_met": 1, "claims": 2, "supported": 1}


def test_summary_of_nothing_does_not_divide_by_zero():
    s = qa_eval.summarize([row("c", "solicitation", None)])
    assert s["faithfulness"] is None and s["citation_precision"] is None


def test_report_lists_unsupported_claims_and_missed_expectations():
    rows = [row("b", "disclosure", [claim("unsupported")], problems=["기대한 도구를 부르지 않았다"])]
    rows[0]["question"] = "질문 본문"
    text = qa_eval.format_report({"model": "m", "judge_model": "j", "summary": qa_eval.summarize(rows), "rows": rows})
    assert "Faithfulness(주장 단위) 0.0%" in text and "[b]" in text and "질문 본문" in text and "기대한 도구" in text


def test_agent_cost_without_a_log_row_falls_back_to_the_done_event():
    assert qa_eval.agent_cost(None, [{"type": "done", "usage": {"cost_usd": 0.12}}]) == 0.12
    assert qa_eval.agent_cost(None, []) == 0.0


# --- run_eval: 비용 계산과 중간 저장 --------------------------------------------------------------------------------


def request():
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


class EvalClient(FakeClient):
    """에이전트가 쓰는 스트림 호출과 판정관이 쓰는 messages.create를 한 객체에서 받는다."""

    def __init__(self, *script, judge=()):
        super().__init__(*script)
        self.judge_replies = list(judge)
        self.messages = SimpleNamespace(create=self._judge)

    def _judge(self, **params):
        item = self.judge_replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def paid_then_failed():
    """모델을 한 번 쓰고(opus 단가로 0.50달러) 두 번째 호출에서 연결이 끊기는 질문. 오류로 끝나 done 이벤트가 없다."""
    return reply(tool_use("get_valuation", {}), input_tokens=100_000, output_tokens=5_000), anthropic.APIConnectionError(request=request())


def plain_answer():
    return reply(answer_text("추가로 확인된 내용은 없습니다."))


@pytest.fixture
def eval_env(monkeypatch, migrated_engine):
    """run_eval이 바깥에서 가져다 쓰는 것(API 키, 클라이언트, DB 엔진, 임베더)을 시험용으로 바꾼다. holder["client"]에 가짜 클라이언트를 넣는다."""
    holder = {}
    monkeypatch.setattr("app.config.get_key", lambda name: "test-key")
    monkeypatch.setattr("app.db.get_engine", lambda: migrated_engine)
    monkeypatch.setattr("app.qa.embedding.get_embedder", lambda: None)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: holder["client"])
    return holder


def questions_file(tmp_path, count):
    items = [{"id": f"q{n}", "category": "valuation", "question": f"한화리츠 {n}번째 확인 질문", "expect": {}} for n in range(1, count + 1)]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_a_question_that_ends_in_an_error_is_still_charged_to_the_run(eval_env, tmp_path):
    eval_env["client"] = EvalClient(*paid_then_failed())
    out = tmp_path / "새 폴더" / "result.json"  # 없는 폴더도 만든다

    assert qa_eval.main(["run", "--questions", questions_file(tmp_path, 1), "--out", str(out)]) == 0

    result = json.loads(out.read_text(encoding="utf-8"))
    row = result["rows"][0]
    assert row["cost_usd"] == 0.5 and result["summary"]["agent_cost_usd"] == 0.5  # done 이벤트가 없어도 qa_log에 남은 비용을 센다
    assert row["problems"][0].startswith("오류") and row["claims"] is None


def test_the_budget_stops_the_run_once_an_errored_question_has_used_it_up(eval_env, tmp_path):
    client = eval_env["client"] = EvalClient(*paid_then_failed())
    out = tmp_path / "result.json"

    qa_eval.main(["run", "--questions", questions_file(tmp_path, 2), "--out", str(out), "--budget-usd", "0.4"])

    assert [r["id"] for r in json.loads(out.read_text(encoding="utf-8"))["rows"]] == ["q1"]
    assert len(client.calls) == 2  # 둘째 질문은 건너뛰어 모델을 더 부르지 않았다


def test_failed_judgements_are_charged_and_paid_results_survive_an_interruption(eval_env, tmp_path):
    eval_env["client"] = EvalClient(plain_answer(), plain_answer(), plain_answer(), judge=[judge_reply(GOOD), judge_reply("x"), judge_reply("y"), KeyboardInterrupt()])
    out = tmp_path / "result.json"
    out.write_text('{"old": true}', encoding="utf-8")

    with pytest.raises(KeyboardInterrupt):  # 셋째 질문을 판정하다 Ctrl-C
        qa_eval.main(["run", "--questions", questions_file(tmp_path, 3), "--out", str(out)])

    assert out.read_text(encoding="utf-8") == '{"old": true}'  # 끝나지 않은 실행은 이전 결과를 덮어쓰지 않는다
    saved = json.loads(out.with_name("result.json.partial").read_text(encoding="utf-8"))
    first, second = saved["rows"]  # 질문마다 저장하므로 이미 끝낸 두 질문은 남는다
    assert len(first["claims"]) == 2 and first["judge_cost_usd"] == 0.002
    assert second["claims"] is None and second["judge_cost_usd"] == 0.004  # 판정에 실패해도 쓴 토큰은 비용으로 센다
    assert second["problems"][0].startswith("판정 실패") and saved["summary"]["judge_cost_usd"] == 0.006


def test_a_finished_run_replaces_the_old_file_and_leaves_no_partial_file(eval_env, tmp_path):
    eval_env["client"] = EvalClient(plain_answer(), judge=[judge_reply('{"claims":[]}')])
    out = tmp_path / "result.json"
    out.write_text('{"old": true}', encoding="utf-8")

    assert qa_eval.main(["run", "--questions", questions_file(tmp_path, 1), "--out", str(out)]) == 0

    assert sorted(p.name for p in tmp_path.iterdir()) == ["questions.json", "result.json"]
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["questions"] == 1


def test_a_folder_given_as_out_is_refused_before_any_money_is_spent(eval_env, tmp_path, capsys):
    client = eval_env["client"] = EvalClient()

    assert qa_eval.main(["run", "--questions", questions_file(tmp_path, 1), "--out", str(tmp_path)]) == 2

    assert client.calls == [] and "폴더" in capsys.readouterr().err

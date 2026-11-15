"""차입 조건 추출: 원문 대조(checks)는 순수 함수로, 저장과 흐름은 가짜 모델과 임시 Postgres로 확인한다(실제 API는 부르지 않는다)."""
from datetime import date
from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import json
import pytest
import subprocess
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.extraction.checks import dates_in, normalize, numbers, verify
from app.extraction.prompt import PROMPT_VERSION
from app.extraction.backends import ApiBackend, ClaudeCodeBackend, Fatal, find_claude
from app.extraction.run import candidates, describe, extract_all, recheck
from app.extraction.schema import Evidence, Extraction, Tranche
from app.models import Debt, DebtExtraction, Disclosure, Reit
from test_filing_parsers import BORROWING_KORAMCO
from test_filings import make_fetcher

SOURCE = "\n".join(BORROWING_KORAMCO)


def tranche(**overrides):
    values = dict(
        label="제10회 무보증 사모사채", instrument="unsecured_bond", bond_type="사모사채", amount_krw=14_000_000_000, currency="KRW",
        drawdown_date="2026-10-16", maturity_date="2028-10-16", term_months=None, rate_type="fixed", fixed_rate_pct=6.0, benchmark=None,
        spread_pct=None, lenders=["삼성증권(주)"], secured=False, collateral=None, replaces=None,
        evidence=[
            Evidence(field="amount", quote="1) 발행금액: 140억원"),
            Evidence(field="drawdown_date", quote="2026-10-16"),
            Evidence(field="maturity_date", quote="2028-10-16"),
            Evidence(field="rate_type", quote="4) 발행금리: 연 6.0%"),
            Evidence(field="fixed_rate", quote="4) 발행금리: 연 6.0%"),
            Evidence(field="lender", quote="5) 인수기관: 삼성증권(주)"),
        ],
    )
    values.update(overrides)
    return Tranche(**values)


def extraction(*tranches):
    return Extraction(tranches=list(tranches) or [tranche()], notes=None)


def errors(result):
    return [(i["field"], i["message"]) for i in result["issues"] if i["level"] == "error"]


def test_a_supported_extraction_passes():
    result = verify(extraction(), SOURCE, {"amount_krw": 14e9, "maturity_date": "2028-10-16"})
    assert result == {"ok": True, "issues": []}


def test_normalize_ignores_spacing_and_compatibility_characters():
    assert normalize("삼성증권 ㈜\n") == normalize("삼성증권(주)")
    assert numbers("1,250억원, 4.640%, 90bp, 2026-10-16") == [1250.0, 4.64, 90.0, 2026.0, 10.0, 16.0]


def test_a_quote_that_is_not_in_the_document_is_an_error():
    wrong = tranche(evidence=[e if e.field != "lender" else Evidence(field="lender", quote="5) 인수기관: 한국투자증권") for e in tranche().evidence])
    result = verify(extraction(wrong), SOURCE)
    assert result["ok"] is False and any("원문에서 찾지 못했다" in m for _, m in errors(result))


@pytest.mark.parametrize(
    "overrides, field",
    [
        (dict(fixed_rate_pct=6.5), "fixed_rate"),  # 근거 문장은 6.0%
        (dict(amount_krw=15_000_000_000), "amount"),  # 근거 문장은 140억원
        (dict(maturity_date="2028-10-17"), "maturity_date"),
        (dict(lenders=["한국투자증권"]), "lender"),
    ],
)
def test_a_value_the_quote_does_not_support_is_an_error(overrides, field):
    result = verify(extraction(tranche(**overrides)), SOURCE)
    assert result["ok"] is False and field in [f for f, _ in errors(result)]


def test_a_value_without_any_evidence_is_an_error():
    bare = tranche(evidence=[e for e in tranche().evidence if e.field != "fixed_rate"])
    assert ("fixed_rate", "값은 있는데 근거 문장이 없다") in errors(verify(extraction(bare), SOURCE))


def test_an_undetermined_rate_must_not_carry_a_rate_value():
    undetermined = tranche(rate_type="undetermined")
    assert any(f == "rate_type" for f, _ in errors(verify(extraction(undetermined), SOURCE)))
    ok = tranche(rate_type="undetermined", fixed_rate_pct=None, evidence=[e for e in tranche().evidence if e.field != "fixed_rate"])
    assert verify(extraction(ok), SOURCE)["ok"] is True


def test_spread_in_basis_points_two_digit_years_and_terms_are_matched():
    text = "3) 금리조건 : 3개월 CD금리 + 90bp\n2) 대출기간 : 3년('25. 11. 26. ~ '28. 11. 24.)\n4) 대출기관 : (주)한국SC은행,(주)SMBC은행"
    floating = tranche(
        instrument="loan", rate_type="floating", fixed_rate_pct=None, benchmark="CD_91D", spread_pct=0.9, drawdown_date="2025-11-26", maturity_date="2028-11-24",
        term_months=36, amount_krw=None, lenders=["㈜한국SC은행", "(주)SMBC은행"],
        evidence=[
            Evidence(field="rate_type", quote="3) 금리조건 : 3개월 CD금리 + 90bp"),
            Evidence(field="benchmark", quote="3개월 CD금리 + 90bp"),
            Evidence(field="spread", quote="3개월 CD금리 + 90bp"),
            Evidence(field="drawdown_date", quote="2) 대출기간 : 3년('25. 11. 26. ~ '28. 11. 24.)"),
            Evidence(field="maturity_date", quote="2) 대출기간 : 3년('25. 11. 26. ~ '28. 11. 24.)"),
            Evidence(field="term", quote="2) 대출기간 : 3년('25. 11. 26. ~ '28. 11. 24.)"),
            Evidence(field="lender", quote="4) 대출기관 : (주)한국SC은행,(주)SMBC은행"),
        ],
    )
    assert verify(extraction(floating), text) == {"ok": True, "issues": []}


def test_amount_and_maturity_that_differ_from_the_standard_form_are_warnings_not_errors():
    result = verify(extraction(), SOURCE, {"amount_krw": 20e9, "maturity_date": "2029-01-01"})
    assert result["ok"] is True and {i["field"] for i in result["issues"]} == {"amount", "maturity_date"}


def test_no_tranches_is_an_error():
    assert verify(Extraction(tranches=[], notes=None), SOURCE)["ok"] is False


@pytest.mark.parametrize(
    "text",
    [
        "발행일:2026.03.18",  # 점으로 구분한 날짜는 2026.03 같은 소수로 읽히면 안 된다
        "(2026.03.18~2027.03.18)",
        "2026-03-18",
        "2026. 3. 18.",
        "2026년 3월 18일",
        "발행기간 : '26. 3. 18. ~ '27. 3. 18.",
        "20260318",
        "(예정) 2026.03.18(예정)",
    ],
)
def test_dates_are_read_in_every_format_the_filings_use(text):
    assert date(2026, 3, 18) in dates_in(text)


def test_dates_do_not_come_from_amounts_or_other_numbers():
    assert dates_in("차입금액 14,000,000,000원, 금리 4.361%, 제9-1회, 3개월") == set()
    assert dates_in("2026.13.40") == set()  # 있을 수 없는 날짜


def test_a_date_range_in_one_quote_supports_both_dates_but_not_a_third():
    text = "- 제9-1회: 2026.08.14~2027.08.13"
    base = dict(
        amount_krw=None, fixed_rate_pct=None, rate_type="undetermined", lenders=[],
        drawdown_date="2026-08-14", maturity_date="2027-08-13",
        evidence=[
            Evidence(field="drawdown_date", quote="- 제9-1회: 2026.08.14~2027.08.13"),
            Evidence(field="maturity_date", quote="- 제9-1회: 2026.08.14~2027.08.13"),
            Evidence(field="rate_type", quote="- 제9-1회: 2026.08.14~2027.08.13"),
        ],
    )
    assert verify(extraction(tranche(**base)), text) == {"ok": True, "issues": []}
    off = verify(extraction(tranche(**{**base, "maturity_date": "2027-08-14"})), text)
    assert [f for f, _ in errors(off)] == ["maturity_date"]


def test_a_term_that_is_not_written_is_accepted_only_when_the_verified_dates_give_it():
    text = "2) 발행기간 : '26. 9. 8. ~ '26. 12. 8."
    base = dict(
        amount_krw=None, fixed_rate_pct=None, rate_type="undetermined", lenders=[],
        drawdown_date="2026-09-08", maturity_date="2026-12-08", term_months=3,
        evidence=[Evidence(field=name, quote="2) 발행기간 : '26. 9. 8. ~ '26. 12. 8.") for name in ("drawdown_date", "maturity_date", "term", "rate_type")],
    )
    assert verify(extraction(tranche(**base)), text) == {"ok": True, "issues": []}
    wrong = verify(extraction(tranche(**{**base, "term_months": 6})), text)
    assert [f for f, _ in errors(wrong)] == ["term"]
    no_dates = verify(extraction(tranche(**{**base, "drawdown_date": None, "evidence": [e for e in base["evidence"] if e.field != "drawdown_date"]})), text)
    assert [f for f, _ in errors(no_dates)] == ["term"]  # 차입일이 없으면 계산할 수 없다


# --- 저장과 흐름 ---------------------------------------------------------------


class FakeMessages:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def fake_client(*outcomes):
    return SimpleNamespace(messages=FakeMessages(outcomes))


def reply(parsed, stop="end_turn", tokens=(900, 300)):
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop, usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))


FORM = {"form": "borrowing", "amount_krw": 14e9, "maturity_date": "2028-10-16"}


@pytest.fixture
def seeded(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = Reit(name="테스트리츠")
        session.add(reit)
        session.flush()
        session.add(Debt(reit_id=reit.id, instrument="loan", snapshot_as_of=date(2026, 6, 30)))
        for rcept_no, day, parsed in [
            ("OLD1", date(2026, 5, 1), FORM),  # 차입 목록 기준일보다 오래됨
            ("NEW1", date(2026, 10, 16), FORM),
            ("NEW2", date(2026, 10, 20), {"error": "상환일 항목이 없다"}),  # 서식을 못 읽음
            ("NEW3", date(2026, 10, 25), FORM),
        ]:
            session.add(Disclosure(rcept_no=rcept_no, reit_id=reit.id, report_name="부동산투자회사 자금차입", kind="borrowing", filed_at=day, url="u", parsed=parsed))
    return migrated_engine


def documents(*numbers):
    return make_fetcher(documents={n: BORROWING_KORAMCO for n in numbers})


def test_only_borrowings_newer_than_the_debt_snapshot_with_a_readable_form_are_candidates(seeded):
    with Session(seeded) as session:
        assert [d.rcept_no for d in candidates(session)] == ["NEW1", "NEW3"]
        assert [d.rcept_no for d in candidates(session, include_older=True)] == ["OLD1", "NEW1", "NEW3"]
        assert [d.rcept_no for d in candidates(session, limit=1)] == ["NEW1"]


def test_extract_all_stores_pending_rows_with_checks_and_tokens_and_does_not_repeat(seeded):
    client = fake_client(reply(extraction()), reply(extraction(tranche(fixed_rate_pct=6.5))))
    with Session(seeded) as session:
        run = extract_all(session, ApiBackend(client, "m-test"), fetcher=documents("NEW1", "NEW3"), key="K", log=lambda *_: None)
    assert (run.stored, run.ok, run.needs_review, run.input_tokens, run.output_tokens) == (2, 1, 1, 1800, 600)
    call = client.messages.calls[0]
    assert call["model"] == "m-test" and call["output_format"] is Extraction and "<document>" in call["messages"][0]["content"]

    with Session(seeded) as session:
        rows = {r.disclosure_id: r for r in session.scalars(select(DebtExtraction))}
        by_rcept = {d.rcept_no: rows[d.id] for d in session.scalars(select(Disclosure)) if d.id in rows}
        assert by_rcept["NEW1"].status == "pending" and by_rcept["NEW1"].checks["ok"] is True
        assert by_rcept["NEW1"].result["tranches"][0]["fixed_rate_pct"] == 6.0 and "발행금리" in by_rcept["NEW1"].source_text
        assert by_rcept["NEW3"].checks["ok"] is False and by_rcept["NEW3"].prompt_version == PROMPT_VERSION and by_rcept["NEW3"].model == "api:m-test"
        again = extract_all(session, ApiBackend(fake_client()), fetcher=documents(), key="K", log=lambda *_: None)
    assert again.stored == 0  # 이미 읽은 공시는 다시 읽지 않는다


def test_a_refusal_or_dropped_connection_is_saved_as_failed_and_retried_next_time(seeded):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client = fake_client(reply(None, stop="refusal"), anthropic.APIConnectionError(request=request))
    with Session(seeded) as session:
        run = extract_all(session, ApiBackend(client), fetcher=documents("NEW1", "NEW3"), key="K", log=lambda *_: None)
        assert set(run.failed) == {"NEW1", "NEW3"} and run.ok == 0
        assert {r.status for r in session.scalars(select(DebtExtraction))} == {"failed"}

        retry = extract_all(session, ApiBackend(fake_client(reply(extraction()), reply(extraction()))), fetcher=documents("NEW1", "NEW3"), key="K", log=lambda *_: None)
        assert retry.ok == 2 and not retry.failed
        assert [r.status for r in session.scalars(select(DebtExtraction))] == ["pending", "pending"]  # 행이 늘지 않고 덮어쓴다


def test_a_bad_key_stops_the_run_instead_of_failing_every_filing(seeded):
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    client = fake_client(anthropic.AuthenticationError("invalid x-api-key", response=response, body=None))
    with Session(seeded) as session:
        with pytest.raises(Fatal, match="AuthenticationError"):
            extract_all(session, ApiBackend(client), fetcher=documents("NEW1", "NEW3"), key="K", log=lambda *_: None)
        assert session.scalars(select(DebtExtraction)).all() == []


def test_a_document_that_cannot_be_downloaded_is_reported_and_left_for_the_next_run(seeded):
    with Session(seeded) as session:
        run = extract_all(session, ApiBackend(fake_client(reply(extraction()))), fetcher=make_fetcher(documents={"NEW3": BORROWING_KORAMCO}, down={"NEW1"}), key="K", log=lambda *_: None)
        assert list(run.failed) == ["NEW1"] and run.stored == 1
        assert [d.rcept_no for d in candidates(session)] == ["NEW1"]


def test_describe_summarizes_tranches_and_issues(seeded):
    with Session(seeded) as session:
        extract_all(session, ApiBackend(fake_client(reply(extraction(tranche(fixed_rate_pct=6.5))))), limit=1, fetcher=documents("NEW1"), key="K", log=lambda *_: None)
        row = session.scalar(select(DebtExtraction))
        text = "\n".join(describe(row, "테스트리츠", date(2026, 10, 16)))
    assert "확인 필요" in text and "140억" in text
    assert "고정 6.5%" in text and "삼성증권(주)" in text and "! error fixed_rate" in text


def test_recheck_applies_the_current_rules_to_stored_pending_rows_without_calling_the_model(seeded):
    with Session(seeded) as session:
        extract_all(session, ApiBackend(fake_client(reply(extraction()), reply(extraction()))), fetcher=documents("NEW1", "NEW3"), key="K", log=lambda *_: None)
        assert recheck(session) == (2, 0)  # 규칙이 그대로면 아무것도 바뀌지 않는다

        # 예전 규칙으로 틀리게 저장된 것처럼 만든다: 검증 결과를 일부러 오류로 바꿔 둔다
        row = session.scalars(select(DebtExtraction).order_by(DebtExtraction.id)).first()
        row.checks = {"ok": False, "issues": [{"level": "error", "tranche": 0, "field": "drawdown_date", "message": "예전 규칙의 오류"}]}
        session.commit()
        assert recheck(session) == (2, 1)
        assert session.get(DebtExtraction, row.id).checks == {"ok": True, "issues": []}

        # 사람이 이미 처리한 행은 건드리지 않는다
        row.status = "rejected"
        row.checks = {"ok": False, "issues": []}
        session.commit()
        assert recheck(session) == (1, 0) and session.get(DebtExtraction, row.id).checks == {"ok": False, "issues": []}


# --- claude -p (구독 사용량) ----------------------------------------------------


def cli_output(**fields):
    data = {"type": "result", "is_error": False, "result": "", "stop_reason": "end_turn", "usage": {"input_tokens": 700, "cache_read_input_tokens": 100, "output_tokens": 250}}
    data.update(fields)
    return json.dumps(data, ensure_ascii=False)


class FakeRunner:
    """subprocess.run 대신 쓴다. 부른 인자와 환경을 기록하고 준비한 출력을 돌려준다."""

    def __init__(self, *outputs, returncode=0):
        self.outputs, self.returncode, self.calls = list(outputs), returncode, []

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return subprocess.CompletedProcess(args, self.returncode, stdout=out, stderr="")


def cli_backend(*outputs, **kw):
    return ClaudeCodeBackend("sonnet", claude_bin="claude-test", runner=FakeRunner(*outputs, **kw), token=kw.pop("token", None))


def test_claude_code_backend_reads_structured_output_and_counts_cached_input_tokens():
    backend = cli_backend(cli_output(structured_output=extraction().model_dump()))
    result = backend.extract(system="S", user="U")
    assert result.parsed == extraction() and result.usage == {"input_tokens": 800, "output_tokens": 250}
    assert backend.label == "claude-code:sonnet"


def test_claude_code_backend_falls_back_to_json_in_the_text_and_marks_bad_output():
    fenced = "```json\n" + extraction().model_dump_json() + "\n```"
    assert cli_backend(cli_output(result=fenced)).extract(system="S", user="U").parsed == extraction()
    assert cli_backend(cli_output(result="죄송합니다")).extract(system="S", user="U").stop_reason == "invalid_output"
    assert cli_backend(cli_output(structured_output={"tranches": "없음"})).extract(system="S", user="U").parsed is None


def test_claude_code_backend_turns_login_and_limit_errors_into_fatal_and_others_into_retryable():
    with pytest.raises(Fatal, match="setup-token"):
        cli_backend(cli_output(is_error=True, result="Failed to authenticate: OAuth session expired"), returncode=1).extract(system="S", user="U")
    with pytest.raises(Fatal):
        cli_backend(cli_output(is_error=True, result="5-hour usage limit reached"), returncode=1).extract(system="S", user="U")
    for bad in (cli_output(is_error=True, result="overloaded"), "not json", subprocess.TimeoutExpired("claude", 300)):
        with pytest.raises(Exception) as info:
            cli_backend(bad).extract(system="S", user="U")
        assert type(info.value).__name__ == "Transient"


def test_claude_code_backend_turns_tools_off_and_keeps_api_billing_and_parent_session_settings_out(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    monkeypatch.setenv("KEEP_ME", "yes")
    runner = FakeRunner(cli_output(structured_output=extraction().model_dump()))
    backend = ClaudeCodeBackend("opus", claude_bin="claude-test", runner=runner, token="tok-123")
    backend.extract(system="SYSTEM TEXT", user="USER TEXT")
    args, kwargs = runner.calls[0]
    assert args[:2] == ["claude-test", "-p"] and args[args.index("--tools") + 1] == "" and args[args.index("--model") + 1] == "opus"
    assert args[args.index("--system-prompt") + 1] == "SYSTEM TEXT" and kwargs["input"] == "USER TEXT"
    assert json.loads(args[args.index("--json-schema") + 1])["title"] == "Extraction"
    env = kwargs["env"]
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDE_CODE_CHILD_SESSION" not in env and env["KEEP_ME"] == "yes"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "tok-123"


def test_extract_all_works_end_to_end_through_claude_code_and_stops_on_a_login_error(seeded):
    ok = cli_backend(cli_output(structured_output=extraction().model_dump()), cli_output(structured_output=extraction().model_dump()))
    with Session(seeded) as session:
        run = extract_all(session, ok, fetcher=documents("NEW1", "NEW3"), key="K", log=lambda *_: None)
        assert run.ok == 2 and {r.model for r in session.scalars(select(DebtExtraction))} == {"claude-code:sonnet"}
    login = cli_backend(cli_output(is_error=True, result="Please run /login"), returncode=1)
    with Session(seeded) as session:
        session.query(DebtExtraction).delete()
        session.commit()
        with pytest.raises(Fatal):
            extract_all(session, login, fetcher=documents("NEW1", "NEW3"), key="K", log=lambda *_: None)


def test_find_claude_prefers_the_explicit_path(monkeypatch):
    monkeypatch.setenv("CLAUDE_BIN", "C:/somewhere/claude.exe")
    assert find_claude() == "C:/somewhere/claude.exe"

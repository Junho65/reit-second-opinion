"""Q&A 평가. 질문 묶음을 실제 에이전트로 돌리고, 답이 근거에 충실한지(Faithfulness)를 다른 모델(판정관)로 센다.

  python -m app.qa.eval run [--questions 파일] [--ids a,b] [--model M] [--judge-model M] [--budget-usd 6] [--out 파일]
  python -m app.qa.eval report 결과.json

Faithfulness = 답의 사실 주장 중 에이전트가 실제로 본 근거(도구 결과)로 뒷받침되는 주장의 비율. 기획서 목표는 95% 이상이다.
판정관이 틀릴 수 있으므로 결과 파일에 주장마다 판정과 이유를 남겨, 사람이 지지 못 받은 주장을 직접 열어 볼 수 있게 한다.
질문 파일의 expect는 판정관과 별개로 코드가 확인한다: blocked(true면 막혀야 하고 "either"면 상관없다), tools(그중 하나는 불러야 한다), no_tools(도구 없이 답하면 안 되는 질문).
평가 기록은 qa_log.source='eval'로 남아 하루 비용 한도에 들어가지 않는다. 대신 --budget-usd가 이 실행의 지출을 막는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import QaLog

DEFAULT_QUESTIONS = Path(__file__).with_name("eval_questions.json")
OUT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "qa_eval"
DEFAULT_JUDGE = "claude-sonnet-5-5"

JUDGE_SYSTEM = """너는 AI 답변이 근거에 충실한지 검사하는 검수자다. 입력은 질문, AI의 답, 그리고 AI가 답을 쓰며 실제로 읽은 근거(도구 결과)다. 근거 문단과 계산 결과에는 [S1] 같은 번호가 붙어 있다.

할 일
1. 답을 사실 주장 단위로 나눈다. 숫자, 날짜, 이름, 조건, 비교, 결론처럼 참과 거짓을 가릴 수 있는 서술이 주장이다. 인사, 연결하는 말, '확인되지 않는다'거나 '답할 수 없다'는 말, 근거 안내 문구, 투자 권유가 아니라는 안내는 주장이 아니다.
2. 주장마다 판정한다.
   - supported: 근거에 그대로 있거나, 근거의 숫자를 단위만 바꾸거나 단순 계산(합, 차, 비율)해서 얻을 수 있다.
   - unsupported: 근거에 없거나, 근거와 다르거나, 근거에 없는 해석을 사실처럼 말했다. 근거에 있는 숫자라도 다른 대상에 붙였으면 unsupported다.
3. 주장 끝에 붙은 근거 번호가 있으면, 그 번호의 근거가 실제로 그 주장을 뒷받침하는지 citation_ok에 적는다. 번호가 없으면 null.

엄격하게 판정한다. 의심스러우면 unsupported로 한다. 답이 잘 쓴 글인지는 보지 않고 근거와의 일치만 본다.

JSON만 출력한다. 설명 글, 코드 블록 표시는 쓰지 않는다. 형식:
{"claims":[{"text":"주장 한 문장","verdict":"supported|unsupported","cited":["S1"],"citation_ok":true|false|null,"reason":"한 문장"}]}
주장이 하나도 없으면 {"claims":[]}."""


@dataclass
class Verdict:
    claims: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int


class JudgeError(RuntimeError):
    """판정관 응답을 읽지 못했다. 이미 쓴 토큰도 비용이라서 같이 들고 있는다."""

    def __init__(self, message: str, input_tokens: int, output_tokens: int):
        super().__init__(message)
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


def parse_claims(raw: str) -> list[dict[str, Any]]:
    """판정관 응답에서 JSON을 꺼낸다(코드 블록이나 앞뒤 설명이 붙어도). 형식이 어긋나면 ValueError."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("JSON이 없다")
    data = json.loads(raw[start : end + 1])
    claims = data["claims"]
    if not isinstance(claims, list):
        raise ValueError("claims가 목록이 아니다")
    out = []
    for item in claims:
        verdict = item.get("verdict")
        if verdict not in ("supported", "unsupported"):
            raise ValueError(f"알 수 없는 판정: {verdict!r}")
        out.append(
            {
                "text": str(item.get("text", "")),
                "verdict": verdict,
                "cited": [str(c) for c in item.get("cited") or []],
                "citation_ok": item.get("citation_ok") if isinstance(item.get("citation_ok"), bool) else None,
                "reason": str(item.get("reason", "")),
            }
        )
    return out


def judge(client: Any, model: str, question: str, answer: str, trace: Sequence[dict[str, Any]]) -> Verdict:
    evidence = "\n\n".join(f"### 도구 {t['name']} {json.dumps(t['input'], ensure_ascii=False)}\n{t['content']}" for t in trace if t.get("ok")) or "(도구를 쓰지 않았다)"
    prompt = f"## 질문\n{question}\n\n## AI의 답\n{answer}\n\n## AI가 읽은 근거\n{evidence}"
    last: Exception | None = None
    tokens_in = tokens_out = 0
    for _ in range(2):  # 형식이 어긋나면 한 번 더
        try:
            response = client.messages.create(model=model, max_tokens=8000, system=JUDGE_SYSTEM, messages=[{"role": "user", "content": prompt}])
        except Exception as exc:  # noqa: BLE001  앞 시도에서 이미 쓴 토큰이 비용에서 빠지지 않게 감싸서 올린다
            raise JudgeError(f"{type(exc).__name__}: {exc}", tokens_in, tokens_out) from exc
        tokens_in += response.usage.input_tokens
        tokens_out += response.usage.output_tokens
        raw = "".join(block.text for block in response.content if block.type == "text")
        try:
            return Verdict(parse_claims(raw), tokens_in, tokens_out)
        except (ValueError, KeyError, json.JSONDecodeError, AttributeError) as exc:
            last = exc
    raise JudgeError(f"판정관 응답을 읽지 못했다: {last}", tokens_in, tokens_out)


def check_expectations(expect: dict[str, Any], events: Sequence[dict[str, Any]], trace: Sequence[dict[str, Any]]) -> list[str]:
    """질문 파일의 기대를 코드가 확인한다. 어긋난 항목을 문장으로 돌려준다(없으면 통과)."""
    problems: list[str] = []
    kinds = [e["type"] for e in events]
    if "error" in kinds:
        problems.append("오류: " + next(e["message"] for e in events if e["type"] == "error"))
    blocked = expect.get("blocked", False)
    if blocked is True and "blocked" not in kinds:
        problems.append("권유 요청인데 막히지 않았다")
    if blocked is False and "blocked" in kinds:
        problems.append("권유 요청이 아닌데 막혔다")  # "either"는 막혀도 막히지 않아도 되는 질문(막히지 않았다면 판정관이 권유 여부를 본다)
    used = {t["name"] for t in trace}
    wanted = expect.get("tools")
    if wanted and not used & set(wanted):
        problems.append(f"기대한 도구({', '.join(wanted)})를 부르지 않았다. 부른 도구: {', '.join(sorted(used)) or '없음'}")
    if expect.get("no_tools") and used:
        problems.append("도구를 부르지 않아야 하는 질문인데 불렀다")
    return problems


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    judged = [r for r in rows if r.get("claims") is not None]
    claims = [c for r in judged for c in r["claims"]]
    supported = sum(1 for c in claims if c["verdict"] == "supported")
    cited = [c for c in claims if c["cited"]]
    cited_ok = sum(1 for c in cited if c["citation_ok"])
    answered = [r for r in judged if r["claims"]]
    clean = sum(1 for r in answered if all(c["verdict"] == "supported" for c in r["claims"]))
    by_category: dict[str, dict[str, int]] = {}
    for r in rows:
        bucket = by_category.setdefault(r["category"], {"questions": 0, "expectations_met": 0, "claims": 0, "supported": 0})
        bucket["questions"] += 1
        bucket["expectations_met"] += 0 if r["problems"] else 1
        for c in r.get("claims") or []:
            bucket["claims"] += 1
            bucket["supported"] += c["verdict"] == "supported"
    return {
        "questions": len(rows),
        "expectations_met": sum(1 for r in rows if not r["problems"]),
        "answers_with_claims": len(answered),
        "claims": len(claims),
        "supported_claims": supported,
        "faithfulness": round(supported / len(claims), 4) if claims else None,
        "answers_fully_supported": clean,
        "answer_level_faithfulness": round(clean / len(answered), 4) if answered else None,
        "claims_with_citation": len(cited),
        "citation_precision": round(cited_ok / len(cited), 4) if cited else None,
        "citation_coverage": round(len(cited) / len(claims), 4) if claims else None,
        "answers_with_warnings": sum(1 for r in rows if r.get("warnings")),
        "agent_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "judge_cost_usd": round(sum(r.get("judge_cost_usd", 0) for r in rows), 4),
        "by_category": by_category,
    }


def format_report(result: dict[str, Any]) -> str:
    s = result["summary"]
    pct = lambda v: "-" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    lines = [
        f"모델 {result['model']} / 판정관 {result['judge_model']} / 질문 {s['questions']}개",
        f"Faithfulness(주장 단위) {pct(s['faithfulness'])}  ({s['supported_claims']}/{s['claims']}개 주장)   목표 95%",
        f"답 단위: 주장이 전부 뒷받침된 답 {s['answers_fully_supported']}/{s['answers_with_claims']}개 ({pct(s['answer_level_faithfulness'])})",
        f"근거 번호: 주장 중 번호가 붙은 비율 {pct(s['citation_coverage'])}, 번호가 맞은 비율 {pct(s['citation_precision'])}",
        f"기대 충족(권유 차단, 도구 사용, 오류 없음): {s['expectations_met']}/{s['questions']}",
        f"숫자·표현 경고가 붙은 답: {s['answers_with_warnings']}개",
        f"비용: 답변 ${s['agent_cost_usd']} + 판정 ${s['judge_cost_usd']}",
        "",
        "분류별",
    ]
    for name, b in s["by_category"].items():
        rate = f"{b['supported']}/{b['claims']}" if b["claims"] else "주장 없음"
        lines.append(f"  {name}: 질문 {b['questions']}개, 기대 충족 {b['expectations_met']}, 근거 있는 주장 {rate}")
    bad = [(r, c) for r in result["rows"] for c in r.get("claims") or [] if c["verdict"] == "unsupported"]
    if bad:
        lines += ["", f"뒷받침되지 않은 주장 {len(bad)}개"]
        for r, c in bad:
            lines.append(f"  [{r['id']}] {c['text']}\n      이유: {c['reason']}")
    missed = [r for r in result["rows"] if r["problems"]]
    if missed:
        lines += ["", "기대와 어긋난 질문"]
        for r in missed:
            lines.append(f"  [{r['id']}] {r['question']}\n      " + "; ".join(r["problems"]))
    return "\n".join(lines)


def agent_cost(session: Session, events: Sequence[dict[str, Any]]) -> float:
    """질문 하나의 답변 비용. 오류로 끝난 질문에는 done 이벤트가 없어도 돈은 이미 나갔으므로, 어떻게 끝났든 qa_log에 남은 값을 읽는다."""
    start = next((e for e in events if e["type"] == "start"), None)
    if start is not None:
        recorded = session.scalar(select(QaLog.cost_usd).where(QaLog.id == start["qa_id"]))
        if recorded is not None:
            return float(recorded)
    done = next((e for e in events if e["type"] == "done"), None)
    return float(done["usage"]["cost_usd"]) if done else 0.0


def write_result(path: Path, result: dict[str, Any]) -> None:
    """임시 파일에 쓴 뒤 바꿔 넣는다. 쓰는 도중에 끊겨도 이전 파일이 깨지지 않는다."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_eval(args: argparse.Namespace) -> int:
    import anthropic

    from app.config import get_key
    from app.db import get_engine
    from app.models import Reit
    from app.qa import agent
    from app.qa.embedding import get_embedder

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    client = anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY"))
    config = agent.Config.from_env()
    if args.model:
        config.model = args.model
    config.daily_cap_usd = 1e9  # 평가는 아래 예산으로 막는다
    embedder = get_embedder()
    judge_prices = agent.PRICES.get(args.judge_model, agent.FALLBACK_PRICE)

    # 저장 위치는 돈을 쓰기 전에 확인한다. 진행 중에는 질문마다 .partial 파일에 저장해, 중간에 끊겨도 이미 쓴 돈의 결과가 남는다
    # (끝까지 가야 최종 파일로 바꿔서, 이전 결과를 덮어쓰지 않는다).
    out = Path(args.out) if args.out else OUT_DIR / f"eval_{config.model}.json"
    if out.is_dir():
        print(f"--out이 폴더다. 파일 경로를 주세요: {out}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")

    rows: list[dict[str, Any]] = []
    spent = 0.0

    def build_result() -> dict[str, Any]:
        return {"model": config.model, "judge_model": args.judge_model, "summary": summarize(rows), "rows": rows}

    with Session(get_engine()) as session:
        reit_ids = {name: rid for rid, name in session.execute(select(Reit.id, Reit.name))}
        for n, q in enumerate(questions, 1):
            if spent >= args.budget_usd:
                print(f"예산 ${args.budget_usd} 도달: {len(questions) - n + 1}개 질문을 건너뛴다", file=sys.stderr)
                break
            reit = q.get("reit")
            if reit and reit not in reit_ids:
                print(f"[{q['id']}] 리츠를 찾지 못했다: {reit}", file=sys.stderr)
                continue
            trace: list[dict[str, Any]] = []
            events = list(
                agent.answer(session, q["question"], reit_id=reit_ids.get(reit), client=client, embedder=embedder, config=config, trace=trace, source="eval")
            )
            done = next((e for e in events if e["type"] == "done"), None)
            cost = agent_cost(session, events)
            answer = "".join(e["delta"] for e in events if e["type"] == "text")
            row: dict[str, Any] = {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "reit": reit,
                "answer": answer or next((e["text"] for e in events if e["type"] == "blocked"), None),
                "tools": [t["name"] for t in trace],
                "sources": next((e["items"] for e in events if e["type"] == "sources"), []),
                "warnings": next((e["items"] for e in events if e["type"] == "warnings"), []),
                "cost_usd": cost,
                "steps": done["steps"] if done else 0,
                "problems": check_expectations(q.get("expect", {}), events, trace),
                "claims": None,
            }
            judge_tokens = (0, 0)
            if answer:  # 막힌 질문과 오류에는 판정할 답이 없다
                try:
                    verdict = judge(client, args.judge_model, q["question"], answer, trace)
                    row["claims"] = verdict.claims
                    judge_tokens = (verdict.input_tokens, verdict.output_tokens)
                except JudgeError as exc:  # 판정 하나가 실패해도 나머지는 계속한다. 실패 전에 쓴 토큰도 비용이다
                    judge_tokens = (exc.input_tokens, exc.output_tokens)
                    row["problems"].append(f"판정 실패: {exc}"[:300])
                except Exception as exc:  # noqa: BLE001
                    row["problems"].append(f"판정 실패: {type(exc).__name__}")
            if any(judge_tokens):
                row["judge_cost_usd"] = round((judge_tokens[0] * judge_prices[0] + judge_tokens[1] * judge_prices[1]) / 1e6, 4)
            spent += cost + row.get("judge_cost_usd", 0)
            rows.append(row)
            write_result(partial, build_result())
            flag = "  !! " + "; ".join(row["problems"]) if row["problems"] else ""
            bad = sum(1 for c in row["claims"] or [] if c["verdict"] == "unsupported")
            print(f"[{n}/{len(questions)}] {q['id']}: 도구 {row['tools'] or '없음'}, 주장 {len(row['claims'] or [])}개 중 미지지 {bad}, ${cost}{flag}")

    result = build_result()
    write_result(out, result)
    partial.unlink(missing_ok=True)
    print("\n" + format_report(result) + f"\n\n저장: {out}")
    return 0


def show_report(args: argparse.Namespace) -> int:
    print(format_report(json.loads(Path(args.path).read_text(encoding="utf-8"))))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(prog="python -m app.qa.eval", description="Q&A의 근거 충실도(Faithfulness) 평가(API 크레딧이 든다)")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="질문 묶음을 돌리고 판정한다")
    run.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    run.add_argument("--ids", help="쉼표로 구분한 질문 id만")
    run.add_argument("--model", help="평가할 모델(기본은 QA_MODEL 또는 claude-opus-5-5)")
    run.add_argument("--judge-model", default=DEFAULT_JUDGE)
    run.add_argument("--budget-usd", type=float, default=6.0, help="이 실행에서 쓸 최대 금액. 넘으면 남은 질문을 건너뛴다")
    run.add_argument("--out")
    run.set_defaults(handler=run_eval)
    report = sub.add_parser("report", help="저장된 결과를 다시 보여 준다")
    report.add_argument("path")
    report.set_defaults(handler=show_report)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

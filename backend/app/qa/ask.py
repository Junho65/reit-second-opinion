"""터미널에서 Q&A를 한 번 해 본다. 화면과 같은 에이전트를 부르므로 API 크레딧이 든다.

  python -m app.qa.ask "롯데리츠 차환 후 배당은?" [--reit 롯데리츠] [--model claude-sonnet-5-5]
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session


def main(argv: Sequence[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(prog="python -m app.qa.ask", description="근거 Q&A를 터미널에서 한 번 해 본다(API 크레딧이 든다)")
    parser.add_argument("question")
    parser.add_argument("--reit", help="리츠 이름(화면에서 리츠를 고른 것과 같다)")
    parser.add_argument("--model", help="기본은 QA_MODEL 또는 claude-opus-5-5")
    args = parser.parse_args(argv)

    import anthropic

    from app.config import get_key
    from app.db import get_engine
    from app.models import Reit
    from app.qa import agent
    from app.qa.embedding import get_embedder

    config = agent.Config.from_env()
    if args.model:
        config.model = args.model
    client = anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY"))
    with Session(get_engine()) as session:
        reit_id = None
        if args.reit:
            reit_id = session.scalar(select(Reit.id).where(Reit.name == args.reit))
            if reit_id is None:
                print(f"리츠를 찾지 못했다: {args.reit}", file=sys.stderr)
                return 2
        for event in agent.answer(session, args.question, reit_id=reit_id, client=client, embedder=get_embedder(), config=config):
            kind = event["type"]
            if kind == "tool":
                print(f"[도구] {event['label']} {event['input']}")
            elif kind == "tool_result":
                print(f"       -> {'ok' if event['ok'] else '실패'}: {event['summary']}")
            elif kind == "text":
                print(event["delta"], end="")
            elif kind == "sources":
                print("\n\n근거:")
                for item in event["items"]:
                    where = f" | {item['section']}" if item.get("section") else ""
                    print(f"  [{item['id']}] {item['title']}{where}\n       {item['quote'][:140]}")
            elif kind == "warnings":
                print("\n경고:")
                for item in event["items"]:
                    print(f"  - {item}")
            elif kind == "blocked":
                print(event["text"])
            elif kind == "notice":
                print(f"\n({event['text']})")
            elif kind == "done":
                usage = event["usage"]
                print(f"\n[{event['steps']}단계, 입력 {usage['input_tokens']:,} 출력 {usage['output_tokens']:,} 토큰, ${usage['cost_usd']}]")
            elif kind == "error":
                print(f"오류: {event['message']}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""근거 Q&A 명령.

  python -m app.qa index [--reit 이름] [--kinds k1,k2] [--limit N] [--rebuild] [--dry-run]   공시를 받아 잘라 벡터와 함께 chunk에 넣는다
  python -m app.qa search "질문" [--reit 이름] [--kinds k1,k2] [-k 6] [--mode hybrid|dense|keyword]   chunk에서 문단을 찾아 보여 준다

임베딩 모델은 `python -m app.qa.embedding download`로 먼저 받는다(QA_EMBEDDER=hash면 모델 없이 시험용 벡터를 쓴다).
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(prog="python -m app.qa", description="근거 Q&A: 공시 색인과 검색")
    sub = parser.add_subparsers(dest="command", required=True)

    from app.qa import corpus, retrieval  # 인자 정의만 가져온다. 모델은 쓸 때 연다

    index = sub.add_parser("index", help="공시를 받아 잘라 벡터와 함께 chunk에 넣는다")
    corpus.add_arguments(index)
    index.set_defaults(handler=corpus.run)

    search = sub.add_parser("search", help="질문과 가까운 문단을 찾아 보여 준다")
    retrieval.add_arguments(search)
    search.set_defaults(handler=retrieval.run)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

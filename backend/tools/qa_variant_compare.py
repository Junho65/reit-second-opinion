"""모델 변형(int8 대 fp32 등)이 검색 순위까지 같은지 본다. 벡터 코사인만으로는 순위가 바뀌는지 알 수 없어서 질문 단위로 비교한다.

DB에 이미 들어 있는 int8 벡터를 그대로 쓰고, 비교할 변형으로는 같은 문단을 처음부터 다시 벡터로 만든다(메모리에서만, DB는 바꾸지 않는다).
짧은 공시(자금차입, 취득, 배당 결정 등)의 문단만 비교한다. 사업·반기보고서까지 fp32로 만들면 수십 분이 걸린다.
질문은 tools/qa_retrieval_bench.py와 같은 것에서 정답이 짧은 공시에 있는 것만 쓴다. 벡터 길만 비교한다(낱말 길은 모델과 무관하다).

실행: cd backend && PYTHONUTF8=1 PYTHONPATH=. .venv/Scripts/python tools/qa_variant_compare.py --variant fp32 [--max-chunks 1500]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_retrieval_bench as bench  # noqa: E402

from app.db import get_engine  # noqa: E402
from app.models import Chunk, Disclosure, Reit  # noqa: E402
from app.qa.chunking import embedding_text  # noqa: E402
from app.qa.embedding import OnnxBgeM3  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="fp32")
    parser.add_argument("--base", default="int8", help="DB에 들어 있는 벡터의 변형")
    parser.add_argument("--max-chunks", type=int, default=1500)
    args = parser.parse_args()
    base, other = OnnxBgeM3(variant=args.base), OnnxBgeM3(variant=args.variant)
    with Session(get_engine()) as session:
        rows = session.execute(
            select(Chunk.id, Chunk.text, Chunk.section, Chunk.embedding, Disclosure.rcept_no, Disclosure.report_name, Reit.name)
            .join(Disclosure, Disclosure.id == Chunk.disclosure_id)
            .join(Reit, Reit.id == Chunk.reit_id)
            .where(Chunk.embedding_model == base.model_name, Disclosure.kind.not_in(("annual", "semiannual")))
            .order_by(Chunk.id)
            .limit(args.max_chunks)
        ).all()
        rcepts = {r.rcept_no for r in rows}
        questions = [q for q in bench.build_questions(session) if q.gold and q.gold <= rcepts and q.category != "보고서 목차"]
    print(f"문단 {len(rows)}개, 질문 {len(questions)}개 ({base.model_name} 대 {other.model_name})")

    stored = np.array([np.asarray(r.embedding, dtype=np.float32) for r in rows])
    texts = [embedding_text(f"{r.name} {r.report_name}", r.section, r.text) for r in rows]
    start = time.time()
    fresh = np.array(other.embed(texts), dtype=np.float32)
    print(f"{other.model_name}로 문단 벡터 {len(texts)}개 {time.time() - start:.0f}초")
    again = (stored[:64] * np.array(base.embed(texts[:64]), dtype=np.float32)).sum(1)
    print(f"참고: 같은 {base.model_name}로 다시 만든 같은 문단끼리의 코사인(배치 구성이 달라서 생기는 잡음) 평균 {again.mean():.4f}, 최소 {again.min():.4f}")
    cross = (stored * fresh).sum(1)
    print(f"같은 문단의 코사인({base.model_name} 저장값 대 {other.model_name}): 평균 {cross.mean():.4f}, 최소 {cross.min():.4f}, 5% {np.percentile(cross, 5):.4f}")

    ids = np.array([r.rcept_no for r in rows])
    sections = [r.section for r in rows]
    stats = {args.base: [0, 0, 0], args.variant: [0, 0, 0]}
    overlaps = []
    for q in questions:
        tops = {}
        for name, model, matrix in ((args.base, base, stored), (args.variant, other, fresh)):
            vector = np.array(model.embed([q.text])[0], dtype=np.float32)
            order = np.argsort(-(matrix @ vector))[:6]
            tops[name] = order
            for i, k in enumerate((1, 3, 6)):
                stats[name][i] += any(q.is_hit(ids[j], sections[j]) for j in order[:k])
        overlaps.append(len(set(tops[args.base][:3]) & set(tops[args.variant][:3])) / 3)
    n = len(questions)
    for name, (a, b, c) in stats.items():
        print(f"{name:6s} 벡터 길만: hit@1 {a / n:.1%}  hit@3 {b / n:.1%}  hit@6 {c / n:.1%}")
    print(f"질문별 상위 3개 겹침 평균 {statistics.mean(overlaps):.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

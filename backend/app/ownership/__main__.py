"""지분 그래프 명령.

  python -m app.ownership collect [--reit 이름 ...]   OpenDART 최대주주, 타법인 출자 현황을 받아 Postgres에 쌓는다
  python -m app.ownership curated                    data/*.json(사람이 공시에서 확인해 적은 구조)을 Postgres에 넣는다
  python -m app.ownership verify                     data/*.json의 근거 줄이 공시 원문에 있는지 다시 대조한다(네트워크)
  python -m app.ownership load                       Postgres의 점과 연결에 차입을 붙여 Neo4j로 옮기고, 실질 지분을 두 방식으로 맞춰 본다
  python -m app.ownership show 리츠이름               Neo4j에서 읽은 실질 지분을 출력한다
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Reit
from app.ownership import curated, dart
from app.ownership.build import build_graph
from app.ownership.graph import effective_shares, neighborhood
from app.ownership.names import reit_key
from app.ownership.store import GraphUnavailable, Neo4jStore, connect

TOLERANCE = 1e-9


def _won_eok(value: int | None) -> str:
    return "-" if value is None else f"{value / 1e8:,.0f}억"


def cmd_collect(args: argparse.Namespace) -> int:
    from app.db import make_engine

    with Session(make_engine()) as session, session.begin():
        results = dart.collect(session, reit_names=args.reit or None)
    failed = 0
    for r in results:
        if r.error:
            failed += 1
            print(f"{r.reit}: 실패 - {r.error}")
        else:
            print(f"{r.reit}: 주주 {r.holders}, 출자처 {r.investees}, 빠진 연결 {r.removed}, 건너뛴 행 {r.skipped}")
    return 1 if failed else 0


def cmd_curated(args: argparse.Namespace) -> int:
    from app.db import make_engine

    with Session(make_engine()) as session, session.begin():
        for r in curated.load_all(session):
            print(f"{r.reit}: 점 {r.entities}, 연결 {r.edges}, 빠진 연결 {r.removed}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    bad = 0
    for path in curated.data_files():
        problems = curated.verify_file(path)
        print(f"{path.name}: {'근거 줄이 모두 원문에 있다' if not problems else f'{len(problems)}건 불일치'}")
        for problem in problems:
            print("  -", problem)
        bad += len(problems)
    return 1 if bad else 0


def cmd_load(args: argparse.Namespace) -> int:
    from app.db import make_engine

    with Session(make_engine()) as session:
        built = build_graph(session)
        roots = session.scalars(select(Reit).where(Reit.corp_code.is_not(None))).all()
    store = Neo4jStore(connect())
    try:
        store.replace_all(built.nodes, built.edges)
        print(f"Neo4j에 점 {len(built.nodes)}, 연결 {len(built.edges)}을 옮겼다")
        mismatched = 0
        for reit in roots:
            key = reit_key(reit.corp_code)
            expected = effective_shares(built.edges, key)
            got = store.neighborhood(key)
            if got is None:
                continue
            for node, share in expected.items():
                if abs(got.effective.get(node, 0.0) - share) > TOLERANCE:
                    mismatched += 1
                    print(f"불일치: {reit.name} → {node}: 계산 {share:.6f}, Cypher {got.effective.get(node)}")
        print("실질 지분: Python 계산과 Cypher 질의가 모든 리츠에서 일치한다" if not mismatched else f"실질 지분 불일치 {mismatched}건")
        for line in built.unmapped:
            print("붙지 못한 차입:", line)
        if built.without_structure:
            print(f"구조를 적지 않은 리츠의 look-through 차입 {built.without_structure}건은 붙일 점이 없어 그래프에 나오지 않는다")
        return 1 if mismatched else 0
    finally:
        store.close()


def cmd_show(args: argparse.Namespace) -> int:
    from app.db import make_engine

    with Session(make_engine()) as session:
        reit = session.scalar(select(Reit).where(Reit.name == args.reit))
    if reit is None or not reit.corp_code:
        print(f"리츠 {args.reit}을(를) 찾지 못했다")
        return 1
    store = Neo4jStore(connect())
    try:
        graph = store.neighborhood(reit_key(reit.corp_code))
    finally:
        store.close()
    if graph is None:
        print("Neo4j에 이 리츠가 없다. python -m app.ownership load를 먼저 돌려 달라")
        return 1
    names = {n.key: n for n in graph.nodes}
    for key, share in sorted(graph.effective.items(), key=lambda kv: (-kv[1], kv[0])):
        node = names[key]
        debt = f"  차입 {_won_eok(node.borrowings_krw)}(1년 내 {_won_eok(node.borrowings_due_1y_krw)})" if node.borrowings_krw is not None else ""
        print(f"{share * 100:7.2f}%  {node.kind:10} {node.label or node.name}{debt}")
    holders = [e for e in graph.edges if e.owned == graph.root]
    for e in sorted(holders, key=lambda e: -e.share):
        print(f"주주 {e.share * 100:6.2f}%  {names[e.owner].name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ownership", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--reit", action="append", help="이 리츠만(여러 번 쓸 수 있다)")
    p.set_defaults(func=cmd_collect)
    sub.add_parser("curated").set_defaults(func=cmd_curated)
    sub.add_parser("verify").set_defaults(func=cmd_verify)
    sub.add_parser("load").set_defaults(func=cmd_load)
    p = sub.add_parser("show")
    p.add_argument("reit")
    p.set_defaults(func=cmd_show)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except GraphUnavailable as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

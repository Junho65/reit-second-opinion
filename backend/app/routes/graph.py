"""GET /graph: 리츠의 지분 구조(주주 -> 리츠 -> 자리츠 -> 펀드 -> 자산)와 점마다의 실질 지분, 차입.

그래프는 Neo4j에서 읽는다(python -m app.ownership load가 Postgres에서 옮겨 둔다). 계산하거나 공시를 새로 받지 않는다.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import OwnershipEdge, OwnershipEntity, Reit
from app.ownership.graph import Neighborhood
from app.ownership.names import dart_url, reit_key
from app.ownership.store import GraphUnavailable, Neo4jStore

router = APIRouter(prefix="/graph", tags=["graph"])


@lru_cache(maxsize=1)
def _store() -> Neo4jStore:
    return Neo4jStore.from_env()


def get_store() -> Neo4jStore:
    """FastAPI 의존성. 드라이버는 연결 풀을 품고 있어 한 번 만들어 쓴다. 테스트는 이 자리에 가짜를 넣는다."""
    return _store()


def coarse_share(value: float | None) -> tuple[float | None, str | None]:
    """지분율을 정수 %(소수 둘째 자리 비율)로 반올림해 내보낸다. 정밀한 값은 공시 원문 링크로 확인한다.

    0%와 100% 사이의 끝값은 반올림이 뜻을 바꾼다(0.3%가 0%, 99.98%가 100%). 그래서 0 초과 1% 미만은 0으로 두고 "below"를,
    99% 초과 100% 미만은 0.99로 두고 "above"를 함께 돌려준다. 화면은 이것을 "1% 미만", "99% 초과"로 쓴다.
    """
    if value is None:
        return None, None
    if 0 < value < 0.01:
        return 0.0, "below"
    if 0.99 < value < 1:
        return 0.99, "above"
    return round(value, 2), None


class GraphNode(BaseModel):
    key: str
    name: str
    label: str
    kind: str  # reit, holder, subsidiary, fund, company, asset
    role: str  # root(기준 리츠), holder(위쪽 주주), investee(아래쪽 출자처)
    effective_share: float | None  # 기준 리츠가 이 점에서 가진 실질 지분을 정수 %로 반올림한 비율(0.51 = 51%). 주주는 null
    effective_share_bound: str | None  # below(1% 미만), above(99% 초과), 그 밖에는 null(coarse_share)
    total_assets_krw: int | None
    liabilities_krw: int | None
    financials_as_of: str | None
    borrowings_krw: int | None  # debt 표의 현재 차입 중 이 점에 배정된 것
    borrowings_due_1y_krw: int | None  # 그중 1년 안에 만기인 것
    source_url: str | None
    note: str | None


class GraphEdge(BaseModel):
    owner: str
    owned: str
    share: float  # 정수 %로 반올림한 비율(coarse_share)
    share_bound: str | None
    basis: str  # shares(주식 수), units(펀드 전체 좌수), asset(자산 전체)
    as_of: str | None
    origin: str  # dart(OpenDART 표), curated(사람이 공시 원문에서 확인)
    source_url: str | None
    evidence: list[str]
    note: str | None


class Graph(BaseModel):
    reit_id: int
    reit: str
    root: str
    depth: int  # 기준 리츠 아래 가장 긴 소유 사슬의 단계 수
    curated: bool  # 펀드 아래까지 사람이 확인해 적은 구조가 있는가
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    notes: list[str]


class GraphSummary(BaseModel):
    reit_id: int
    reit: str
    holders: int
    investees: int
    curated: bool


def _depth(graph: Neighborhood) -> int:
    below = {e.owner: [] for e in graph.edges if e.owner in graph.effective}
    for e in graph.edges:
        if e.owner in graph.effective:
            below[e.owner].append(e.owned)
    memo: dict[str, int] = {}

    def walk(key: str) -> int:
        if key not in memo:
            memo[key] = 1 + max((walk(c) for c in below.get(key, ())), default=-1)
        return memo[key]

    return walk(graph.root)


def to_response(reit: Reit, graph: Neighborhood) -> dict[str, Any]:
    nodes = []
    for node in graph.nodes:
        in_below = node.key in graph.effective
        nodes.append(
            GraphNode(
                key=node.key,
                name=node.name,
                label=node.label or node.name,
                kind=node.kind,
                role="root" if node.key == graph.root else "investee" if in_below else "holder",
                effective_share=coarse_share(graph.effective.get(node.key))[0],
                effective_share_bound=coarse_share(graph.effective.get(node.key))[1],
                total_assets_krw=node.total_assets_krw,
                liabilities_krw=node.liabilities_krw,
                financials_as_of=node.financials_as_of,
                borrowings_krw=node.borrowings_krw,
                borrowings_due_1y_krw=node.borrowings_due_1y_krw,
                source_url=dart_url(node.rcept_no),
                note=node.note,
            )
        )
    edges = [
        GraphEdge(
            owner=e.owner,
            owned=e.owned,
            share=coarse_share(e.share)[0],
            share_bound=coarse_share(e.share)[1],
            basis=e.basis,
            as_of=e.as_of,
            origin=e.origin,
            source_url=dart_url(e.rcept_no),
            evidence=e.evidence.split("\n") if e.evidence else [],
            note=e.note,
        )
        for e in graph.edges
    ]
    curated = any(e.origin == "curated" for e in graph.edges if e.owner in graph.effective)
    notes = []
    if any(e.basis == "units" for e in graph.edges):
        notes.append("펀드의 지분율은 사업보고서와 같이 펀드 전체 좌수 기준이다. 제1종, 제3종처럼 종류가 다른 좌수는 권리가 달라 경제적 지분과 다를 수 있다.")
    if not curated:
        notes.append("OpenDART 최대주주, 타법인 출자 현황으로 만든 구조라 리츠 바로 아래 한 단계까지만 있다. 펀드 아래는 아직 공시 원문으로 확인하지 않았다.")
    return Graph(
        reit_id=reit.id, reit=reit.name, root=graph.root, depth=_depth(graph), curated=curated, nodes=nodes, edges=edges, notes=notes
    ).model_dump()


@router.get("", response_model=list[GraphSummary])
def list_graphs(session: Session = Depends(get_session)) -> list[dict[str, Any]]:
    """그래프를 볼 수 있는 리츠. Postgres만 읽으므로 Neo4j가 꺼져 있어도 답한다."""
    roots = {e.id: e for e in session.scalars(select(OwnershipEntity).where(OwnershipEntity.reit_id.is_not(None)))}
    reits = {r.id: r for r in session.scalars(select(Reit).where(Reit.id.in_([e.reit_id for e in roots.values()])))}
    holders: dict[int, int] = {}
    investees: dict[int, int] = {}
    curated: set[int] = set()
    for edge in session.scalars(select(OwnershipEdge)):
        if edge.owned_id in roots:
            holders[edge.owned_id] = holders.get(edge.owned_id, 0) + 1
        if edge.owner_id in roots:
            investees[edge.owner_id] = investees.get(edge.owner_id, 0) + 1
            if edge.origin == "curated":
                curated.add(edge.owner_id)
    return [
        {"reit_id": e.reit_id, "reit": reits[e.reit_id].name, "holders": holders.get(e.id, 0), "investees": investees.get(e.id, 0), "curated": e.id in curated}
        for e in sorted(roots.values(), key=lambda e: reits[e.reit_id].name)
    ]


@router.get("/{reit_id}", response_model=Graph)
def get_graph(reit_id: int, session: Session = Depends(get_session), store: Neo4jStore = Depends(get_store)) -> dict[str, Any]:
    reit = session.get(Reit, reit_id)
    if reit is None or not reit.corp_code:
        raise HTTPException(status_code=404, detail="리츠를 찾지 못했다")
    try:
        graph = store.neighborhood(reit_key(reit.corp_code))
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if graph is None:
        raise HTTPException(status_code=404, detail="이 리츠의 지분 구조가 그래프에 아직 없다")
    return to_response(reit, graph)

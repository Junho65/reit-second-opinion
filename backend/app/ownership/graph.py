"""지분 그래프의 자료 구조와 실질 지분 계산. 외부 서비스에 기대지 않는 순수 계산이라 Neo4j 질의(store.py)의 기준값으로도 쓴다.

실질 지분 = 기준 점에서 그 점까지 가는 모든 경로에 대해 경로 위 지분율을 곱한 값을 더한 것이다.
예: 이지스레지던스리츠의 펀드 151호 = 46.25% + 41.18% x 10.35% (166호를 거치는 경로) = 약 50.5%.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

MAX_DEPTH = 8  # 리츠 -> 자리츠 -> 펀드 -> 펀드 -> 해외 법인 -> 자산을 넉넉히 덮는 깊이. Neo4j 질의의 경로 길이 상한과 같다
MAX_UP = 3  # 주주 -> 리츠 위쪽으로 보여 줄 깊이


class CycleError(ValueError):
    """지분이 돌고 도는 구조. 경로 곱의 합이 정해지지 않으므로 그래프에 넣지 않는다."""


@dataclass(frozen=True)
class Node:
    key: str
    name: str
    kind: str  # reit, holder, subsidiary, fund, company, asset
    label: str | None = None
    reit_id: int | None = None
    total_assets_krw: int | None = None  # 공시 요약재무정보
    liabilities_krw: int | None = None
    financials_as_of: str | None = None
    borrowings_krw: int | None = None  # debt 표의 현재 차입 중 이 점에 배정된 것의 합. 배정된 차입이 없으면 None
    borrowings_due_1y_krw: int | None = None  # 그중 1년 안에 만기가 오는 것
    rcept_no: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class Edge:
    owner: str
    owned: str
    share: float  # 0.4625 = 46.25%
    basis: str  # shares, units, asset
    as_of: str | None = None
    origin: str = "dart"
    rcept_no: str | None = None
    evidence: str | None = None
    note: str | None = None


@dataclass
class Neighborhood:
    """기준 점(root) 아래의 소유 구조와 그 위의 주주. effective는 기준 점 아래 모든 점의 실질 지분이다(기준 점 자신은 1.0)."""

    root: str
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    effective: dict[str, float] = field(default_factory=dict)


def _children(edges: Iterable[Edge]) -> dict[str, list[Edge]]:
    out: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        out[edge.owner].append(edge)
    return out


def _topological(edges: Sequence[Edge]) -> list[str]:
    """위상 순서(소유하는 쪽이 먼저). 순환이 있으면 CycleError."""
    indegree: dict[str, int] = defaultdict(int)
    nodes: set[str] = set()
    for edge in edges:
        nodes.update((edge.owner, edge.owned))
        indegree[edge.owned] += 1
    children = _children(edges)
    queue = deque(sorted(n for n in nodes if indegree[n] == 0))
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for edge in children.get(node, ()):
            indegree[edge.owned] -= 1
            if indegree[edge.owned] == 0:
                queue.append(edge.owned)
    if len(order) != len(nodes):
        stuck = sorted(n for n in nodes if indegree[n] > 0)
        raise CycleError("지분 관계에 순환이 있다: " + ", ".join(stuck))
    return order


def assert_acyclic(edges: Sequence[Edge]) -> None:
    _topological(edges)


def longest_path(edges: Sequence[Edge]) -> int:
    """가장 긴 소유 사슬의 연결 수. Neo4j 질의가 MAX_DEPTH까지만 따라가므로 적재할 때 이 값을 확인한다."""
    depth: dict[str, int] = defaultdict(int)
    children = _children(edges)
    for node in _topological(edges):
        for edge in children.get(node, ()):
            depth[edge.owned] = max(depth[edge.owned], depth[node] + 1)
    return max(depth.values(), default=0)


def effective_shares(edges: Sequence[Edge], root: str) -> dict[str, float]:
    """root 아래 모든 점의 실질 지분(경로별 지분율 곱의 합). root 자신은 1.0, root에서 닿지 않는 점은 넣지 않는다.

    경로를 하나씩 세는 대신 위상 순서로 지분을 흘려 보낸다: 점의 실질 지분 = sum(소유자의 실질 지분 x 소유자가 가진 비율).
    """
    children = _children(edges)
    reachable = {root}
    stack = [root]
    while stack:
        for edge in children.get(stack.pop(), ()):
            if edge.owned not in reachable:
                reachable.add(edge.owned)
                stack.append(edge.owned)
    below = [e for e in edges if e.owner in reachable]
    share = {root: 1.0}
    below_children = _children(below)
    for node in _topological(below):
        for edge in below_children.get(node, ()):
            share[edge.owned] = share.get(edge.owned, 0.0) + share.get(node, 0.0) * edge.share
    return share


def neighborhood(nodes: Iterable[Node], edges: Sequence[Edge], root: str, *, up: int = MAX_UP) -> Neighborhood | None:
    """root 아래의 점과 연결, 위(up단계)의 주주를 모은다. Neo4j 질의와 같은 결과를 내는 기준 구현."""
    by_key = {node.key: node for node in nodes}
    if root not in by_key:
        return None
    effective = effective_shares(edges, root)
    below = set(effective)
    result_edges = [e for e in edges if e.owner in below]

    parents: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        parents[edge.owned].append(edge)
    above: set[str] = set()
    frontier = {root}
    for _ in range(up):
        nxt: set[str] = set()
        for key in frontier:
            for edge in parents.get(key, ()):
                if edge not in result_edges:
                    result_edges.append(edge)
                nxt.add(edge.owner)
        above |= nxt
        frontier = nxt

    return Neighborhood(
        root=root,
        nodes=[by_key[k] for k in sorted(below | above) if k in by_key],
        edges=result_edges,
        effective=effective,
    )

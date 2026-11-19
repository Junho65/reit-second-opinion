"""Neo4j 저장소: (:Entity)-[:OWNS {share}]->(:Entity). Postgres에서 만든 점과 연결을 통째로 옮기고(replace_all), 한 리츠 주변을 읽는다(neighborhood).

실질 지분은 Cypher가 경로마다 지분율을 곱해 더한다(graph.effective_shares와 같은 값이어야 하고, 적재할 때 서로 맞춰 본다).
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, fields
from typing import TYPE_CHECKING, Any, Sequence

from app.config import get_key
from app.ownership.graph import MAX_DEPTH, MAX_UP, Edge, Neighborhood, Node

if TYPE_CHECKING:  # neo4j 드라이버는 가져오는 순간 numpy, pandas가 있으면 함께 읽는다. API가 뜰 때는 읽지 않고 연결할 때 읽는다.
    from neo4j import Driver

DEFAULT_URI = "bolt://localhost:7687"  # docker-compose가 호스트에 여는 포트. 컨테이너 안에서는 NEO4J_URI=bolt://neo4j:7687
DEFAULT_USER = "neo4j"
DEFAULT_PASSWORD = "reit_dev_password"  # docker-compose.yml의 기본값과 같다

_LABEL = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_NODE_FIELDS = [f.name for f in fields(Node)]
_EDGE_FIELDS = [f.name for f in fields(Edge) if f.name not in ("owner", "owned")]


class GraphUnavailable(RuntimeError):
    """Neo4j에 연결하지 못했거나 인증이 틀렸다."""


def _setting(name: str, default: str) -> str:
    try:
        return os.environ.get(name) or get_key(name)
    except Exception:
        return default


def _errors():
    from neo4j.exceptions import Neo4jError, ServiceUnavailable

    return Neo4jError, ServiceUnavailable


def _unresolvable(exc: Exception) -> bool:
    """주소의 이름을 찾지 못할 때(neo4j 컨테이너가 없거나 내려갔을 때) 드라이버는 ServiceUnavailable이 아니라 ValueError를 낸다."""
    return isinstance(exc, ValueError) and str(exc).startswith("Cannot resolve address")


def connect() -> "Driver":
    from neo4j import GraphDatabase

    return GraphDatabase.driver(
        _setting("NEO4J_URI", DEFAULT_URI),
        auth=(_setting("NEO4J_USER", DEFAULT_USER), _setting("NEO4J_PASSWORD", DEFAULT_PASSWORD)),
    )


class Neo4jStore:
    """label은 점에 붙이는 이름이다. 테스트는 다른 이름을 써서 개발용 그래프를 건드리지 않는다."""

    def __init__(self, driver: "Driver", label: str = "Entity"):
        if not _LABEL.match(label):
            raise ValueError(f"잘못된 레이블: {label!r}")
        self.driver = driver
        self.label = label

    @classmethod
    def from_env(cls) -> "Neo4jStore":
        return cls(connect())

    def close(self) -> None:
        self.driver.close()

    def _read(self, work):
        Neo4jError, ServiceUnavailable = _errors()
        try:
            with self.driver.session() as session:
                return session.execute_read(work)
        except (ServiceUnavailable, OSError) as exc:
            raise GraphUnavailable("그래프 데이터베이스(Neo4j)에 연결하지 못했다") from exc
        except Neo4jError as exc:
            if exc.code and "Security" in exc.code:
                raise GraphUnavailable("그래프 데이터베이스(Neo4j) 인증에 실패했다") from exc
            raise
        except ValueError as exc:
            if _unresolvable(exc):
                raise GraphUnavailable("그래프 데이터베이스(Neo4j)에 연결하지 못했다") from exc
            raise

    def ping(self) -> None:
        try:
            self.driver.verify_connectivity()
        except Exception as exc:
            raise GraphUnavailable("그래프 데이터베이스(Neo4j)에 연결하지 못했다") from exc

    # --- 쓰기 -----------------------------------------------------------------------------------------------

    def replace_all(self, nodes: Sequence[Node], edges: Sequence[Edge]) -> None:
        """이 레이블의 점과 연결을 모두 지우고 다시 만든다. 한 트랜잭션이라 도중에 실패하면 이전 그래프가 남는다."""
        label = self.label
        node_rows = [_props(asdict(n), _NODE_FIELDS) for n in nodes]
        edge_rows = [{"owner": e.owner, "owned": e.owned, **_props(asdict(e), _EDGE_FIELDS)} for e in edges]

        def work(tx):
            tx.run(f"MATCH (n:{label}) DETACH DELETE n").consume()
            tx.run(f"UNWIND $rows AS row CREATE (n:{label}) SET n = row", rows=node_rows).consume()
            tx.run(
                f"UNWIND $rows AS row "
                f"MATCH (a:{label} {{key: row.owner}}), (b:{label} {{key: row.owned}}) "
                f"CREATE (a)-[o:OWNS]->(b) SET o = row {{.share, .basis, .as_of, .origin, .rcept_no, .evidence, .note}}",
                rows=edge_rows,
            ).consume()

        _, ServiceUnavailable = _errors()
        try:
            with self.driver.session() as session:
                session.run(f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS FOR (n:{label}) REQUIRE n.key IS UNIQUE").consume()
                session.execute_write(work)
        except (ServiceUnavailable, OSError) as exc:
            raise GraphUnavailable("그래프 데이터베이스(Neo4j)에 연결하지 못했다") from exc
        except ValueError as exc:
            if _unresolvable(exc):
                raise GraphUnavailable("그래프 데이터베이스(Neo4j)에 연결하지 못했다") from exc
            raise

    # --- 읽기 -----------------------------------------------------------------------------------------------

    def has(self, key: str) -> bool:
        def work(tx):
            return tx.run(f"MATCH (n:{self.label} {{key: $key}}) RETURN count(n) AS c", key=key).single()["c"] > 0

        return bool(self._read(work))

    def neighborhood(self, key: str, *, up: int = MAX_UP) -> Neighborhood | None:
        label = self.label

        def work(tx):
            if tx.run(f"MATCH (n:{label} {{key: $key}}) RETURN n LIMIT 1", key=key).single() is None:
                return None
            # 경로마다 지분율을 곱해 같은 점에 닿는 경로끼리 더한다.
            effective = {key: 1.0}
            for record in tx.run(
                f"MATCH p = (:{label} {{key: $key}})-[:OWNS*1..{MAX_DEPTH}]->(x:{label}) "
                f"WITH x, reduce(s = 1.0, rel IN relationships(p) | s * rel.share) AS product "
                f"RETURN x.key AS key, sum(product) AS share",
                key=key,
            ):
                effective[record["key"]] = record["share"]
            below_edges = _edges(
                tx.run(
                    f"MATCH p = (:{label} {{key: $key}})-[:OWNS*1..{MAX_DEPTH}]->(:{label}) "
                    f"UNWIND relationships(p) AS rel "
                    f"RETURN DISTINCT startNode(rel).key AS owner, endNode(rel).key AS owned, properties(rel) AS props",
                    key=key,
                )
            )
            above_edges = _edges(
                tx.run(
                    f"MATCH p = (:{label})-[:OWNS*1..{up}]->(:{label} {{key: $key}}) "
                    f"UNWIND relationships(p) AS rel "
                    f"RETURN DISTINCT startNode(rel).key AS owner, endNode(rel).key AS owned, properties(rel) AS props",
                    key=key,
                )
            )
            edges = list(below_edges)
            seen = {(e.owner, e.owned) for e in edges}
            edges += [e for e in above_edges if (e.owner, e.owned) not in seen]
            keys = {key} | {e.owner for e in edges} | {e.owned for e in edges}
            nodes = [
                _node(record["props"])
                for record in tx.run(f"MATCH (n:{label}) WHERE n.key IN $keys RETURN properties(n) AS props ORDER BY n.key", keys=sorted(keys))
            ]
            return Neighborhood(root=key, nodes=nodes, edges=edges, effective=effective)

        return self._read(work)


def _props(values: dict[str, Any], names: Sequence[str]) -> dict[str, Any]:
    return {name: values[name] for name in names if values.get(name) is not None}


def _node(props: dict[str, Any]) -> Node:
    return Node(**{name: props.get(name) for name in _NODE_FIELDS})


def _edges(records) -> list[Edge]:
    out = []
    for record in records:
        props = record["props"]
        out.append(Edge(owner=record["owner"], owned=record["owned"], **{name: props.get(name) for name in _EDGE_FIELDS}))
    return sorted(out, key=lambda e: (e.owner, e.owned))

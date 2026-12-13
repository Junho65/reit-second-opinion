"""Neo4j에 실제로 올려 Cypher 질의가 graph.py의 계산과 같은 값을 내는지 확인한다.

개발용 Neo4j(docker compose up -d neo4j)가 떠 있어야 한다. 없으면 건너뛰고, Neo4j가 반드시 있어야 하는 환경에서는 REQUIRE_NEO4J=1로 연결 실패를 오류로 만든다.
테스트는 다른 레이블(EntityTest)로 올려서 개발용 그래프(Entity)를 지우지 않는다.
"""
import os

import pytest
from neo4j import GraphDatabase

from app.ownership.graph import Edge, Node, effective_shares, neighborhood
from app.ownership.store import GraphUnavailable, Neo4jStore, connect
from test_ownership_graph import IGIS, edge

LABEL = "EntityTest"


def nodes_with_facts():
    keys = sorted({k for e in IGIS for k in (e.owner, e.owned)})
    nodes = []
    for key in keys:
        extra = {}
        if key == "F151":
            extra = dict(total_assets_krw=1_800_555_990_000, liabilities_krw=832_472_804_000, borrowings_krw=389_700_000_000, borrowings_due_1y_krw=0, note="메모")
        nodes.append(Node(key=key, name=f"이름 {key}", kind="fund", label=key.lower(), **extra))
    return nodes


@pytest.fixture
def store():
    try:
        driver = connect()
        found = Neo4jStore(driver, label=LABEL)
        found.ping()
    except GraphUnavailable as exc:
        if os.environ.get("REQUIRE_NEO4J"):
            raise
        pytest.skip(f"Neo4j에 연결할 수 없음({exc})")
    yield found
    with driver.session() as session:
        session.run(f"MATCH (n:{LABEL}) DETACH DELETE n").consume()
    driver.close()


def count(store, label):
    with store.driver.session() as session:
        return session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]


def test_cypher_path_sums_equal_the_python_calculation(store):
    nodes = nodes_with_facts()
    store.replace_all(nodes, IGIS)
    for root in ["R", "F166", "F411", "SUB"]:
        got = store.neighborhood(root)
        expected = effective_shares(IGIS, root)
        assert set(got.effective) == set(expected)
        for key, share in expected.items():
            assert got.effective[key] == pytest.approx(share, abs=1e-12), (root, key)
    assert store.neighborhood("R").effective["F151"] == pytest.approx(0.4625 + 0.4118 * 0.1035)


def test_the_same_nodes_edges_and_properties_come_back(store):
    nodes = nodes_with_facts()
    store.replace_all(nodes, IGIS)
    got = store.neighborhood("R")
    reference = neighborhood(nodes, IGIS, "R")

    def edge_set(graph):
        return {(e.owner, e.owned, round(e.share, 9), e.basis) for e in graph.edges}

    assert edge_set(got) == edge_set(reference)
    assert {n.key for n in got.nodes} == {n.key for n in reference.nodes}
    f151 = next(n for n in got.nodes if n.key == "F151")
    assert (f151.total_assets_krw, f151.liabilities_krw, f151.borrowings_krw, f151.borrowings_due_1y_krw, f151.note) == (
        1_800_555_990_000, 832_472_804_000, 389_700_000_000, 0, "메모",
    )
    assert next(n for n in got.nodes if n.key == "F166").borrowings_krw is None  # 모르는 값은 모르는 채로 돌아온다


def test_holders_above_the_root_come_back_up_to_the_requested_levels(store):
    chain = [edge("G", "H", 0.6), edge("H", "R", 0.5), edge("R", "C", 0.4)]
    nodes = [Node(key=k, name=k, kind="company") for k in "GHRC"]
    store.replace_all(nodes, chain)
    assert {n.key for n in store.neighborhood("R", up=1).nodes} == {"H", "R", "C"}
    assert {n.key for n in store.neighborhood("R", up=2).nodes} == {"G", "H", "R", "C"}
    assert store.neighborhood("R", up=2).effective == {"R": 1.0, "C": pytest.approx(0.4)}


def test_replacing_the_graph_leaves_no_old_nodes_and_does_not_touch_other_labels(store):
    others_before = count(store, "Entity")
    store.replace_all(nodes_with_facts(), IGIS)
    store.replace_all([Node(key="X", name="X", kind="company")], [])
    assert count(store, LABEL) == 1
    assert store.has("X") and not store.has("R")
    assert store.neighborhood("R") is None
    assert count(store, "Entity") == others_before


def test_an_unreachable_server_is_reported_as_graph_unavailable():
    driver = GraphDatabase.driver("bolt://127.0.0.1:1", auth=("neo4j", "x"), connection_timeout=1, max_transaction_retry_time=0)
    try:
        with pytest.raises(GraphUnavailable):
            Neo4jStore(driver, label=LABEL).neighborhood("R")
    finally:
        driver.close()


def test_a_host_name_that_does_not_resolve_is_reported_as_graph_unavailable():
    """neo4j 컨테이너가 없거나 내려가면 이름을 못 찾는다. 드라이버가 ValueError를 내므로 500이 아니라 503이 되게 따로 받는다(.invalid는 항상 찾지 못한다)."""
    driver = GraphDatabase.driver("bolt://neo4j.invalid:7687", auth=("neo4j", "x"), connection_timeout=1, max_transaction_retry_time=0)
    try:
        store = Neo4jStore(driver, label=LABEL)
        with pytest.raises(GraphUnavailable):
            store.neighborhood("R")
        with pytest.raises(GraphUnavailable):
            store.replace_all([Node(key="X", name="X", kind="company")], [])
    finally:
        driver.close()


def test_a_label_that_could_inject_cypher_is_refused():
    with pytest.raises(ValueError):
        Neo4jStore(None, label="Entity) DETACH DELETE (n")

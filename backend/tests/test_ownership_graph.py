"""지분 그래프: 실질 지분(경로별 지분율 곱의 합)과 이름 합치기. 외부 서비스 없이 확인한다.

이지스레지던스리츠 구조(기획서 그림 2)가 기준 예시다. 펀드 151호는 리츠가 직접 46.25%를 갖고, 166호(41.18%)를 거쳐 166호가 가진 10.35%만큼 더 갖는다:
46.25% + 41.18% x 10.35% = 50.51%.
"""
import pytest

from app.ownership.graph import CycleError, Edge, Node, assert_acyclic, effective_shares, longest_path, neighborhood
from app.ownership.names import clean_name, display_label, entity_key, kind_of, normalize_name


def edge(owner, owned, share, **kw):
    return Edge(owner=owner, owned=owned, share=share, basis=kw.pop("basis", "units"), **kw)


# 기획서 그림 2: 리츠 R -> 자리츠 SUB, 펀드 151/166/200/411/427/458 -> 자산
IGIS = [
    edge("R", "F151", 0.4625),
    edge("R", "F166", 0.4118),
    edge("F166", "F151", 0.1035),
    edge("R", "F200", 0.0153),
    edge("R", "F411", 0.9920),
    edge("F411", "F200", 0.877),
    edge("R", "SUB", 1.0, basis="shares"),
    edge("SUB", "F427", 0.9998),
    edge("SUB", "F458", 0.9998),
    edge("F151", "A151", 1.0, basis="asset"),
    edge("F200", "A200", 1.0, basis="asset"),
    edge("F427", "A427", 1.0, basis="asset"),
    edge("HOLDER", "R", 0.1581, basis="shares"),
]


def test_effective_share_sums_the_product_over_every_path():
    share = effective_shares(IGIS, "R")
    assert share["R"] == 1.0
    assert share["F151"] == pytest.approx(0.4625 + 0.4118 * 0.1035)
    assert round(share["F151"] * 100, 1) == 50.5  # 기획서의 "약 50.5%"
    assert share["F200"] == pytest.approx(0.0153 + 0.9920 * 0.877)


def test_a_chain_multiplies_and_an_asset_follows_its_fund():
    share = effective_shares(IGIS, "R")
    assert share["F427"] == pytest.approx(0.9998)
    assert share["A151"] == pytest.approx(share["F151"])  # 펀드가 자산을 100% 갖는다
    assert share["A427"] == pytest.approx(0.9998)


def test_shareholders_above_the_root_and_unrelated_nodes_are_left_out():
    share = effective_shares(IGIS + [edge("X", "Y", 0.5)], "R")
    assert "HOLDER" not in share and "X" not in share and "Y" not in share


def test_diamond_adds_the_two_routes():
    edges = [edge("R", "A", 0.5), edge("R", "B", 0.5), edge("A", "C", 0.5), edge("B", "C", 0.4)]
    assert effective_shares(edges, "R")["C"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.4)


def test_a_root_without_children_has_only_itself():
    assert effective_shares([edge("A", "B", 0.3)], "B") == {"B": 1.0}


def test_cycles_are_rejected_with_the_nodes_named():
    edges = [edge("R", "A", 0.5), edge("A", "B", 0.5), edge("B", "A", 0.5)]
    with pytest.raises(CycleError, match="A"):
        effective_shares(edges, "R")
    with pytest.raises(CycleError):
        assert_acyclic(edges)


def test_longest_path_counts_links():
    without_holder = [e for e in IGIS if e.owner != "HOLDER"]
    assert longest_path(without_holder) == 3  # R -> F166 -> F151 -> A151, R -> SUB -> F427 -> A427
    assert longest_path(IGIS) == 4  # 주주 -> R -> F411 -> F200 -> A200
    assert longest_path([]) == 0


def nodes_for(edges):
    keys = {k for e in edges for k in (e.owner, e.owned)}
    return [Node(key=k, name=k, kind="fund") for k in keys]


def test_neighborhood_collects_the_structure_below_and_the_holders_above():
    graph = neighborhood(nodes_for(IGIS), IGIS, "R")
    assert graph.root == "R"
    assert {n.key for n in graph.nodes} == {k for e in IGIS for k in (e.owner, e.owned)}
    assert len(graph.edges) == len(IGIS)
    assert "HOLDER" not in graph.effective  # 주주는 실질 지분을 계산하지 않는다


def test_neighborhood_keeps_only_holders_within_the_requested_levels():
    edges = [edge("G", "H", 0.6), edge("H", "R", 0.5), edge("R", "C", 0.4)]
    near = neighborhood(nodes_for(edges), edges, "R", up=1)
    assert {n.key for n in near.nodes} == {"H", "R", "C"}
    far = neighborhood(nodes_for(edges), edges, "R", up=2)
    assert {n.key for n in far.nodes} == {"G", "H", "R", "C"}


def test_neighborhood_of_an_unknown_root_is_none():
    assert neighborhood(nodes_for(IGIS), IGIS, "nowhere") is None


# --- 이름 ---------------------------------------------------------------------------------------------------


def test_names_that_differ_only_in_spacing_and_company_marks_become_one_key():
    names = ["(주)신한알파광교위탁관리 부동산투자회사", "㈜신한알파광교위탁관리부동산투자회사", "신한알파광교위탁관리\n부동산투자회사 (주)", "주식회사 신한알파광교위탁관리부동산투자회사"]
    assert len({entity_key(n) for n in names}) == 1


def test_footnote_marks_are_dropped_from_names():
    assert clean_name("(주)케이맥스(*)") == "(주)케이맥스"
    assert clean_name("이지스151호 (주1)") == "이지스151호"
    assert normalize_name("  ㈜ 골든스틱 ") == "골든스틱"


def test_kind_is_read_from_the_name():
    assert kind_of("클린에너지위탁관리부동산투자회사㈜") == "subsidiary"
    assert kind_of("(주)신한알파강남위탁관리부동산투지회사") == "subsidiary"  # 공시의 오타
    assert kind_of("이지스제151호전문투자형사모부동산투자유한회사") == "fund"
    assert kind_of("이지스일반사모부동산투자신탁97호") == "fund"
    assert kind_of("미래에셋자산운용(주)") == "company"


def test_labels_are_short():
    assert display_label("㈜신한알파광교위탁관리 부동산투자회사") == "신한알파광교(자리츠)"
    assert display_label("미래에셋자산운용(주)") == "미래에셋자산운용"
    assert display_label("이지스제151호전문투자형사모부동산투자유한회사") == "이지스제151호전문투자형사모부동산투자유한회사"

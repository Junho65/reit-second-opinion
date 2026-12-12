"""지분 그래프의 Postgres 쪽: OpenDART 수집, 사람이 적은 구조 가져오기, 차입 붙이기, GET /graph. 임시 Postgres에서 확인한다."""
import io
import json
import zipfile
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.current_debts import load_debt_view
from app.db import get_session
from app.main import app
from app.models import Debt, OwnershipEdge, OwnershipEntity, Reit
from app.ownership import curated, dart, repo
from app.ownership.attribution import lookthrough_attributions
from app.ownership.build import build_graph
from app.ownership.graph import CycleError, effective_shares, neighborhood
from app.ownership.names import entity_key, reit_key
from app.ownership.store import GraphUnavailable
from app.routes.graph import coarse_share, get_store
from app.sources.http import SourceError

TODAY = date(2026, 11, 5)
IGIS_JSON = Path(curated.DATA_DIR) / "igis_residence.json"
JR_JSON = Path(curated.DATA_DIR) / "jr_global.json"


# --- 가짜 OpenDART ---------------------------------------------------------------------------------------------


def holder_row(name, share, day="2026-06-30", rcept="20260911000001", kind="보통주식", relate="최대주주"):
    return {"rcept_no": rcept, "nm": name, "relate": relate, "stock_knd": kind, "trmend_posesn_stock_qota_rt": share, "stlm_dt": day}


def investee_row(name, share, day="2026-06-30", rcept="20260911000001", purpose="투자"):
    return {"rcept_no": rcept, "inv_prm": name, "trmend_blce_qota_rt": share, "invstmnt_purps": purpose, "stlm_dt": day}


def fake_dart(tables):
    """tables: {(corp_code, 엔드포인트, 사업연도): 행 목록 | Exception}. 없는 조합은 '조회된 데이터가 없습니다'(013)."""
    calls = []

    def fetcher(url, params):
        endpoint = url.rsplit("/", 1)[1].removesuffix(".json")
        calls.append((endpoint, params["corp_code"], params["bsns_year"]))
        found = tables.get((params["corp_code"], endpoint, params["bsns_year"]))
        if isinstance(found, Exception):
            raise found
        if found is None:
            return json.dumps({"status": "013", "message": "조회된 데이터가 없습니다."}).encode()
        return json.dumps({"status": "000", "message": "정상", "list": found}).encode()

    fetcher.calls = calls
    return fetcher


def add_reit(session, name="가리츠", corp="00000001"):
    reit = Reit(name=name, corp_code=corp)
    session.add(reit)
    session.flush()
    return reit


# --- 수집 ------------------------------------------------------------------------------------------------------


def test_holder_and_investee_tables_are_read_into_shares():
    holders, skipped = dart.holder_stakes(
        [
            holder_row("(주)코람코주택도시기금위탁관리부동산투자회사", "15.81"),
            holder_row("계", "15.81"),
            {**holder_row("계", "-"), "stock_knd": "-"},
            holder_row("김상민", "0.00", relate="임원"),  # 0%는 주주로 보여 줄 값이 없다
            holder_row("이상한", "abc"),
        ]
    )
    assert [(h.name, h.share) for h in holders] == [("(주)코람코주택도시기금위탁관리부동산투자회사", Decimal("0.1581"))]
    assert skipped == 1

    investees, skipped = dart.investee_stakes(
        [investee_row("㈜신한알파광교위탁관리\n부동산투자회사", "100"), investee_row("합계", "-"), investee_row("-", "-"), investee_row("㈜미래에셋글로벌제1호위탁관리부동산투자회사", "-")]
    )
    assert [(i.name, i.share) for i in investees] == [("㈜신한알파광교위탁관리 부동산투자회사", Decimal(1))]
    assert skipped == 1  # 지분율이 "-"인 출자처는 읽지 못한 행으로 센다


def test_only_the_latest_settlement_date_is_used_and_common_stock_wins():
    holders, _ = dart.holder_stakes(
        [
            holder_row("A사", "30.00", day="2026-03-31"),
            holder_row("A사", "29.09", day="2026-06-30", kind="우선주식"),
            holder_row("A사", "28.00", day="2026-06-30", kind="보통주식"),
        ]
    )
    assert [(h.name, h.share, h.stlm_dt) for h in holders] == [("A사", Decimal("0.28"), date(2026, 6, 30))]


def test_collect_stores_holders_and_investees_and_is_idempotent(migrated_engine):
    tables = {
        ("00000001", "hyslrSttus", 2026): [holder_row("모회사(주)", "42.04", rcept="20260701000001")],
        ("00000001", "otrCprInvstmntSttus", 2026): [investee_row("㈜가나다위탁관리부동산투자회사", "100", rcept="20260701000001"), investee_row("합계", "-")],
    }
    fetcher = fake_dart(tables)
    for _ in range(2):  # 두 번 돌려도 같다
        with Session(migrated_engine) as session, session.begin():
            add_reit(session) if not session.scalar(select(Reit)) else None
            results = dart.collect(session, fetcher=fetcher, key="K", today=TODAY, pause=0)
        assert [(r.holders, r.investees, r.error) for r in results] == [(1, 1, None)]

    with Session(migrated_engine) as session:
        entities = {e.key: e for e in session.scalars(select(OwnershipEntity))}
        assert set(entities) == {"reit:00000001", "name:모회사", "name:가나다위탁관리부동산투자회사"}
        assert entities["reit:00000001"].kind == "reit" and entities["reit:00000001"].reit_id is not None
        assert entities["name:모회사"].kind == "holder" and entities["name:모회사"].label == "모회사"
        assert entities["name:가나다위탁관리부동산투자회사"].kind == "subsidiary"
        assert entities["name:가나다위탁관리부동산투자회사"].label == "가나다(자리츠)"
        edges = {(session.get(OwnershipEntity, e.owner_id).key, session.get(OwnershipEntity, e.owned_id).key): e for e in session.scalars(select(OwnershipEdge))}
        assert set(edges) == {("name:모회사", "reit:00000001"), ("reit:00000001", "name:가나다위탁관리부동산투자회사")}
        holder_edge = edges[("name:모회사", "reit:00000001")]
        assert holder_edge.share == Decimal("0.420400") and holder_edge.basis == "shares" and holder_edge.origin == "dart"
        assert holder_edge.rcept_no == "20260701000001" and holder_edge.as_of == date(2026, 6, 30)
    # 올해(2026)에 자료가 있으면 작년은 묻지 않는다
    assert {year for _, _, year in fetcher.calls} == {2026}


def test_collect_falls_back_to_last_year_and_drops_stakes_that_disappeared(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_reit(session)
    first = fake_dart({("00000001", "hyslrSttus", 2025): [holder_row("옛주주", "10.00", day="2025-12-31")], ("00000001", "otrCprInvstmntSttus", 2025): [investee_row("팔린자리츠위탁관리부동산투자회사", "100", day="2025-12-31")]})
    with Session(migrated_engine) as session, session.begin():
        dart.collect(session, fetcher=first, key="K", today=TODAY, pause=0)
    assert {c[2] for c in first.calls} == {2026, 2025}  # 2026은 비어 있어 2025로 내려갔다

    second = fake_dart({("00000001", "hyslrSttus", 2026): [holder_row("새주주", "12.00")], ("00000001", "otrCprInvstmntSttus", 2026): [investee_row("새자리츠위탁관리부동산투자회사", "100")]})
    with Session(migrated_engine) as session, session.begin():
        (result,) = dart.collect(session, fetcher=second, key="K", today=TODAY, pause=0)
    assert result.removed == 2
    with Session(migrated_engine) as session:
        owners = {session.get(OwnershipEntity, e.owner_id).key for e in session.scalars(select(OwnershipEdge))}
        assert owners == {"name:새주주", "reit:00000001"}


def test_a_failing_reit_does_not_stop_the_others(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_reit(session, "가리츠", "00000001")
        add_reit(session, "나리츠", "00000002")
    fetcher = fake_dart(
        {
            ("00000001", "hyslrSttus", 2026): SourceError("opendart.fss.or.kr 응답 오류 500"),
            ("00000002", "hyslrSttus", 2026): [holder_row("주주", "5.00")],
        }
    )
    with Session(migrated_engine) as session, session.begin():
        results = dart.collect(session, fetcher=fetcher, key="K", today=TODAY, pause=0)
    assert [(r.reit, bool(r.error)) for r in results] == [("가리츠", True), ("나리츠", False)]
    with Session(migrated_engine) as session:
        assert session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == "name:주주")) is not None
        assert session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == "reit:00000001")) is None  # 실패한 리츠는 흔적이 없다


# --- 사람이 적은 구조 -------------------------------------------------------------------------------------------


def seed_igis(session):
    reit = add_reit(session, "이지스레지던스리츠", "01436628")
    return reit, curated.load_file(session, IGIS_JSON)


def edge_share(session, owner_key, owned_key):
    owner = session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == owner_key))
    owned = session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == owned_key))
    return session.scalar(select(OwnershipEdge).where(OwnershipEdge.owner_id == owner.id, OwnershipEdge.owned_id == owned.id))


def test_the_curated_igis_structure_gives_the_proposal_numbers(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        _, result = seed_igis(session)
    assert (result.entities, result.edges, result.removed) == (17, 19, 0)

    with Session(migrated_engine) as session:
        built = build_graph(session, today=TODAY)
        root = reit_key("01436628")
        share = effective_shares(built.edges, root)
        f151, f200 = entity_key("이지스제151호전문투자형사모부동산투자유한회사"), entity_key("이지스제200호일반사모부동산투자유한회사")
        assert share[f151] == pytest.approx(0.4625 + 0.4118 * 0.1035)
        assert share[f200] == pytest.approx(0.0153 + 0.992 * 0.877)
        # 38.34% + 7.91%는 부동소수점 오차 없이 46.25%로 저장된다
        direct = edge_share(session, root, f151)
        assert direct.share == Decimal("0.462500") and direct.basis == "units" and direct.origin == "curated"
        assert len(direct.evidence.split("\n")) == 2 and direct.rcept_no == "20260911000326"
        # 표의 천원 단위는 원으로 옮겨진다
        fund = session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == f151))
        assert (fund.total_assets_krw, fund.liabilities_krw) == (1_800_555_990_000, 832_472_804_000)
        assert fund.financials_as_of == date(2026, 6, 30) and "832,472,804" in fund.financials_evidence


def test_reimporting_the_curated_file_changes_nothing_and_drops_removed_edges(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        seed_igis(session)
        root = session.scalar(select(OwnershipEntity).where(OwnershipEntity.key == reit_key("01436628")))
        old = repo.upsert_entity(session, key="name:예전펀드", name="예전펀드", kind="fund", origin="curated")
        repo.upsert_edge(session, root, old, share=Decimal("0.5"), basis="units", origin="curated")  # 파일에서 빠진 예전 연결
        # 파일에 있는 연결의 값을 고쳐 두면 다시 가져올 때 파일 값으로 돌아온다
        edge = edge_share(session, reit_key("01436628"), entity_key("이지스일반사모부동산투자신탁25호"))
        edge.share = Decimal("0.9")
    with Session(migrated_engine) as session, session.begin():
        result = curated.load_file(session, IGIS_JSON)
    assert (result.edges, result.removed) == (19, 1)
    with Session(migrated_engine) as session:
        assert len(session.scalars(select(OwnershipEdge)).all()) == 19
        assert edge_share(session, reit_key("01436628"), entity_key("이지스일반사모부동산투자신탁25호")).share == Decimal("0.002700")


def test_collection_never_overwrites_a_curated_stake(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        seed_igis(session)
    fetcher = fake_dart(
        {
            ("01436628", "hyslrSttus", 2026): [holder_row("코람코주택도시기금", "15.81")],
            # DART 표는 자리츠를 99%로 적었다고 하자: 사람이 확인한 100%가 남아야 한다
            ("01436628", "otrCprInvstmntSttus", 2026): [investee_row("(주)이지스글로벌레지던스위탁관리부동산투자회사", "99")],
        }
    )
    with Session(migrated_engine) as session, session.begin():
        dart.collect(session, fetcher=fetcher, key="K", today=TODAY, pause=0)
    with Session(migrated_engine) as session:
        edge = edge_share(session, reit_key("01436628"), entity_key("주식회사 이지스글로벌레지던스위탁관리부동산투자회사"))
        assert edge.share == Decimal("1.000000") and edge.origin == "curated"
        assert len(session.scalars(select(OwnershipEdge).where(OwnershipEdge.origin == "curated")).all()) == 19  # 지워지지도 않는다


def test_the_curated_jr_structure_attributes_the_498_seventh_loan_by_the_disclosed_share(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = add_reit(session, "제이알글로벌리츠", "01415892")
        result = curated.load_file(session, JR_JSON)
        session.add(
            Debt(
                reit_id=reit.id, instrument="loan", lender="현지 대주단", original_currency="USD", amount_original=400_000_000,
                amount_million_krw=616600, rate_type="fixed", rate_pct=3.75, maturity_date=date(2027, 5, 1), snapshot_as_of=date(2026, 6, 30),
                lookthrough_only=True, consolidation_scope="non_consolidated_lookthrough", matched_assets=["맨하튼 498 7th Avenue"],
            )
        )
    assert (result.entities, result.edges, result.removed) == (2, 2, 0)

    with Session(migrated_engine) as session:
        built = build_graph(session, today=TODAY)
        share = effective_shares(built.edges, reit_key("01415892"))
        assert share[entity_key("498/7 Owners, LLC")] == pytest.approx(0.499)
        assert share[entity_key("498 Seventh Avenue")] == pytest.approx(0.499)
        assert built.unmapped == []  # 차입이 붙을 점이 있다
        attributions = lookthrough_attributions(session, load_debt_view(session))
    (attribution,) = attributions.values()
    assert attribution.share == pytest.approx(0.499) and "498/7 Owners(뉴욕 공동기업)의 실질 지분 50% 만큼만" in attribution.basis


def test_evidence_lines_are_checked_against_the_filing_text(tmp_path):
    lines = ["이지스151호 제1종 (주1) |", "대한민국 |", "38.34 |", "63백만좌 |", "이지스151호 제3종 (주1) |", "대한민국 | 7.91 | 13백만좌 |"]
    assert curated.normalized_text(lines) == "이지스151호 제1종 (주1)|대한민국|38.34|63백만좌|이지스151호 제3종 (주1)|대한민국|7.91|13백만좌"

    data = {
        "reit": "가리츠",
        "sources": {"s": {"rcept_no": "20260101000001"}},
        "entities": [],
        "edges": [{"owner": "@reit", "owned": "f", "share_pct": 46.25, "basis": "units", "source": "s",
                   "evidence": ["이지스151호 제1종 (주1)|대한민국|38.34|63백만좌", "이지스151호 제3종 (주1)|대한민국|7.91|99백만좌"]}],
    }
    path = tmp_path / "x.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    xml = "<DOCUMENT><BODY>" + "".join(f"<P>{line}</P>" for line in lines) + "</BODY></DOCUMENT>"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.xml", xml)
    problems = curated.verify_file(path, key="K", fetcher=lambda url, params: buffer.getvalue())
    assert len(problems) == 1 and "99백만좌" in problems[0]  # 좌수를 바꿔 적은 줄만 걸린다


# --- 차입 붙이기 ------------------------------------------------------------------------------------------------


def add_debt(session, reit, amount, maturity, *, matched=None, lookthrough=False, superseded=None):
    debt = Debt(
        reit_id=reit.id, instrument="loan", amount_million_krw=amount, maturity_date=maturity, snapshot_as_of=date(2026, 6, 30),
        matched_assets=matched or [], consolidation_scope="non_consolidated_lookthrough" if lookthrough else "consolidated",
        lookthrough_only=lookthrough,
    )
    session.add(debt)
    session.flush()
    return debt


def test_debts_attach_to_the_reit_and_to_the_fund_they_name(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit, _ = seed_igis(session)
        add_debt(session, reit, 90_000, date(2028, 6, 18))  # 리츠 자신의 차입
        add_debt(session, reit, 10_000, date(2027, 3, 1))  # 1년 안 만기
        add_debt(session, reit, 78_700, date(2028, 6, 30), matched=["이지스151호 제1종", "이지스166호 제에이종"], lookthrough=True)
        add_debt(session, reit, 311_000, date(2030, 11, 30), matched=["이지스151호 제3종"], lookthrough=True)
        add_debt(session, reit, 101_388, date(2027, 4, 30), matched=["이지스458호"], lookthrough=True)  # 자산 Illini Tower에 붙는다
        add_debt(session, reit, 1_000, date(2027, 1, 1), matched=["어디에도 없는 펀드"], lookthrough=True)
        old = add_debt(session, reit, 7_000, date(2027, 1, 1))
        new = add_debt(session, reit, 7_000, date(2029, 1, 1))
        old.superseded_by_id = new.id  # 갚은 차입은 빠진다
    with Session(migrated_engine) as session:
        built = build_graph(session, today=TODAY)
    nodes = {n.key: n for n in built.nodes}
    root = nodes[reit_key("01436628")]
    assert (root.borrowings_krw, root.borrowings_due_1y_krw) == ((90_000 + 10_000 + 7_000) * 1_000_000, 10_000 * 1_000_000)
    f151 = nodes[entity_key("이지스제151호전문투자형사모부동산투자유한회사")]
    assert (f151.borrowings_krw, f151.borrowings_due_1y_krw) == ((78_700 + 311_000) * 1_000_000, 0)
    illini = nodes[entity_key("Illini Tower")]
    assert (illini.borrowings_krw, illini.borrowings_due_1y_krw) == (101_388 * 1_000_000, 101_388 * 1_000_000)  # 2027-04-30은 1년 안
    assert nodes[entity_key("이지스제200호일반사모부동산투자유한회사")].borrowings_krw is None  # 붙은 차입이 없으면 0이 아니라 모름
    assert len(built.unmapped) == 1 and "어디에도 없는 펀드" in built.unmapped[0]


def test_a_debt_claimed_by_two_nodes_is_attached_to_neither(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit, _ = seed_igis(session)
        add_debt(session, reit, 5_000, date(2028, 1, 1), matched=["이지스151호 제1종", "이지스458호"], lookthrough=True)
    with Session(migrated_engine) as session:
        built = build_graph(session, today=TODAY)
    nodes = {n.key: n for n in built.nodes}
    assert nodes[entity_key("이지스제151호전문투자형사모부동산투자유한회사")].borrowings_krw is None
    assert nodes[entity_key("Illini Tower")].borrowings_krw is None
    assert "둘 이상" in built.unmapped[0]


def test_a_cycle_in_the_stored_ownership_is_refused(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = add_reit(session)
        root = repo.reit_entity(session, reit)
        a = repo.upsert_entity(session, key="name:a", name="a", kind="company", origin="dart")
        repo.upsert_edge(session, root, a, share=Decimal("0.5"), basis="shares", origin="dart")
        repo.upsert_edge(session, a, root, share=Decimal("0.5"), basis="shares", origin="dart")
    with Session(migrated_engine) as session, pytest.raises(CycleError):
        build_graph(session, today=TODAY)


def test_edge_constraints(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = add_reit(session)
        root_id = repo.reit_entity(session, reit).id
        a_id = repo.upsert_entity(session, key="name:a", name="a", kind="company", origin="dart").id
    for owner, owned, share in [(root_id, a_id, Decimal("1.5")), (root_id, a_id, Decimal(0)), (a_id, a_id, Decimal("0.5"))]:
        with pytest.raises(IntegrityError):
            with Session(migrated_engine) as session, session.begin():
                session.add(OwnershipEdge(owner_id=owner, owned_id=owned, share=share, basis="shares", origin="dart"))


# --- GET /graph ------------------------------------------------------------------------------------------------


class MemoryStore:
    """Neo4j 대신 같은 결과를 내는 메모리 구현(graph.neighborhood)을 쓰는 가짜 저장소."""

    def __init__(self, built):
        self.built = built

    def neighborhood(self, key, *, up=3):
        return neighborhood(self.built.nodes, self.built.edges, key, up=up)


class DownStore:
    def neighborhood(self, key, *, up=3):
        raise GraphUnavailable("그래프 데이터베이스(Neo4j)에 연결하지 못했다")


@pytest.fixture
def client(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit, _ = seed_igis(session)
        add_debt(session, reit, 101_388, date(2027, 4, 30), matched=["이지스458호"], lookthrough=True)
        other = add_reit(session, "나리츠", "00000002")
        repo.reit_entity(session, other)
        dart_owner = repo.upsert_entity(session, key="name:주주", name="주주(주)", kind="holder", origin="dart", label="주주")
        repo.upsert_edge(session, dart_owner, repo.reit_entity(session, other), share=Decimal("0.3"), basis="shares", origin="dart")
        reit_id, other_id = reit.id, other.id
    with Session(migrated_engine) as session:
        built = build_graph(session, today=TODAY)

    def override_session():
        with Session(migrated_engine) as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_store] = lambda: MemoryStore(built)
    try:
        yield TestClient(app), reit_id, other_id
    finally:
        app.dependency_overrides.clear()


def test_list_shows_which_reits_have_a_curated_structure(client):
    http, reit_id, other_id = client
    assert http.get("/graph").json() == [
        {"reit_id": other_id, "reit": "나리츠", "holders": 1, "investees": 0, "curated": False},
        {"reit_id": reit_id, "reit": "이지스레지던스리츠", "holders": 0, "investees": 7, "curated": True},
    ]


def test_graph_response_carries_effective_shares_roles_and_sources(client):
    http, reit_id, _ = client
    response = http.get(f"/graph/{reit_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["reit"] == "이지스레지던스리츠" and body["curated"] is True and body["depth"] == 3
    nodes = {n["label"]: n for n in body["nodes"]}
    assert nodes["이지스레지던스리츠"]["role"] == "root" and nodes["이지스레지던스리츠"]["effective_share"] == 1.0
    f151 = nodes["이지스 151호"]
    # 지분율은 정수 %로 반올림해 내보낸다(50.512% -> 51%). 정밀한 값은 공시 원문 링크로 본다.
    assert f151["role"] == "investee" and f151["effective_share"] == 0.51 and f151["effective_share_bound"] is None
    assert f151["liabilities_krw"] == 832_472_804_000
    assert f151["source_url"] == "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260911000326"
    illini = nodes["Illini Tower(일리노이)"]
    assert illini["effective_share"] == 0.99 and illini["effective_share_bound"] == "above"  # 99.98%를 100%로 올리지 않는다
    assert illini["borrowings_due_1y_krw"] == 101_388 * 1_000_000  # 화면에서 주황색으로 칠할 값
    edges = {(e["owner"], e["owned"]): e for e in body["edges"]}
    direct = edges[(reit_key("01436628"), entity_key("이지스제151호전문투자형사모부동산투자유한회사"))]
    assert direct["share"] == 0.46 and direct["share_bound"] is None and direct["origin"] == "curated" and len(direct["evidence"]) == 2
    assert any("좌수" in note for note in body["notes"])


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, (None, None)), (0.0, (0.0, None)), (0.003, (0.0, "below")), (0.0099, (0.0, "below")), (0.01, (0.01, None)),
     (0.4625, (0.46, None)), (0.50512, (0.51, None)), (0.99, (0.99, None)), (0.9998, (0.99, "above")), (1.0, (1.0, None))],
)
def test_shares_are_rounded_to_whole_percent_without_turning_small_stakes_into_zero_or_near_full_into_full(value, expected):
    assert coarse_share(value) == expected


def test_a_dart_only_reit_shows_holders_and_a_warning(client):
    http, _, other_id = client
    body = http.get(f"/graph/{other_id}").json()
    assert body["curated"] is False and body["depth"] == 0
    assert {n["role"] for n in body["nodes"]} == {"root", "holder"}
    holder = next(n for n in body["nodes"] if n["role"] == "holder")
    assert holder["label"] == "주주" and holder["effective_share"] is None
    assert any("한 단계" in note for note in body["notes"])


def test_unknown_reit_is_404_and_a_missing_graph_is_404(client, migrated_engine):
    http, _, _ = client
    assert http.get("/graph/9999").status_code == 404
    with Session(migrated_engine) as session, session.begin():
        no_code = Reit(name="고유번호없음")
        session.add(no_code)
        session.flush()
        no_code_id = no_code.id
        late = add_reit(session, "늦은리츠", "00000009")  # 아직 그래프에 옮기지 않은 리츠
        late_id = late.id
    assert http.get(f"/graph/{no_code_id}").status_code == 404
    assert http.get(f"/graph/{late_id}").status_code == 404


def test_neo4j_being_down_is_a_503_not_a_crash(client):
    http, reit_id, _ = client
    app.dependency_overrides[get_store] = lambda: DownStore()
    response = http.get(f"/graph/{reit_id}")
    assert response.status_code == 503 and "Neo4j" in response.json()["detail"]
    assert http.get("/graph").status_code == 200  # 목록은 Postgres만 읽는다

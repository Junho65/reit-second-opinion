"""문단 검색과 색인: 실제 Postgres(pgvector, pg_trgm)의 임시 데이터베이스에서 시험용 HashEmbedder로 돈다.

DB에 연결할 수 없으면 건너뛰고, REQUIRE_DB=1이면 오류로 만든다(conftest.py와 같다).
"""
import gzip
import io
import os
import uuid
import zipfile
from datetime import date

import pytest
from alembic import command
from conftest import alembic_config
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.db import get_database_url
from app.models import Chunk, Disclosure, Reit
from app.qa import corpus
from app.qa.embedding import HashEmbedder
from app.qa.retrieval import Hit, fuse, query_terms, rrf, search
from app.sources.http import SourceError

EMBEDDER = HashEmbedder()
OTHER = "other-model"


@pytest.fixture(autouse=True)
def opendart_key(monkeypatch):
    """fetch_document는 가짜 fetcher를 쓸 때도 OpenDART 키를 먼저 읽는다. 키가 없는 CI에서도 .env가 있는 PC에서도 똑같이
    돌도록 더미 값을 환경 변수로 넣는다(환경 변수가 .env보다 먼저라 실제 키는 읽지도 보내지도 않는다)."""
    monkeypatch.setenv("OPENDART_API_KEY", "test-opendart-key")


@pytest.fixture(scope="module")
def qa_engine():
    base = make_url(get_database_url())
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    name = f"reit_test_{uuid.uuid4().hex[:8]}"
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    except Exception as exc:
        admin.dispose()
        if os.environ.get("REQUIRE_DB"):
            raise
        pytest.skip(f"Postgres에 연결할 수 없음({type(exc).__name__})")
    url = base.set(database=name).render_as_string(hide_password=False)
    try:
        command.upgrade(alembic_config(url), "head")
        engine = create_engine(url)
        yield engine
        engine.dispose()
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture
def session(qa_engine):
    """시험마다 비운 chunk, disclosure, reit에 넣고, 끝나면 모두 되돌린다."""
    with Session(qa_engine) as db:
        db.execute(text("TRUNCATE chunk, disclosure, reit RESTART IDENTITY CASCADE"))
        db.commit()
        yield db
        db.rollback()
        db.execute(text("TRUNCATE chunk, disclosure, reit RESTART IDENTITY CASCADE"))
        db.commit()


# (리츠, 접수번호, 종류, 보고서 이름, 접수일, [(목차, 본문)])
DISCLOSURES = [
    (
        "롯데리츠", "20251125800553", "acquisition", "부동산투자회사부동산취득", date(2025, 11, 25),
        [
            ("1. 취득물건", "취득물건 | 롯데호텔 L7 홍대 (서울특별시 마포구 동교동 165-8)\n취득가액(백만원) | 265,000\n취득예정일자 | 2026-01-21"),
        ],
    ),
    (
        "롯데리츠", "20261015800792", "borrowing", "[기재정정]부동산투자회사자금차입", date(2026, 10, 15),
        [
            ("1. 차입금액", "차입금액 125,000,000,000원. 발행금리: 제10-1회 3.67%, 제10-2회 4.844%. 상환일 2028-10-16"),
            ("4. 정정사항", "담보부사채 10-1회는 100% 만기일시상환한다. 기준일 2026.06.30"),
        ],
    ),
    (
        "한화리츠", "20260519800550", "acquisition", "부동산투자회사부동산취득", date(2026, 5, 19),
        [("1. 취득물건", "취득물건 | 이마트타워\n취득가액(백만원) | 350,000\n취득예정일자 | 2026-06-05")],
    ),
    (
        "한화리츠", "20260921000222", "annual", "사업보고서 (2026.06)", date(2026, 9, 21),
        [
            ("III. 재무에 관한 사항 > 6. 배당에 관한 사항", "당사는 매 결산기 배당가능이익의 90% 이상을 배당한다. 주당 배당금은 160원이다."),
            ("II. 사업의 내용 > 1. 사업의 개요", "당사는 Illini Tower 등 해외 오피스를 보유한 위탁관리 부동산투자회사이다. 제151호 안건 승인."),
        ],
    ),
]


def vector(text_: str) -> list[float]:
    return EMBEDDER.embed([text_])[0]


@pytest.fixture
def loaded(session):
    reits = {}
    for reit, rcept_no, kind, report_name, filed_at, passages in DISCLOSURES:
        if reit not in reits:
            reits[reit] = Reit(name=reit)
            session.add(reits[reit])
            session.flush()
        disclosure = Disclosure(
            rcept_no=rcept_no, reit_id=reits[reit].id, report_name=report_name, kind=kind, filed_at=filed_at,
            url=f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcept_no}",
        )
        session.add(disclosure)
        session.flush()
        for ordinal, (section, body) in enumerate(passages):
            session.add(
                Chunk(
                    disclosure_id=disclosure.id, reit_id=reits[reit].id, ordinal=ordinal, section=section, text=body,
                    embedding=vector(f"{reit} {report_name} > {section}\n{body}"), embedding_model=EMBEDDER.model_name,
                )
            )
    session.commit()
    return {name: reit.id for name, reit in reits.items()}


def rcepts(hits: list[Hit]) -> list[str]:
    return [h.rcept_no for h in hits]


def test_a_dense_query_close_to_a_passage_returns_it_first_with_all_hit_fields(session, loaded):
    hits = search(session, EMBEDDER, "롯데리츠 부동산투자회사부동산취득 > 1. 취득물건 롯데호텔 L7 홍대 취득가액", mode="dense", k=3)
    top = hits[0]
    assert top.rcept_no == "20251125800553" and top.reit == "롯데리츠" and top.reit_id == loaded["롯데리츠"]
    assert top.kind == "acquisition" and top.filed_at == date(2025, 11, 25) and top.section == "1. 취득물건"
    assert top.report_name == "부동산투자회사부동산취득" and top.url.endswith("rcpNo=20251125800553")
    assert "265,000" in top.text and top.chunk_id > 0 and 0 < top.score <= 1
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_the_keyword_leg_finds_exact_identifiers_numbers_and_english_names(session, loaded):
    assert rcepts(search(session, EMBEDDER, "Illini Tower", mode="keyword")) == ["20260921000222"]
    assert rcepts(search(session, EMBEDDER, "제151호", mode="keyword")) == ["20260921000222"]
    assert rcepts(search(session, EMBEDDER, "금리가 3.67%인 사채", mode="keyword"))[:1] == ["20261015800792"]
    assert rcepts(search(session, EMBEDDER, "이마트타워 취득예정일", mode="keyword"))[:1] == ["20260519800550"]


def test_dates_match_whatever_format_the_filing_uses(session, loaded):
    assert rcepts(search(session, EMBEDDER, "2026년 6월 30일 기준", mode="keyword")) == ["20261015800792"]
    assert rcepts(search(session, EMBEDDER, "2028-10-16 상환", mode="keyword"))[:1] == ["20261015800792"]
    assert rcepts(search(session, EMBEDDER, "상환일 2028.10.16", mode="keyword"))[:1] == ["20261015800792"]


def test_a_number_with_a_unit_matches_the_bare_cell_value_but_not_a_longer_number(session, loaded):
    reit_id = loaded["롯데리츠"]
    disclosure = Disclosure(
        rcept_no="20260101000001", reit_id=reit_id, report_name="부동산투자회사배당결정", kind="dividend_decision",
        filed_at=date(2026, 1, 1), url="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260101000001",
    )
    session.add(disclosure)
    session.flush()
    for ordinal, body in enumerate(["주당 배당금(원) | 72\n배당기준일 | 2026-06-30", "주당 배당금(원) | 172\n배당률 | 11.35", "배당률 | 1.35 | 비고"]):
        session.add(Chunk(disclosure_id=disclosure.id, reit_id=reit_id, ordinal=ordinal, section=f"{ordinal + 1}. 배당", text=body))
    session.commit()
    texts = lambda query: [h.text for h in search(session, EMBEDDER, query, mode="keyword", kinds=["dividend_decision"])]  # noqa: E731
    assert [t.splitlines()[0] for t in texts("72원")] == ["주당 배당금(원) | 72"]
    assert [t.splitlines()[0] for t in texts("1.35%")] == ["배당률 | 1.35 | 비고"]


def test_percent_and_underscore_in_a_query_are_not_wildcards(session, loaded):
    assert rcepts(search(session, EMBEDDER, "100%", mode="keyword")) == ["20261015800792"]
    assert search(session, EMBEDDER, "%", mode="keyword") == []
    assert search(session, EMBEDDER, "xx_yy", mode="keyword") == []


def test_hybrid_combines_both_legs_and_ranks_a_double_hit_first(session, loaded):
    hits = search(session, EMBEDDER, "한화리츠 이마트타워 취득가액", k=4)
    assert hits[0].rcept_no == "20260519800550"
    assert all(0 < h.score <= 1 for h in hits)


def test_reit_and_kind_filters_apply_to_both_legs(session, loaded):
    for mode in ("dense", "keyword", "hybrid"):
        hanwha = search(session, EMBEDDER, "취득가액", reit_id=loaded["한화리츠"], mode=mode, k=10)
        assert hanwha and {h.reit for h in hanwha} == {"한화리츠"}
        annual = search(session, EMBEDDER, "취득", kinds=["annual"], mode=mode, k=10)
        assert {h.kind for h in annual} <= {"annual"}
        borrowing = search(session, EMBEDDER, "금리", kinds=["borrowing", "annual"], reit_id=loaded["롯데리츠"], mode=mode, k=10)
        assert {h.kind for h in borrowing} <= {"borrowing"}


def test_an_empty_query_a_zero_k_and_a_bad_mode(session, loaded):
    assert search(session, EMBEDDER, "") == []
    assert search(session, EMBEDDER, "   \n ") == []
    assert search(session, EMBEDDER, None) == []
    assert search(session, EMBEDDER, "취득", k=0) == []
    with pytest.raises(ValueError):
        search(session, EMBEDDER, "취득", mode="magic")


def test_k_limits_the_result_and_the_hits_are_distinct_chunks(session, loaded):
    hits = search(session, EMBEDDER, "리츠 취득 배당 차입", k=3)
    assert len(hits) == 3 and len({h.chunk_id for h in hits}) == 3


def test_a_very_long_query_still_works(session, loaded):
    query = "차입금 만기일 " * 3000
    assert len(search(session, EMBEDDER, query, k=2)) == 2
    assert len(query_terms(query)) <= 12


def test_sql_injection_text_is_just_text(session, loaded):
    for nasty in ["'; DROP TABLE chunk; --", "\" OR 1=1 --", "x') UNION SELECT * FROM reit --", "\\"]:
        search(session, EMBEDDER, nasty)
    assert session.scalar(select(func.count()).select_from(Chunk)) == 6


def test_only_vectors_made_by_the_same_embedding_model_are_compared(session, loaded):
    session.execute(text("UPDATE chunk SET embedding_model = :m WHERE section = '1. 취득물건' AND reit_id = :r"), {"m": OTHER, "r": loaded["한화리츠"]})
    session.commit()
    hits = search(session, EMBEDDER, "한화리츠 이마트타워 취득", mode="dense", k=10)
    assert "20260519800550" not in rcepts(hits)
    # 낱말 길은 모델과 상관없이 글을 본다
    assert "20260519800550" in rcepts(search(session, EMBEDDER, "이마트타워", mode="keyword"))


class NoModel:
    """모델 파일이 없는 서버: 처음 쓰려는 순간 ModelMissing."""

    model_name = "bge-m3-int8"

    def embed(self, texts):
        from app.qa.embedding import ModelMissing

        raise ModelMissing("모델 파일이 없다")


def test_without_the_embedding_model_hybrid_falls_back_to_keywords_but_dense_says_why(session, loaded):
    from app.qa.embedding import ModelMissing

    hits = search(session, NoModel(), "Illini Tower", mode="hybrid")
    assert rcepts(hits) == ["20260921000222"]  # 낱말 길만으로 찾는다
    with pytest.raises(ModelMissing):
        search(session, NoModel(), "Illini Tower", mode="dense")


def test_rows_without_vectors_are_ignored_by_the_dense_leg_only(session, loaded):
    session.execute(text("UPDATE chunk SET embedding = NULL, embedding_model = NULL WHERE section LIKE '%배당%'"))
    session.commit()
    assert "20260921000222" not in [h.rcept_no for h in search(session, EMBEDDER, "배당에 관한 사항 배당가능이익", mode="dense", k=10) if "배당" in (h.section or "")]
    assert any("배당" in (h.section or "") for h in search(session, EMBEDDER, "배당가능이익", mode="keyword"))


def test_query_terms_strip_particles_and_keep_identifiers():
    labels = [t.label for t in query_terms("롯데리츠가 롯데호텔 L7 홍대를 3.67%에 취득한 가액은 얼마인가요?")]
    assert labels[:3] == ["롯데리츠", "롯데호텔", "L7"]
    assert "홍대" in labels and "3.67%" in labels and "얼마인가요" not in labels
    assert query_terms("") == [] and query_terms("은 는 이 가") == []
    dates = query_terms("2026년 6월 30일")[0]
    assert len(dates.patterns) >= 5 and any("2026.06.30" in p for p in dates.patterns)


def test_rrf_rewards_agreement_between_legs_and_scales_to_one():
    dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    keyword = [(3, 1.0), (1, 0.5)]
    fused = dict(rrf([dense, keyword]))
    assert fused[1] > fused[3] > fused[2]
    assert max(fused.values()) <= 1.0
    assert rrf([[(7, 1.0)], [(7, 1.0)]]) == [(7, 1.0)]
    assert rrf([]) == []


def test_fusion_looks_only_at_the_top_of_each_leg_but_still_fills_k():
    dense = [(i, 1.0) for i in range(100, 140)]  # 벡터 길은 40개를 다 채운다
    keyword = [(7, 1.0), (8, 0.9)]
    top = fuse([dense, keyword], 6)
    assert [i for i, _ in top][:2] == [7, 100]  # 낱말 1등이 벡터 길의 깊은 후보에 묻히지 않는다
    assert 7 in [i for i, _ in fuse([dense, keyword], 3)]
    big = fuse([dense, keyword], 30)  # 앞 10개만으로 모자라면 깊은 후보로 채운다
    assert len(big) == 30 and len({i for i, _ in big}) == 30
    scores = [s for _, s in big]
    assert scores == sorted(scores, reverse=True) and all(0 < s <= 1 for s in scores)
    assert fuse([], 5) == []


# --- 색인 ---------------------------------------------------------------------------------------------------------


def zip_of(rcept_no: str, body: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{rcept_no}_00760.xml", "감사보고서 첨부")
        archive.writestr(f"{rcept_no}.xml", body)
    return buffer.getvalue()


BODY = (
    "<SECTION-1><TITLE>I. 회사의 개요</TITLE><P>{name} 롯데리츠는 위탁관리 부동산투자회사로서 임대수익을 배당한다. "
    + "임대차 계약은 장기이며 책임임차 구조이다. " * 4
    + "</P></SECTION-1>"
)


def make_fetcher(bodies: dict[str, str], calls: list[str]):
    def fetcher(url, params):
        calls.append(params["rcept_no"])
        body = bodies.get(params["rcept_no"])
        if body is None:
            return b'{"status":"013","message":"no data"}'
        return zip_of(params["rcept_no"], body)

    return fetcher


def test_select_targets_takes_the_latest_big_report_per_reit_and_every_short_filing(session, loaded):
    for rcept_no, filed_at in (("20250101000001", date(2025, 1, 1)), ("20260301000001", date(2026, 3, 1))):
        reit_id = loaded["한화리츠"]
        session.add(Disclosure(rcept_no=rcept_no, reit_id=reit_id, report_name="반기보고서", kind="semiannual", filed_at=filed_at))
    session.add(Disclosure(rcept_no="20260101000002", reit_id=loaded["한화리츠"], report_name="분기보고서", kind="quarterly", filed_at=date(2026, 1, 1)))
    session.commit()
    targets = corpus.select_targets(session)
    big = [t for t in targets if t.kind in corpus.BIG_KINDS]
    assert [t.rcept_no for t in big] == ["20260921000222"], "한화리츠의 가장 최근 사업·반기보고서 하나뿐이다"
    assert {t.kind for t in targets} == {"annual", "acquisition", "borrowing"}, "분기보고서는 뺀다"
    assert [t.filed_at for t in targets] == sorted((t.filed_at for t in targets), reverse=True)
    assert [t.rcept_no for t in corpus.select_targets(session, reit="롯데", kinds=["borrowing"])] == ["20261015800792"]
    assert len(corpus.select_targets(session, reports_per_reit=2)) == len(targets) + 1
    with pytest.raises(SystemExit):
        corpus.select_targets(session, reit="없는리츠")


def test_indexing_stores_chunks_with_vectors_is_idempotent_and_isolates_failures(session, loaded, tmp_path):
    for t in ("chunk",):
        session.execute(text(f"DELETE FROM {t}"))
    session.commit()
    calls: list[str] = []
    bodies = {"20251125800553": BODY.format(name="가"), "20261015800792": BODY.format(name="나"), "20260519800550": BODY.format(name="다")}
    # 20260921000222는 본문이 없다(OpenDART가 오류를 돌려준다)
    fetcher = make_fetcher(bodies, calls)
    out: list[str] = []
    targets = corpus.select_targets(session)
    done, failures = corpus.run_index(session, EMBEDDER, targets, cache_dir=tmp_path, fetcher=fetcher, pause=0, out=out.append)
    assert [t.rcept_no for t, _ in failures] == ["20260921000222"] and "OpenDART" in failures[0][1]
    assert sorted(done) == ["acquisition", "borrowing"] and sum(map(sum, done.values())) == 3
    rows = session.execute(select(Chunk.disclosure_id, Chunk.ordinal, Chunk.embedding_model, Chunk.section, Chunk.reit_id)).all()
    assert len(rows) == 3 and {r.embedding_model for r in rows} == {EMBEDDER.model_name} and {r.section for r in rows} == {"I. 회사의 개요"}
    reit_of = dict(session.execute(select(Disclosure.id, Disclosure.reit_id)).all())
    assert all(reit_of[r.disclosure_id] == r.reit_id for r in rows)
    assert any("실패" in line for line in out) and any(line.startswith("[1/4]") for line in out)

    # 다시 돌리면 이미 색인된 세 건은 건너뛰고, 실패한 한 건만 다시 시도한다
    calls.clear()
    done, failures = corpus.run_index(session, EMBEDDER, corpus.select_targets(session), cache_dir=tmp_path, fetcher=fetcher, pause=0, out=out.append)
    assert calls == ["20260921000222"] and not done and len(failures) == 1
    # 받아 둔 원문(캐시)이 있으면 OpenDART를 다시 부르지 않고 --rebuild로 다시 만든다
    calls.clear()
    done, _ = corpus.run_index(session, EMBEDDER, corpus.select_targets(session), rebuild=True, cache_dir=tmp_path, fetcher=fetcher, pause=0, out=out.append)
    assert calls == ["20260921000222"] and sum(map(sum, done.values())) == 3
    assert session.scalar(select(func.count()).select_from(Chunk)) == 3, "다시 만들어도 조각이 겹쳐 쌓이지 않는다"
    assert (tmp_path / "20251125800553.xml.gz").is_file()


def test_a_dry_run_chunks_but_stores_nothing(session, loaded, tmp_path):
    session.execute(text("DELETE FROM chunk"))
    session.commit()
    bodies = {r[1]: BODY.format(name=r[0]) for r in DISCLOSURES}
    out: list[str] = []
    done, failures = corpus.run_index(
        session, EMBEDDER, corpus.select_targets(session), dry_run=True, cache_dir=tmp_path, fetcher=make_fetcher(bodies, []), pause=0, out=out.append
    )
    assert not failures and sum(map(sum, done.values())) == 4
    assert session.scalar(select(func.count()).select_from(Chunk)) == 0
    assert any("예상 조각 4개" in line for line in out) and any("벡터 속도" in line for line in out)


def test_chunks_for_other_models_are_replaced_when_the_model_changes(session, loaded, tmp_path):
    bodies = {r[1]: BODY.format(name=r[0]) for r in DISCLOSURES}
    fetcher = make_fetcher(bodies, [])

    class Alt(HashEmbedder):
        model_name = "alt-1024"

    assert set(session.scalars(select(Chunk.embedding_model))) == {EMBEDDER.model_name}
    corpus.run_index(session, Alt(), corpus.select_targets(session), cache_dir=tmp_path, fetcher=fetcher, pause=0, out=lambda s: None)
    assert set(session.scalars(select(Chunk.embedding_model))) == {"alt-1024"}


def test_a_corrupt_cache_file_is_discarded_and_fetched_again(tmp_path):
    (tmp_path / "20251125800553.xml.gz").write_bytes(b"not gzip")
    calls: list[str] = []
    xml, cached = corpus.load_document("20251125800553", cache_dir=tmp_path, fetcher=make_fetcher({"20251125800553": "본문"}, calls), pause=0)
    assert (xml, cached, calls) == ("본문", False, ["20251125800553"])
    with gzip.open(tmp_path / "20251125800553.xml.gz", "rt", encoding="utf-8") as handle:
        assert handle.read() == "본문"


def test_consecutive_failures_stop_the_run(session, loaded, tmp_path):
    session.execute(text("DELETE FROM chunk"))
    for i in range(10):
        session.add(Disclosure(rcept_no=f"2026010100{i:04d}", reit_id=loaded["롯데리츠"], report_name="자금차입", kind="borrowing", filed_at=date(2026, 1, 1 + i)))
    session.commit()
    out: list[str] = []
    _, failures = corpus.run_index(
        session, EMBEDDER, corpus.select_targets(session, kinds=["borrowing"]), cache_dir=tmp_path, fetcher=make_fetcher({}, []), pause=0, out=out.append
    )
    assert len(failures) == corpus.MAX_CONSECUTIVE_FAILURES and any("멈춘다" in line for line in out)
    with pytest.raises(SourceError):
        corpus.load_document("20260101009999", cache_dir=None, fetcher=make_fetcher({}, []), pause=0)


# --- 명령줄 -------------------------------------------------------------------------------------------------------


@pytest.fixture
def cli_env(qa_engine, session, loaded, monkeypatch):
    """python -m app.qa가 임시 데이터베이스와 시험용 임베더를 쓰게 한다."""
    from app.db import get_engine
    from app.qa.embedding import reset_embedder

    monkeypatch.setenv("DATABASE_URL", qa_engine.url.render_as_string(hide_password=False))
    monkeypatch.setenv("QA_EMBEDDER", "hash")
    get_engine.cache_clear()
    reset_embedder()
    yield
    get_engine().dispose()
    get_engine.cache_clear()
    reset_embedder()


def test_the_search_command_prints_hits(cli_env, capsys):
    from app.qa.__main__ import main

    assert main(["search", "이마트타워 취득예정일", "--reit", "한화", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "한화리츠 부동산투자회사부동산취득" in out and "rcept_no=20260519800550" in out and "2026-06-05" in out
    assert main(["search", "", "--mode", "dense"]) == 0
    assert "찾은 문단이 없다" in capsys.readouterr().out


def test_the_index_command_rejects_unknown_kinds_and_dry_runs_without_writing(cli_env, session, capsys):
    from app.qa.__main__ import main

    assert main(["index", "--kinds", "borrowing,nonsense"]) == 2
    assert "nonsense" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["index", "--reit", "없는리츠"])


# --- 경계 사례(구두점, 숫자와 기호 표기, 점수 상한)와 보고서 색인 교체 --------------------------------------------------------------------------------------------


def test_query_terms_split_on_punctuation_and_trim_sentence_final_periods():
    labels = [t.label for t in query_terms("롯데리츠,한화리츠 L7/홍대 Tower. 3.67%. 3,210억")]
    assert labels == ["롯데리츠", "한화리츠", "L7", "홍대", "Tower", "3.67%", "3,210억"]  # 숫자 안의 쉼표와 점은 그대로


def test_the_query_also_looks_for_the_original_spelling_of_characters_nfkc_rewrites():
    terms = {t.label: t.patterns for t in query_terms("서울빌딩 1,000㎡ ㈜한화 (주)롯데 한화(주)")}
    assert "1,000㎡" in terms["1,000m2"] and "1,000m²" in terms["1,000m2"] and "1,000m2" in terms["1,000m2"]
    assert "㈜한화" in terms["주)한화"] and "주)한화" in terms["주)한화"]  # '(주)'의 앞 괄호는 낱말 가장자리라 떼이지만 원래 꼴로 되살려 찾는다
    assert "㈜롯데" in terms["주)롯데"]
    assert "한화㈜" in terms["한화(주"]


def test_text_that_contains_square_meter_and_circled_company_signs_is_found_by_the_plain_query(session, loaded):
    reit_id = loaded["롯데리츠"]
    disclosure = Disclosure(
        rcept_no="20260202000001", reit_id=reit_id, report_name="부동산투자회사부동산취득", kind="acquisition", filed_at=date(2026, 2, 2),
        url="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260202000001",
    )
    session.add(disclosure)
    session.flush()
    session.add(Chunk(disclosure_id=disclosure.id, reit_id=reit_id, ordinal=0, section="1. 취득물건", text="대지면적 | 1,234㎡\n매도인 | ㈜가나다홀딩스"))
    session.commit()
    assert rcepts(search(session, EMBEDDER, "대지면적 1,234㎡", mode="keyword"))[:1] == ["20260202000001"]
    assert rcepts(search(session, EMBEDDER, "대지면적 1,234m2", mode="keyword"))[:1] == ["20260202000001"]
    assert rcepts(search(session, EMBEDDER, "(주)가나다홀딩스 매도", mode="keyword"))[:1] == ["20260202000001"]


def test_a_bare_number_does_not_match_inside_a_longer_number(session, loaded):
    reit_id = loaded["롯데리츠"]
    disclosure = Disclosure(
        rcept_no="20260101000009", reit_id=reit_id, report_name="부동산투자회사배당결정", kind="dividend_decision", filed_at=date(2026, 1, 1),
        url="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260101000009",
    )
    session.add(disclosure)
    session.flush()
    bodies = ["주당 배당금(원) | 72\n비고", "주당 배당금(원) | 72,500", "배당률 | 72.5%", "총 배당금 | 72,000,000,000", "합계 72. 끝", "항목 72, 다음"]
    for ordinal, body in enumerate(bodies):
        session.add(Chunk(disclosure_id=disclosure.id, reit_id=reit_id, ordinal=ordinal, section=f"{ordinal + 1}. 배당", text=body))
    session.commit()
    found = sorted(h.text for h in search(session, EMBEDDER, "72원", mode="keyword", kinds=["dividend_decision"], k=10))
    assert found == sorted([bodies[0], bodies[4], bodies[5]])  # 72로 끝나는 칸, 문장 끝 72., 쉼표 앞 72만


def test_chunks_replaced_between_the_lookup_and_the_load_are_skipped(session, loaded):
    from app.qa.retrieval import load_hits

    existing = session.scalars(select(Chunk.id).order_by(Chunk.id)).first()
    hits = load_hits(session, [(999_999, 0.9), (existing, 0.5)])
    assert [h.chunk_id for h in hits] == [existing] and hits[0].score == 0.5
    assert load_hits(session, [(999_999, 0.9)]) == []


def test_keyword_scores_never_exceed_one(session, loaded):
    for hit in search(session, EMBEDDER, "취득가액 취득물건 롯데호텔 이마트타워 차입금액", mode="keyword", k=10):
        assert 0 < hit.score <= 1.0


def add_report(session, loaded, rcept_no, report_name, filed_at, kind="semiannual", reit="한화리츠"):
    disclosure = Disclosure(rcept_no=rcept_no, reit_id=loaded[reit], report_name=report_name, kind=kind, filed_at=filed_at)
    session.add(disclosure)
    session.commit()
    return disclosure


def test_the_latest_big_report_is_chosen_by_the_period_it_covers_not_by_the_filing_date(session, loaded):
    # 지난 기간의 사업보고서를 늦게 정정해 접수해도(접수일은 최근) 더 나중 기간의 보고서가 앞선다
    add_report(session, loaded, "20260515001091", "반기보고서 (2026.03)", date(2026, 5, 15))
    add_report(session, loaded, "20260608000343", "[기재정정]사업보고서 (2025.12)", date(2026, 6, 8), kind="annual")
    big = {t.rcept_no for t in corpus.select_targets(session, reit="한화") if t.kind in corpus.BIG_KINDS}
    assert big == {"20260921000222"}  # 2026.06 사업보고서가 가장 나중 기간
    session.execute(text("DELETE FROM disclosure WHERE rcept_no = '20260921000222'"))
    session.commit()
    big = {t.rcept_no for t in corpus.select_targets(session, reit="한화") if t.kind in corpus.BIG_KINDS}
    assert big == {"20260515001091"}, "접수일이 더 최근인 2025.12 정정 보고서가 아니라 2026.03 반기보고서"
    assert corpus.report_period("사업보고서 (2026.06)", None) == (2026, 6)
    assert corpus.report_period("반기보고서", date(2026, 3, 9)) == (2026, 3) and corpus.report_period("반기보고서", None) == (0, 0)


def chunk_owners(session):
    rows = session.execute(select(Disclosure.rcept_no, func.count(Chunk.id)).join(Chunk, Chunk.disclosure_id == Disclosure.id).group_by(Disclosure.rcept_no))
    return {rcept_no: n for rcept_no, n in rows}


def test_a_newer_report_replaces_the_older_periodic_reports_chunks_only_after_it_is_stored(session, loaded, tmp_path):
    out: list[str] = []
    bodies = {"20260921000222": BODY.format(name="사업"), "20260519800550": BODY.format(name="취득")}  # 한화리츠의 사업보고서와 부동산 취득 공시
    fetcher = make_fetcher(bodies, [])

    def run(**kwargs):
        select_args = kwargs.pop("select", {})
        targets = corpus.select_targets(session, reit="한화", **select_args)
        return corpus.run_index(session, EMBEDDER, targets, cache_dir=tmp_path, fetcher=fetcher, pause=0, out=out.append, **kwargs)

    session.execute(text("DELETE FROM chunk"))
    session.commit()
    run()
    assert set(chunk_owners(session)) >= {"20260921000222"}
    other_reit_chunks = session.scalar(select(func.count()).select_from(Chunk).where(Chunk.reit_id == loaded["롯데리츠"]))

    add_report(session, loaded, "20270321000999", "반기보고서 (2027.01)", date(2027, 3, 21))
    # 새 보고서를 받지 못하면(OpenDART 오류) 이전 보고서를 지우지 않는다
    _, failures = run()
    assert [t.rcept_no for t, _ in failures] == ["20270321000999"] and "20260921000222" in chunk_owners(session)
    # 둘 다 보라고 하면 둘 다 둔다
    bodies["20270321000999"] = BODY.format(name="반기")
    run(select={"reports_per_reit": 2})
    assert {"20260921000222", "20270321000999"} <= set(chunk_owners(session))
    # 이전 보고서는 이번 대상에서 빠지는 순간 치운다(새 보고서가 이미 색인돼 있어 건너뛰어도 마찬가지)
    done, _ = run()
    assert not done and "20260921000222" not in chunk_owners(session) and "20270321000999" in chunk_owners(session)
    assert any("지웠다" in line for line in out)
    # 다른 리츠와 짧은 공시의 조각은 건드리지 않는다
    assert session.scalar(select(func.count()).select_from(Chunk).where(Chunk.reit_id == loaded["롯데리츠"])) == other_reit_chunks


def test_pruning_never_runs_for_a_dry_run_a_partial_kind_run_or_a_limited_run(session, loaded, tmp_path):
    bodies = {r[1]: BODY.format(name=r[0]) for r in DISCLOSURES}
    bodies["20270321000999"] = BODY.format(name="반기")
    fetcher = make_fetcher(bodies, [])
    session.execute(text("DELETE FROM chunk"))
    session.commit()
    corpus.run_index(session, EMBEDDER, corpus.select_targets(session), cache_dir=tmp_path, fetcher=fetcher, pause=0, out=lambda s: None)
    assert "20260921000222" in chunk_owners(session)
    add_report(session, loaded, "20270321000999", "반기보고서 (2027.01)", date(2027, 3, 21))
    targets = corpus.select_targets(session)

    corpus.run_index(session, EMBEDDER, targets, dry_run=True, cache_dir=tmp_path, fetcher=fetcher, pause=0, out=lambda s: None)
    assert "20260921000222" in chunk_owners(session)  # 모의 실행은 저장도 삭제도 하지 않는다
    corpus.run_index(session, EMBEDDER, targets, prune=False, cache_dir=tmp_path, fetcher=fetcher, pause=0, out=lambda s: None)
    assert {"20260921000222", "20270321000999"} <= set(chunk_owners(session))  # 새 보고서는 들어갔지만 옛것은 그대로
    # --limit처럼 대상을 줄여 넘겨도, 줄이기 전 대상을 keep_ids로 주면 지켜야 할 보고서를 지우지 않는다
    both = corpus.select_targets(session, reports_per_reit=2)
    only_new = [t for t in both if t.rcept_no == "20270321000999"]
    corpus.run_index(session, EMBEDDER, only_new, rebuild=True, keep_ids={t.disclosure_id for t in both}, cache_dir=tmp_path, fetcher=fetcher, pause=0, out=lambda s: None)
    assert {"20260921000222", "20270321000999"} <= set(chunk_owners(session))

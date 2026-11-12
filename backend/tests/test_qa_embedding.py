"""문단 벡터: 시험용 HashEmbedder는 항상 돌리고, BGE-M3 ONNX 시험은 모델 파일이 없으면 건너뛴다."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

from app.qa import embedding
from app.qa.embedding import EMBEDDING_DIM, HashEmbedder, OnnxBgeM3, cosine, get_embedder, reset_embedder

BACKEND = Path(__file__).resolve().parents[1]
ONNX = OnnxBgeM3()
needs_model = pytest.mark.skipif(not ONNX.available(), reason="BGE-M3 모델이 없다(python -m app.qa.embedding download)")


def norm(vector):
    return math.sqrt(sum(v * v for v in vector))


def test_hash_vectors_have_1024_dimensions_and_unit_length():
    vectors = HashEmbedder().embed(["차입금 만기일", "임대료", "", "가", "a" * 5000])
    assert [len(v) for v in vectors] == [EMBEDDING_DIM] * 5
    assert all(abs(norm(v) - 1) < 1e-9 for v in vectors)


def test_hash_vectors_are_deterministic_and_ignore_case_and_spacing():
    embedder = HashEmbedder()
    assert embedder.embed(["Illini Tower 151호"]) == embedder.embed(["Illini Tower 151호"])
    assert embedder.embed(["Illini  Tower"]) == embedder.embed(["illini tower"])
    assert embedder.embed([]) == []


def test_hash_vectors_put_texts_that_share_characters_closer():
    a, b, c = HashEmbedder().embed(["차입금의 만기일은 2028년이다", "차입금 만기일", "임차인 보증금 반환"])
    assert cosine(a, b) > cosine(a, c)


def test_get_embedder_is_a_process_wide_singleton_and_honors_the_env(monkeypatch):
    monkeypatch.setenv("QA_EMBEDDER", "hash")
    reset_embedder()
    try:
        first = get_embedder()
        assert isinstance(first, HashEmbedder) and get_embedder() is first
        monkeypatch.setenv("QA_EMBEDDER", "onnx")
        reset_embedder()
        assert isinstance(get_embedder(), OnnxBgeM3)
    finally:
        reset_embedder()


def test_model_names_fit_the_chunk_column_and_differ_between_embedders():
    assert HashEmbedder.model_name != OnnxBgeM3().model_name
    assert len(HashEmbedder.model_name) <= 60 and len(OnnxBgeM3().model_name) <= 60


def test_importing_the_module_and_building_the_embedder_do_not_load_heavy_libraries():
    code = (
        "import sys\n"
        "from app.qa.embedding import OnnxBgeM3, HashEmbedder, get_embedder\n"
        "OnnxBgeM3(); HashEmbedder().embed(['x'])\n"
        "heavy = [m for m in ('numpy', 'onnxruntime', 'tokenizers') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=BACKEND)
    assert done.returncode == 0, done.stderr


def test_a_missing_model_raises_a_clear_error(tmp_path):
    with pytest.raises(embedding.ModelMissing, match="download"):
        OnnxBgeM3(tmp_path).embed(["x"])


def test_an_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        OnnxBgeM3(variant="int3")


@needs_model
def test_bge_m3_vectors_have_1024_dimensions_and_unit_length():
    vectors = ONNX.embed(["차입금 만기일", "", "x " * 2000])  # 빈 글과 512토큰이 넘는 글도 처리한다
    assert [len(v) for v in vectors] == [EMBEDDING_DIM] * 3
    assert all(abs(norm(v) - 1) < 1e-4 for v in vectors)


@needs_model
def test_bge_m3_puts_a_borrowing_maturity_query_closer_to_a_maturity_sentence_than_to_rent():
    query, good, rent, board = ONNX.embed(
        [
            "차입금 만기일",
            "차입금의 만기일은 2028년 10월 24일이며 만기일시상환 조건이다.",
            "임대료는 월 3천만원이며 임대차계약 기간은 2년이다.",
            "이사회는 감독이사 2인과 법인이사 1인으로 구성된다.",
        ]
    )
    assert cosine(query, good) > cosine(query, rent) + 0.1
    assert cosine(query, good) > cosine(query, board) + 0.1


@needs_model
def test_bge_m3_keeps_the_input_order_whatever_the_batching():
    texts = ["짧은 글", "긴 글 " * 120, "중간 길이의 글입니다. " * 10, "Illini Tower"]
    together = ONNX.embed(texts)
    alone = [ONNX.embed([t])[0] for t in texts]
    for i, vector in enumerate(together):
        # 길이 순으로 묶어 돌려도 결과는 입력 순서다. (int8은 활성값 범위를 배치마다 잡아서 같은 글도 0.98쯤으로만 같다)
        sims = [cosine(vector, other) for other in alone]
        assert sims.index(max(sims)) == i and sims[i] > 0.95

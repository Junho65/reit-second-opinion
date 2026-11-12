"""문단 벡터. BGE-M3 dense(1024차원, 길이 1로 정규화)를 CPU에서 ONNX Runtime으로 만든다.

- OnnxBgeM3: Hugging Face의 Xenova/bge-m3 ONNX를 쓴다. 기본은 int8(약 570MB)이고 처음 쓸 때 모델과 토크나이저를 읽는다.
  모델 파일은 `python -m app.qa.embedding download`로 backend/artifacts/bge-m3/ 에 받는다(이어받기 가능, 이 폴더는 git에 올리지 않는다).
  BGE-M3의 dense 벡터는 마지막 층 출력의 첫 토큰([CLS])을 L2 정규화한 것이다.
- HashEmbedder: 글자 2~3개 조각을 해시해 1024칸에 세는 시험용. 의존이 없고 같은 글이면 항상 같은 값이다(뜻은 담지 못한다).
- get_embedder(): 프로세스에서 하나만 만든다. QA_EMBEDDER=hash면 HashEmbedder를 쓴다.

API 이미지가 numpy 없이도 app.main을 가져올 수 있어야 하므로 numpy, onnxruntime, tokenizers는 OnnxBgeM3의 메서드 안에서만 읽는다.
"""
from __future__ import annotations

import argparse
import math
import os
import threading
import urllib.request
import zlib
from pathlib import Path
from typing import Callable, Protocol, Sequence

EMBEDDING_DIM = 1024
MAX_TOKENS = 512  # 이보다 긴 글은 뒤를 자른다(문단 조각은 보통 이보다 짧다)
REPO = "Xenova/bge-m3"
HF_URL = "https://huggingface.co/{repo}/resolve/main/{path}"
DEFAULT_VARIANT = "int8"
VARIANT_FILES = {
    "int8": "onnx/model_int8.onnx",
    "quantized": "onnx/model_quantized.onnx",
    "fp16": "onnx/model_fp16.onnx",
    "q4": "onnx/model_q4.onnx",
    "fp32": "onnx/model.onnx",  # 가중치가 model.onnx_data에 따로 있다(2.3GB)
}
EXTRA_FILES = {"fp32": ("onnx/model.onnx_data",)}
TOKENIZER_FILE = "tokenizer.json"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "bge-m3"


class Embedder(Protocol):
    model_name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """texts마다 1024차원, 길이 1인 벡터 하나. 순서는 입력과 같다."""
        ...


class ModelMissing(RuntimeError):
    """임베딩 모델 파일이 없다."""


def model_dir() -> Path:
    return Path(os.environ.get("QA_MODEL_DIR") or DEFAULT_MODEL_DIR)


# --- 시험용 ---------------------------------------------------------------------------------------------------------


class HashEmbedder:
    """글자 2~3개 조각을 해시해 1024칸에 세고 정규화한다. 글자가 많이 겹치는 글끼리 가깝게 나온다."""

    model_name = "hash-1024"

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        compact = "".join(text.lower().split())
        vector = [0.0] * self.dim
        for size in (2, 3):
            for i in range(len(compact) - size + 1):
                code = zlib.crc32(compact[i : i + size].encode("utf-8"))
                vector[code % self.dim] += 1.0 if (code >> 16) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:  # 빈 글이거나 한 글자뿐이다. 모두 같은 단위 벡터로 둔다.
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]


# --- BGE-M3 ---------------------------------------------------------------------------------------------------------


class OnnxBgeM3:
    """BGE-M3 dense 임베딩(CPU). 첫 embed 호출 때 모델을 연다."""

    def __init__(self, directory: Path | str | None = None, *, variant: str = DEFAULT_VARIANT, threads: int | None = None):
        if variant not in VARIANT_FILES:
            raise ValueError(f"모르는 변형: {variant} (가능: {', '.join(VARIANT_FILES)})")
        self.variant = variant
        self.model_name = f"bge-m3-{variant}"
        self.directory = Path(directory) if directory else model_dir()
        self.threads = threads or int(os.environ.get("QA_ONNX_THREADS") or 0) or None
        self.max_batch = 4  # CPU에서는 4개씩이 1개씩보다 2배 가까이, 16개씩보다도 빨랐다
        self.max_batch_tokens = 3000  # 한 배치의 (글 수 x 가장 긴 글의 토큰 수) 상한. 메모리와 속도를 같이 누른다
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names: list[str] = []
        self._output_name = "last_hidden_state"

    @property
    def model_path(self) -> Path:
        return self.directory / VARIANT_FILES[self.variant]

    def available(self) -> bool:
        return self.model_path.is_file() and (self.directory / TOKENIZER_FILE).is_file()

    def _load(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            if not self.available():
                raise ModelMissing(f"임베딩 모델이 없다({self.model_path}). `python -m app.qa.embedding download`로 받는다")
            import onnxruntime as ort
            from tokenizers import Tokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads or max(1, min(8, (os.cpu_count() or 4) - 2))  # 코어 몇 개는 남겨 둔다(8코어에서 6이 가장 빨랐다)
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])
            tokenizer = Tokenizer.from_file(str(self.directory / TOKENIZER_FILE))
            tokenizer.enable_truncation(max_length=MAX_TOKENS)
            names = [i.name for i in session.get_inputs()]
            outputs = [o.name for o in session.get_outputs()]
            self._input_names = [n for n in names if n in ("input_ids", "attention_mask")]
            self._output_name = "last_hidden_state" if "last_hidden_state" in outputs else outputs[0]
            self._tokenizer = tokenizer
            self._session = session

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        if not texts:
            return []
        self._load()
        tokenizer = self._tokenizer
        # 길이가 비슷한 글끼리 묶어야 패딩 낭비가 적다. 토큰 수로 정렬하고 원래 순서는 따로 기억한다.
        encodings = tokenizer.encode_batch([t if t.strip() else " " for t in texts])
        lengths = [len(enc.ids) for enc in encodings]
        order = sorted(range(len(texts)), key=lambda i: lengths[i])
        result: list[list[float] | None] = [None] * len(texts)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and end - start < self.max_batch and lengths[order[end]] * (end - start + 1) <= self.max_batch_tokens:
                end += 1
            batch = order[start:end]
            width = max(lengths[i] for i in batch)
            ids = np.ones((len(batch), width), dtype=np.int64)  # 1은 <pad>의 번호
            mask = np.zeros((len(batch), width), dtype=np.int64)
            for row, i in enumerate(batch):
                n = lengths[i]
                ids[row, :n] = encodings[i].ids[:n]
                mask[row, :n] = 1
            feeds = {"input_ids": ids, "attention_mask": mask}
            hidden = self._session.run([self._output_name], {k: v for k, v in feeds.items() if k in self._input_names})[0]
            cls = hidden[:, 0, :].astype(np.float32)
            cls /= np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
            for row, i in enumerate(batch):
                result[i] = cls[row].tolist()
            start = end
        return result  # type: ignore[return-value]


# --- 하나만 만들기 ----------------------------------------------------------------------------------------------------

_singleton: Embedder | None = None
_singleton_lock = threading.Lock()


def get_embedder() -> Embedder:
    """프로세스에서 하나. QA_EMBEDDER=hash면 시험용 HashEmbedder, 아니면 BGE-M3 int8."""
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = HashEmbedder() if os.environ.get("QA_EMBEDDER", "").strip().lower() == "hash" else OnnxBgeM3()
        return _singleton


def reset_embedder() -> None:
    """시험에서 환경 변수를 바꾼 뒤 다시 고르게 한다."""
    global _singleton
    with _singleton_lock:
        _singleton = None


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# --- 모델 내려받기 ----------------------------------------------------------------------------------------------------


def _remote_size(url: str) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("X-Linked-Size") or response.headers.get("Content-Length")
    return int(length) if length else None


def download_file(url: str, target: Path, *, progress: Callable[[str], None] = print, chunk: int = 1 << 20) -> Path:
    """target으로 받는다. 중간에 끊겨도 target.part에서 이어받고, 다 받은 뒤 크기가 맞을 때만 이름을 바꾼다."""
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = _remote_size(url)
    if target.is_file() and (expected is None or target.stat().st_size == expected):
        return target
    part = target.with_name(target.name + ".part")
    for attempt in range(1, 9):
        have = part.stat().st_size if part.is_file() else 0
        if expected is not None and have == expected:
            break
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if have and response.status != 206:  # 서버가 이어받기를 받아 주지 않으면 처음부터
                    have = 0
                with part.open("ab" if have else "wb") as out:
                    done = have
                    last = 0
                    while True:
                        block = response.read(chunk)
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if done - last >= 50 * chunk:
                            last = done
                            progress(f"  {target.name}: {done / 1e6:,.0f} / {(expected or 0) / 1e6:,.0f} MB")
        except Exception as exc:  # 끊김, 시간 초과: 이어받아 다시 시도
            progress(f"  {target.name}: 끊겼다({type(exc).__name__}), 이어받는다 ({attempt}/8)")
            continue
        if expected is None or part.stat().st_size >= expected:
            break
        progress(f"  {target.name}: 서버가 중간에 닫았다, 이어받는다 ({attempt}/8)")
    size = part.stat().st_size if part.is_file() else 0
    if expected is not None and size != expected:
        raise ModelMissing(f"{target.name}: 받은 크기 {size}가 기대한 {expected}와 다르다")
    part.replace(target)
    return target


def download_model(variant: str = DEFAULT_VARIANT, directory: Path | str | None = None, *, progress: Callable[[str], None] = print) -> Path:
    """토크나이저와 모델 파일을 받아 모델 파일 경로를 돌려준다."""
    if variant not in VARIANT_FILES:
        raise ValueError(f"모르는 변형: {variant} (가능: {', '.join(VARIANT_FILES)})")
    base = Path(directory) if directory else model_dir()
    for path in (TOKENIZER_FILE, "config.json", VARIANT_FILES[variant], *EXTRA_FILES.get(variant, ())):
        progress(f"받는 중: {path}")
        download_file(HF_URL.format(repo=REPO, path=path), base / path, progress=progress)
    return base / VARIANT_FILES[variant]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.qa.embedding", description="BGE-M3 ONNX 모델 내려받기와 점검")
    sub = parser.add_subparsers(dest="command", required=True)
    down = sub.add_parser("download", help="backend/artifacts/bge-m3/ 로 모델과 토크나이저를 받는다")
    down.add_argument("--variant", default=DEFAULT_VARIANT, choices=sorted(VARIANT_FILES))
    check = sub.add_parser("check", help="모델을 열어 벡터 하나를 만들어 본다")
    check.add_argument("--variant", default=DEFAULT_VARIANT, choices=sorted(VARIANT_FILES))
    args = parser.parse_args(argv)
    if args.command == "download":
        print(download_model(args.variant))
        return 0
    embedder = OnnxBgeM3(variant=args.variant)
    vector = embedder.embed(["차입금 만기일"])[0]
    print(f"{embedder.model_name}: {len(vector)}차원, 길이 {math.sqrt(sum(v * v for v in vector)):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""API 키 같은 비밀 값을 읽는다.

환경 변수가 먼저고, 없으면 저장소 루트의 .env를 읽는다. 컨테이너에서는 compose가 환경 변수로 넘겨 주고,
호스트에서 수집 명령(python -m app.benchmarks 등)을 돌릴 때는 .env를 읽는다. 값은 로그나 오류 문구에 싣지 않는다.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


class MissingKey(RuntimeError):
    pass


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = _LINE.match(line)
        if not match:
            continue
        name, value = match.groups()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[name] = value
    return values


def get_key(name: str, *, env_file: Path | None = None) -> str:
    value = os.environ.get(name) or read_env_file(env_file or ENV_FILE).get(name, "")
    if not value:
        raise MissingKey(f"{name}이(가) 없다. 환경 변수나 .env에 넣어 달라")
    return value

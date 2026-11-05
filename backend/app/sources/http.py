"""외부 API 호출의 공통 부분. 주소에 키가 들어가므로 오류 문구에는 주소를 싣지 않는다."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

Params = Mapping[str, str | int]
Fetch = Callable[[str, Params], bytes]  # (주소, 쿼리) -> 응답 본문. 테스트는 이 자리에 가짜를 넣는다.


class SourceError(RuntimeError):
    """외부 자료를 읽지 못했다(네트워크, 인증, 응답 형식)."""


TRANSIENT_STATUS = {500, 502, 503, 504}


def fetch(url: str, params: Params | None = None, *, timeout: float = 60, attempts: int = 3, pause: float = 2.0) -> bytes:
    """GET. 서버 일시 오류(5xx)와 네트워크 끊김은 pause초씩 늘려 가며 attempts번까지 다시 시도한다."""
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    host = urlsplit(url).netloc
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(full, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in TRANSIENT_STATUS and attempt < attempts:
                time.sleep(pause * attempt)
                continue
            raise SourceError(f"{host} 응답 오류 {exc.code}") from None
        except Exception as exc:  # 주소(키 포함)가 담긴 원래 예외는 넘기지 않는다
            if attempt < attempts:
                time.sleep(pause * attempt)
                continue
            raise SourceError(f"{host} 요청 실패({type(exc).__name__})") from None
    raise AssertionError("unreachable")


def fetch_json(fetcher: Fetch, url: str, params: Params | None = None) -> Any:
    raw = fetcher(url, params or {})
    try:
        return json.loads(raw)
    except ValueError:
        raise SourceError(f"{urlsplit(url).netloc} 응답이 JSON이 아니다") from None

"""Q&A 시험용 가짜 Anthropic 클라이언트. 미리 정한 응답을 차례로 돌려주고, 받은 요청을 기록한다."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def tool_use(name: str, input: dict[str, Any], id: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def reply(*blocks: Any, stop: str | None = None, input_tokens: int = 1000, output_tokens: int = 200, cache_read: int = 0, cache_write: int = 0) -> SimpleNamespace:
    if stop is None:
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage, stop_details=None)


class _Stream:
    def __init__(self, message: Any):
        self._message = message

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def get_final_message(self) -> Any:
        return self._message


class FakeClient:
    """FakeClient(reply, reply, ...)의 reply가 예외면 그 예외를 던진다. calls에 요청 인자가 남는다."""

    def __init__(self, *script: Any):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **params: Any) -> _Stream:
        # 호출 뒤에 messages 목록이 늘어나므로 그 시점의 길이를 따로 적어 둔다
        self.calls.append({**params, "n_messages": len(params["messages"])})
        if not self.script:
            raise AssertionError("준비한 응답보다 많이 불렀다")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _Stream(item)

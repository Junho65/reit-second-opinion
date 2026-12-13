"""모델을 부르는 두 방법. 둘 다 같은 모양(Result)을 돌려주고, 추출 흐름(run.py)은 어느 쪽인지 모른다.

- api(기본): Anthropic API를 키(ANTHROPIC_API_KEY)로 직접 부른다. 크레딧이 차감된다.
- claude-code: `claude -p`를 하위 프로세스로 실행한다. 실행하는 사람의 Claude 구독(Claude Code 사용량)으로 처리되고 API 크레딧을 쓰지 않는다.
  개발자가 공시를 한꺼번에 다시 읽을 때만 쓰는 선택지이고, 서버(API 이미지)는 이 방법을 쓰지 않는다.
  인증은 `claude setup-token`으로 만든 토큰(.env의 CLAUDE_CODE_OAUTH_TOKEN)이나 `claude auth login`으로 한 로그인이다.
  도구를 모두 끄고(--tools "") 설정, MCP, 슬래시 명령도 읽지 않아서, 공시 원문에 지시문이 섞여 있어도 모델이 할 수 있는 일은 JSON으로 답하는 것뿐이다.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import ValidationError

from app.config import get_key
from app.extraction.schema import Extraction

DEFAULT_API_MODEL = "claude-opus-5-5"
DEFAULT_CLI_MODEL = "sonnet"  # 구독 사용량을 아끼려고 한 단계 가벼운 모델. EXTRACTION_MODEL이나 --model로 바꾼다
SETUP_HINT = "Claude Code 로그인이 필요하다. `claude setup-token`으로 토큰을 만들어 .env에 CLAUDE_CODE_OAUTH_TOKEN=토큰 을 넣어 달라"


class Fatal(RuntimeError):
    """계속해도 같은 오류가 날 일(인증, 사용량 한도, 크레딧, 모델 이름). 실행을 멈춘다."""


class Transient(RuntimeError):
    """이번 공시만 실패한 일(연결 끊김, 시간 초과). 실패로 남기고 다음 실행에서 다시 시도한다."""


@dataclass
class Result:
    parsed: Extraction | None  # 모델이 모양대로 답했으면 그 값, 못 했으면 None
    stop_reason: str | None
    usage: dict[str, Any]


class ApiBackend:
    """Anthropic API(SDK)로 부른다. client는 anthropic.Anthropic이거나 같은 .messages.parse를 가진 것."""

    def __init__(self, client: Any, model: str = DEFAULT_API_MODEL):
        self.client, self.model = client, model
        self.label = f"api:{model}"

    @classmethod
    def from_env(cls, model: str = DEFAULT_API_MODEL) -> "ApiBackend":
        import anthropic

        return cls(anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY")), model)

    def extract(self, *, system: str, user: str) -> Result:
        import anthropic

        try:
            response = self.client.messages.parse(
                model=self.model,
                max_tokens=16000,  # 생각(thinking) 토큰도 여기에 들어간다
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=Extraction,
                output_config={"effort": "medium"},
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError, anthropic.BadRequestError) as exc:
            raise Fatal(f"{type(exc).__name__}: {getattr(exc, 'message', exc)}") from exc
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            raise Transient(f"{type(exc).__name__}: {getattr(exc, 'message', exc)}") from exc
        usage = getattr(response, "usage", None)
        return Result(
            parsed=getattr(response, "parsed_output", None),
            stop_reason=getattr(response, "stop_reason", None),
            usage={"input_tokens": int(getattr(usage, "input_tokens", 0) or 0), "output_tokens": int(getattr(usage, "output_tokens", 0) or 0)},
        )


def find_claude() -> str:
    """claude 실행 파일. CLAUDE_BIN, PATH, Claude 데스크톱 앱이 깔아 둔 것 순으로 찾는다."""
    explicit = os.environ.get("CLAUDE_BIN")
    if explicit:
        return explicit
    found = shutil.which("claude")
    if found:
        return found
    pattern = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Claude-Data", "*", "claude-code", "*", "*", "claude.exe")

    def version(path: str) -> tuple[int, ...]:
        match = re.search(r"claude-code[\\/]([\d.]+)[\\/]", path)
        return tuple(int(part) for part in match.group(1).split(".")) if match else ()

    candidates = sorted(glob.glob(pattern), key=version)
    if not candidates:
        raise Fatal("claude 실행 파일을 찾지 못했다. Claude Code를 설치하거나 CLAUDE_BIN에 경로를 넣어 달라")
    return candidates[-1]


# 앱이나 다른 Claude Code 세션이 정해 둔 값을 하위 프로세스가 물려받으면 그쪽 인증 경로를 따라가려다 실패한다. 또 ANTHROPIC_API_KEY가
# 남아 있으면 구독이 아니라 API 크레딧으로 처리되므로 모두 뺀다.
_INHERITED = re.compile(r"(CLAUDE_CODE|CLAUDECODE|CLAUDE_AGENT|CLAUDE_PID|CLAUDE_PREVIEW|ANTHROPIC_|USE_LOCAL|USE_STAGING)")
_FATAL_TEXT = re.compile(r"authenticat|log ?in|oauth|api key|usage limit|limit reached|rate limit|credit|subscription|not logged", re.I)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class ClaudeCodeBackend:
    """`claude -p`를 하위 프로세스로 실행해 구독 사용량으로 처리한다."""

    def __init__(self, model: str = DEFAULT_CLI_MODEL, *, token: str | None = None, claude_bin: str | None = None, runner: Runner = subprocess.run, timeout: int = 300):
        self.model, self.token, self.claude_bin, self.runner, self.timeout = model, token, claude_bin, runner, timeout
        self.label = f"claude-code:{model}"

    @classmethod
    def from_env(cls, model: str = DEFAULT_CLI_MODEL) -> "ClaudeCodeBackend":
        try:
            token = get_key("CLAUDE_CODE_OAUTH_TOKEN")
        except Exception:  # noqa: BLE001  토큰이 없으면 `claude auth login`으로 한 로그인을 쓴다
            token = None
        return cls(model, token=token)

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not _INHERITED.match(k)}
        if self.token:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = self.token
        return env

    def _args(self, system: str) -> list[str]:
        return [
            self.claude_bin or find_claude(), "-p", "--output-format", "json", "--model", self.model,
            "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
            "--system-prompt", system, "--json-schema", json.dumps(Extraction.model_json_schema()),
        ]

    def extract(self, *, system: str, user: str) -> Result:
        try:
            done = self.runner(
                self._args(system), input=user, capture_output=True, text=True, encoding="utf-8", cwd=tempfile.gettempdir(), timeout=self.timeout, env=self._env()
            )
        except subprocess.TimeoutExpired as exc:
            raise Transient(f"claude -p가 {self.timeout}초 안에 끝나지 않았다") from exc
        except OSError as exc:
            raise Fatal(f"claude를 실행하지 못했다: {exc}") from exc
        try:
            data = json.loads(done.stdout)
        except ValueError as exc:
            raise Transient(f"claude -p 출력을 읽지 못했다(종료 코드 {done.returncode}): {(done.stderr or done.stdout)[:200]}") from exc

        text = str(data.get("result") or "")
        if data.get("is_error"):
            if _FATAL_TEXT.search(text):
                raise Fatal(f"{text[:200]} — {SETUP_HINT}")
            raise Transient(text[:200] or "claude -p 오류")
        usage = data.get("usage") or {}
        used = {
            "input_tokens": int(usage.get("input_tokens", 0) or 0) + int(usage.get("cache_read_input_tokens", 0) or 0) + int(usage.get("cache_creation_input_tokens", 0) or 0),
            "output_tokens": int(usage.get("output_tokens", 0) or 0),
        }
        payload = data.get("structured_output")
        if payload is None:  # 구조화 출력 칸이 없으면 본문에서 JSON을 꺼낸다
            body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
            try:
                payload = json.loads(body)
            except ValueError:
                return Result(None, "invalid_output", used)
        try:
            return Result(Extraction.model_validate(payload), data.get("stop_reason"), used)
        except ValidationError:
            return Result(None, "invalid_output", used)


def make_backend(name: str, model: str | None = None):
    if name == "api":
        return ApiBackend.from_env(model or DEFAULT_API_MODEL)
    return ClaudeCodeBackend.from_env(model or DEFAULT_CLI_MODEL)


__all__ = ["ApiBackend", "ClaudeCodeBackend", "Fatal", "Result", "Transient", "find_claude", "make_backend"]

"""POST /qa: 질문 하나에 근거와 함께 답한다(SSE). GET /qa/status: 켜져 있는지, 색인 규모, 오늘 쓴 비용.

요청: {"question": "...", "reit_id": 15|null, "history": [{"question": "...", "answer": "..."}]}. history는 없어도 된다.
history는 같은 대화의 앞선 질문과 답(오래된 것부터)이다. 가장 최근 3개만 쓰고, 질문은 500자, 답은 1,500자에서 자른다.
이벤트 형식은 app/qa/__init__.py에 있다. 답을 만드는 일은 app/qa/agent.py가 한다.
인증이 없다. 공개하기 전에는 로그인 뒤에 두고, 그전까지는 하루 비용 한도(QA_DAILY_COST_CAP_USD)가 지출을 막는다.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import MissingKey, get_key
from app.db import get_engine
from app.models import Chunk
from app.qa import agent

log = logging.getLogger(__name__)
router = APIRouter(prefix="/qa", tags=["qa"])

SessionFactory = Callable[[], AbstractContextManager[Session]]


def get_session_factory() -> SessionFactory:
    """스트림이 끝날 때까지 세션이 열려 있어야 해서, 요청 의존성 대신 스트림 안에서 세션을 직접 연다. 테스트는 이 자리에 시험 DB를 넣는다."""
    return lambda: Session(get_engine())


def api_key() -> str | None:
    """환경 변수가 먼저, 없으면 .env(호스트에서 직접 띄울 때). 값은 어디에도 싣지 않는다."""
    try:
        return get_key("ANTHROPIC_API_KEY")
    except MissingKey:
        return None


@lru_cache(maxsize=1)
def _anthropic_client(key: str) -> Any:
    import anthropic

    return anthropic.Anthropic(api_key=key)  # 재시도와 시간 제한은 SDK 기본값


def get_client() -> Any:
    key = api_key()
    if not key:
        raise HTTPException(503, "Q&A가 꺼져 있다: ANTHROPIC_API_KEY가 없다.")
    return _anthropic_client(key)


def get_embedder_dep() -> Any:
    from app.qa.embedding import get_embedder

    return get_embedder()


class HistoryTurn(BaseModel):
    """앞선 질문과 답 한 쌍. 화면이 보내는 값이라 길면 자르기만 하고 거절하지 않는다(모양이 틀리면 422)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str
    answer: str

    @field_validator("question")
    @classmethod
    def _cut_question(cls, value: str) -> str:
        return value[: agent.HISTORY_QUESTION_CHARS]

    @field_validator("answer")
    @classmethod
    def _cut_answer(cls, value: str) -> str:
        return value[: agent.HISTORY_ANSWER_CHARS]


class AskBody(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # 공백만 보낸 질문이 길이 검사를 지나 모델 호출까지 가지 않게 한다

    question: str = Field(min_length=2, max_length=500)
    reit_id: int | None = None
    history: list[HistoryTurn] = Field(default_factory=list)  # 오래된 것부터. 가장 최근 몇 개만 쓴다

    @field_validator("history")
    @classmethod
    def _keep_recent(cls, value: list[HistoryTurn]) -> list[HistoryTurn]:
        return value[-agent.MAX_HISTORY_TURNS :]


class QaStatus(BaseModel):
    enabled: bool
    chunks: int
    reits: int
    model: str
    daily_cost_cap_usd: float
    spent_today_usd: float


def _sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")


@router.get("/status", response_model=QaStatus)
def status(factory: SessionFactory = Depends(get_session_factory)) -> QaStatus:
    config = agent.Config.from_env()
    with factory() as session:
        chunks = session.scalar(select(func.count()).select_from(Chunk)) or 0
        reits = session.scalar(select(func.count(func.distinct(Chunk.reit_id)))) or 0
        spent = agent.spent_today(session)
    return QaStatus(
        enabled=api_key() is not None and chunks > 0,
        chunks=chunks,
        reits=reits,
        model=config.model,
        daily_cost_cap_usd=config.daily_cap_usd,
        spent_today_usd=round(spent, 4),
    )


@router.post("")
def ask(
    body: AskBody,
    factory: SessionFactory = Depends(get_session_factory),
    client: Any = Depends(get_client),
    embedder: Any = Depends(get_embedder_dep),
) -> StreamingResponse:
    config = agent.Config.from_env()

    def stream() -> Iterator[bytes]:
        with factory() as session:
            try:
                history = [(turn.question, turn.answer) for turn in body.history]
                for event in agent.answer(session, body.question, reit_id=body.reit_id, history=history, client=client, embedder=embedder, config=config):
                    yield _sse(event)
            except Exception:  # noqa: BLE001  answer()가 잡지 못한 오류도 스트림은 정상으로 닫는다
                log.exception("POST /qa 처리 중 예기치 못한 오류")
                yield _sse({"type": "error", "message": "답을 만드는 중 오류가 났다. 잠시 뒤에 다시 물어봐 주세요."})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

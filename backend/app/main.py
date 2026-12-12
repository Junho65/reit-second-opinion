import os

from fastapi import FastAPI

from app.routes import graph, qa, refinancing, valuation

_OFF = {"0", "false", "off", "no"}


def docs_enabled() -> bool:
    """API 문서(/docs, /redoc, /openapi.json)를 열지. 로컬 개발은 기본으로 열고, 운영은 API_DOCS=0으로 닫는다."""
    return os.environ.get("API_DOCS", "1").strip().lower() not in _OFF


def create_app() -> FastAPI:
    """앱을 만든다. 문서 공개 여부는 만들 때의 API_DOCS로 정한다(테스트는 환경 변수를 바꿔 새로 만든다)."""
    docs = docs_enabled()
    app = FastAPI(
        title="리츠 세컨드 오피니언",
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.include_router(valuation.router)
    app.include_router(refinancing.router)
    app.include_router(graph.router)
    app.include_router(qa.router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

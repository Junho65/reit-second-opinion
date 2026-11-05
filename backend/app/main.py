from fastapi import FastAPI

from app.routes import graph, refinancing, valuation

app = FastAPI(title="리츠 세컨드 오피니언")
app.include_router(valuation.router)
app.include_router(refinancing.router)
app.include_router(graph.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

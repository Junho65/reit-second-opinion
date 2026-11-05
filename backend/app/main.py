from fastapi import FastAPI

from app.routes import valuation

app = FastAPI(title="리츠 세컨드 오피니언")
app.include_router(valuation.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

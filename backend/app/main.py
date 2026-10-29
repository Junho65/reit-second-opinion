from fastapi import FastAPI

app = FastAPI(title="리츠 세컨드 오피니언")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

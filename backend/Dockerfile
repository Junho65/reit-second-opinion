# api: GET /valuation 등 요청을 받는 서버. 번들로 계산하는 배치(pandas, scipy)는 넣지 않아 이미지가 작다.
# 근거 Q&A가 질문을 벡터로 바꾸려고 onnxruntime, tokenizers(와 numpy)만 더한다(requirements-qa.txt). 모델 파일은 이미지에 넣지 않고
# QA_MODEL_DIR(compose에서는 ./backend/artifacts/bge-m3)로 붙인다.
FROM python:3.12-slim AS api

WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt requirements-qa.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-qa.txt

COPY alembic.ini .
COPY alembic ./alembic
COPY app ./app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# batch: 학습된 번들로 편입 자산의 추정 가치를 계산해 valuation_cache에 넣는다.
#   docker run --rm -e DATABASE_URL=... -v <번들 폴더>:/srv/artifacts:ro <이미지> --bundle /srv/artifacts/<번들>.json
FROM api AS batch

COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt

ENTRYPOINT ["python", "-m", "app.valuation_batch"]
CMD ["--help"]

# 리츠 세컨드 오피니언

상장리츠가 편입한 건물의 가치를 독립 모델로 추정해 매입가와 비교하고, 만기 차입을 현재 금리로 차환할 때의 배당 범위와 지분 구조를 보여 주는 웹 서비스. 풀스택 수업 프로젝트(기획서: 같은 과목 폴더의 `중간고사`).

## 구성

| 폴더 | 내용 |
|---|---|
| `backend/` | FastAPI. `app/engine/refinancing.py`가 차환 후 배당 계산 엔진(순수 계산, 테스트 포함) |
| `frontend/` | React(Vite). 개발 서버가 `/api/*`를 백엔드로 넘긴다 |
| `docker-compose.yml` | 로컬 Postgres 16(pgvector), Neo4j 5, 백엔드 |

## 실행

```bash
cp .env.example .env          # 값을 채운다(.env는 git에 올리지 않음)
docker compose up -d postgres neo4j
```

백엔드:

```bash
cd backend
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Linux/macOS는 .venv/bin/python
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m uvicorn app.main:app --reload
```

프런트엔드:

```bash
cd frontend
npm install
npm run dev
```

## 상태

- 차환 후 배당 엔진: 기획서 예시 화면(이지스레지던스리츠)의 결과를 테스트로 재현
- 가치 모델, 데이터 적재, 수집 에이전트, 지분 그래프: 아직 없음

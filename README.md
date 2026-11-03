# 리츠 세컨드 오피니언

상장리츠가 편입한 건물의 가치를 독립 모델로 추정해 매입가와 비교하고, 만기 차입을 현재 금리로 차환할 때의 배당 범위와 지분 구조를 보여 주는 웹 서비스. 풀스택 수업 프로젝트(기획서: 같은 과목 폴더의 `중간고사`).

## 구성

| 폴더 | 내용 |
|---|---|
| `backend/` | FastAPI. `app/engine/refinancing.py`가 차환 후 배당 계산 엔진(순수 계산, 테스트 포함), `app/model/`이 milleans에서 복사한 가치 모델(`app/model/VENDORED.md`에 출처와 변경점) |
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

DB 마이그레이션(Postgres가 떠 있어야 함):

```bash
cd backend
.venv/Scripts/python -m alembic upgrade head      # 테이블 생성
.venv/Scripts/python -m alembic downgrade base    # 모두 되돌리기
```

모델(`app/models.py`)을 고치면 `alembic revision --autogenerate -m "설명"`으로 새 마이그레이션을 만들고 내용을 확인한다. Postgres가 없으면 마이그레이션 테스트 4개는 건너뛴다(CI는 Postgres를 띄워 반드시 실행).

데이터 적재(milleans에 모아 둔 학습 표본과 차입 자료를 DB로. 같은 명령을 다시 실행해도 중복되지 않는다):

```bash
cd backend
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m app.ingest all          # samples | debts | all
.venv/Scripts/python -m app.ingest all --source-dir C:/pywork/milleans/data
```

- 표본: 국내와 미국만 적재(`sample`). 거래, 감정평가, 매물 호가는 `deal_type`으로 구분하고 모델 변수는 `features`에 원본 열 이름 그대로 저장
- 차입: `debt`에 대출과 사채를 적재하고 리츠는 `reit`에 이름으로 만든다. 종목코드와 고유번호는 아직 비어 있다(OpenDART로 채울 예정)

프런트엔드:

```bash
cd frontend
npm install
npm run dev
```

## 상태

- 차환 후 배당 엔진: 기획서 예시 화면(이지스레지던스리츠)의 결과를 테스트로 재현
- DB 스키마: 7개 테이블(reit, disclosure, sample, asset, debt, valuation_cache, refi_cache) 마이그레이션 `0001`. Postgres 16 + pgvector에 적용하고 마이그레이션 테스트 통과(로컬 Postgres는 호스트 포트 5433)
- 데이터 적재: 표본 729행(국내 473, 미국 256), 차입 357건(2026-10-29에는 361건이었고 그 뒤 milleans의 차입 자료가 갱신됨), 리츠 23곳을 개발 DB에 적재. 원본에 통화가 빈 국내 8건은 KRW로 채워 넣는다
- 가치 모델: milleans의 builder's model을 `backend/app/model/`로 복사(Django 없이 import). 한화빌딩 제외 재학습 추정 6,638억 원(663,836,101,904.6378원)을 milleans와 같게 재현하고 테스트로 고정. 한국 행의 학습(`fit`)은 철도 데이터가 있는 곳에서만 되고, 이 복사본은 학습된 spec으로 추정만 한다. 수치를 낸 환경과 같은 numpy, pandas, scipy 버전으로 고정(`requirements-model.txt`)
- 수집 에이전트, 지분 그래프, 가치 모델 API: 아직 없음

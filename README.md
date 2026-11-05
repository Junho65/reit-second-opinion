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

편입가 검증(가치 모델). 학습은 철도 데이터가 있는 PC에서, 계산과 API는 어디서든:

```bash
# 1) milleans PC(milleans venv): 학습하고 번들을 만든다. --exclude-ids는 편입가를 검증할 자산의 표본 id(학습에서 뺀다). 약 25분
python backend/tools/train_bundle.py --out backend/artifacts/kr-2026-11-05.json --exclude-ids 624

# 2) 번들로 asset.sample_id가 연결된 자산의 추정 가치를 계산해 valuation_cache에 넣는다
cd backend
.venv/Scripts/python -m app.valuation_batch --bundle artifacts/kr-2026-11-05.json
```

- 번들(`artifacts/`는 git에 올리지 않음)은 학습된 spec, 5겹 교차검증 오차(추정 범위와 편입가의 위치를 만든다), 모든 국내 행의 철도 접근도를 담는다. 철도 접근도는 학습 때의 감쇠 모수에 묶여 있어서 AWS에서는 다시 계산하지 않고 번들에서 읽는다
- 번들이 학습에서 뺀 자산만 추정한다(학습에 들어간 행을 추정하면 표본 안 값이라 검증이 되지 않는다). 학습 표본과 연결되지 않은 자산은 특성 자료가 없어 건너뛴다
- 컨테이너: `backend/Dockerfile`은 두 이미지다. `api`(310MB, 요청을 받는 서버, numpy와 pandas 없음)와 `batch`(931MB, 번들로 계산). `docker compose up -d backend`로 API를, `BUNDLE=kr-2026-11-05.json docker compose --profile batch run --rm valuation-batch`로 계산을 돌린다(번들은 `backend/artifacts/`에 둔다). 리눅스 컨테이너에서 계산해도 한화빌딩 추정이 Windows와 같은 값(663,836,101,904.64원)으로 나온다
- API: `GET /valuation`(리츠 이름으로 거르려면 `?reit=한화리츠`), `GET /valuation/{asset_id}`. 추정, 범위(추정 x exp(±FSD)), 편입가, 편입가의 위치, 범위 밖이면 "추가 확인 필요"

차환 후 배당. 기준금리와 시장 입력을 받아 두고 계산해 `refi_cache`에 넣는다(API는 이 표만 읽는다). 외부 호출에는 `.env`의 키가 필요하다(`ECOS_KEY`, `OPENDART_API_KEY`, `DATA_GO_KR_KEY`):

```bash
cd backend
.venv/Scripts/python -m app.benchmarks     # 기준금리(ECOS: CD 91일, 국고채 3년과 5년) 일별 값, 2017년부터
.venv/Scripts/python -m app.market         # 리츠별 종가, 상장주식수(공공데이터포털)와 최근 주당 배당(OpenDART)
.venv/Scripts/python -m app.refi_batch     # 금리 -1, 0, +1%p 시나리오별 연 이자 증가와 배당 범위
```

- 규칙(기획서 산식): 공시 차입 중 1년 안에 만기인 것을 `기준금리 + 가산금리`로 재조달한다고 본다. 가산금리는 공시된 값이 있으면 그 값, 없으면 같은 유형 공시 차입의 16~84% 분위 범위(표본이 5건 미만이면 그 리츠의 같은 종류 차입 기준, 그것도 없으면 계산에서 뺀다). 고정금리 차입은 가산금리가 공시돼 있지 않아 `금리 - 차입일 기준금리`로 거꾸로 구해 표본으로만 쓴다. 대출은 CD 91일, 사채는 국고채 3년을 기준으로 한다
- 계산에 못 넣은 차입은 이유와 함께 화면에 보여 준다: 만기 불명, 현재 금리 불명, 연결 대상이 아닌 차입(귀속 지분율이 필요, 지분 그래프를 만들면 반영), 외화 차입(현지 기준금리 미연결)
- 최근 배당이 직전 기 배당의 3배를 넘으면 일회성으로 보고 배당 환산에서 빼고(이자 증가는 계산), 연 환산 수익률이 20%를 넘으면 경고한다. 주기(연 1, 2, 4회)는 결산일 간격으로 추정한다
- 이 세 명령은 numpy 없이 돌아서 `api` 이미지에서도 실행할 수 있다. API: `GET /refinancing`(`?reit=한화리츠`), `GET /refinancing/{reit_id}`

운영 배포(EC2 한 대, compose): `docker-compose.prod.yml`과 `deploy/README.md`. Postgres, 마이그레이션, API, 화면(Caddy, 도메인을 주면 HTTPS)이 한 번에 뜨고 DB와 API는 밖에 열리지 않는다. 학습은 하지 않고 로컬에서 계산한 DB를 `deploy/backup.sh`, `deploy/restore.sh`로 올린다.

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
- 편입가 검증: 번들(`tools/train_bundle.py`) -> `python -m app.valuation_batch` -> valuation_cache -> `GET /valuation` -> 프런트엔드 카드(추정 범위 막대 위에 추정, 감정가, 편입가). 편입 자산 목록(asset)을 공시에서 채우는 일은 아직 없다
- 차환 후 배당: `benchmark_rate`, `reit_market` 표와 마이그레이션 `0004`. ECOS 기준금리, 공공데이터포털 종가와 주식 수, OpenDART 주당 배당을 받아 `refi_cache`에 시나리오별로 계산하고 `GET /refinancing`과 프런트엔드 카드(현재 배당과 차환 후 범위 막대, 시나리오 표, 가정과 뺀 차입)로 보여 준다. 개발 DB 기준 리츠 21곳을 계산했다(차입 자료가 없는 2곳 제외). 차입 목록의 공시 기준일이 리츠마다 다르고 일부는 오래됐으며(예: 이지스레지던스리츠 2025-12-31), 기획서 예시 화면의 값은 엔진 테스트로만 재현된다
- 수집 에이전트, 지분 그래프, Q&A: 아직 없음

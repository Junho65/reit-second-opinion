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
- 계산에 못 넣은 차입은 이유와 함께 화면에 보여 준다: 만기 불명, 현재 금리 불명, 연결 대상이 아닌 차입(귀속 지분율이 필요. 지분 그래프의 실질 지분은 아직 넘기지 않음), 외화 차입(현지 기준금리 미연결)
- 최근 배당이 직전 기 배당의 3배를 넘으면 일회성으로 보고 배당 환산에서 빼고(이자 증가는 계산), 연 환산 수익률이 20%를 넘으면 경고한다. 주기(연 1, 2, 4회)는 결산일 간격으로 추정한다
- 이 세 명령은 numpy 없이 돌아서 `api` 이미지에서도 실행할 수 있다. API: `GET /refinancing`(`?reit=한화리츠`), `GET /refinancing/{reit_id}`

공시 수집(OpenDART). 리츠 전용 표준 서식 공시를 받아 편입 자산과 최신 배당을 채운다. 순서는 `app.benchmarks` -> `app.market` -> `app.filings` -> `app.refi_batch`:

```bash
.venv/Scripts/python -m app.filings            # 공시 목록, 표준 서식 원문 파싱, asset과 최근 배당 갱신. 다시 실행해도 된다
.venv/Scripts/python -m app.filings --reit 한화리츠 --since 2026-01-01
.venv/Scripts/python -m app.filings --retry-errors   # 서식을 못 읽어 오류로 남은 공시를 파서를 고친 뒤 다시 읽는다
```

- 공시 목록은 리츠에 쓸모 있는 종류(자금차입, 부동산 취득과 처분, 금전배당 결정, 사업·반기·분기보고서, 주요사항보고서 등)만 `disclosure`에 저장하고 접수번호와 원문 링크를 남긴다
- 읽는 서식은 셋이다. `부동산투자회사 부동산 취득`은 물건명, 주소, 취득가액, 취득예정일을 읽어 `asset`을 채운다(한 공시에 물건이 여럿이면 취득가액을 나눌 수 없어 건너뛴다). `금전배당 결정`은 1주당 배당금, 배당기준일, 배당 주기 문구를 읽어 사업보고서보다 새로우면 `reit_market`의 최근 배당을 갱신한다. `자금차입`은 차입금액, 차입일, 상환일, 목적만 읽는다(차입일과 상환일을 `-`로 비워 두고 기타 사항에 "대출기간: 차입일로부터 3년" 식으로만 쓴 공시는 날짜를 비우고 그 문구를 남긴다). 물건명과 주소는 공시마다 괄호 안이 주소일 때, 별칭일 때, 앞이 주소일 때가 있어 주소처럼 보이는지로 나눈다
- 자금차입 공시의 금리와 차입기관은 자유 문장이라 읽지 않는다(원문 구절만 힌트로 남김). `debt` 표는 바꾸지 않고, 차입 목록의 공시 기준일 이후에 나온 자금차입 공시는 차환 후 배당 화면에 "아직 반영하지 못함"으로 원문 링크와 함께 보여 준다. 금리까지 읽으려면 LLM 추출과 운영자 확인 단계가 필요하다(기획서의 수집 에이전트)
- 서식이 달라 못 읽은 공시는 `disclosure.parsed`에 이유가 남고, 네트워크로 못 받은 공시는 비워 두어 다음 실행에서 다시 시도한다

차입 조건 추출(LLM). 자금차입 공시의 금리, 가산금리, 차입기관, 만기, 차환 대상은 자유 문장이라 LLM이 읽는다. 결과는 `debt_extraction`(마이그레이션 `0006`)에 `pending`으로 쌓이고, 사람이 확인하기 전에는 `debt`에 쓰지 않는다:

```bash
.venv/Scripts/python -m app.extraction --dry-run        # 읽을 공시 수만 센다(차입 목록 기준일보다 새로운 자금차입)
.venv/Scripts/python -m app.extraction --reit 롯데리츠 --limit 3
.venv/Scripts/python -m app.extraction                  # 전부. 한 건씩 저장하므로 멈췄다 이어서 해도 된다
.venv/Scripts/python -m app.extraction --show           # 저장된 결과를 줄로 본다
.venv/Scripts/python -m app.extraction --recheck        # 모델을 부르지 않고(무료) 저장된 결과를 현재의 검증 규칙으로 다시 대조한다
```

- 모델 호출은 두 가지다. 기본 `api`는 `.env`의 `ANTHROPIC_API_KEY`로 Anthropic API를 직접 부르고 콘솔 크레딧이 차감된다(공시 한 건에 입력 약 4천, 출력 약 1천 토큰, opus-5-5로 3~4센트. 81건 전체는 입력 33만, 출력 8.8만 토큰). `--backend claude-code`는 `claude -p`를 하위 프로세스로 실행해 Claude 구독 사용량으로 처리한다(도구, 설정, MCP를 모두 끄고 JSON으로만 답하게 한다). 이쪽은 `claude setup-token`으로 만든 토큰을 `.env`의 `CLAUDE_CODE_OAUTH_TOKEN`에 넣어야 쓸 수 있다. 모델은 `--model`이나 `EXTRACTION_MODEL`(api 기본 `claude-opus-5-5`, claude-code 기본 `sonnet`)
- 모델은 정해진 모양(차입 덩어리마다 금액, 날짜, 금리 종류, 고정금리, 기준금리와 가산금리, 기관, 담보, 차환 대상)으로만 답하고, 값마다 공시 원문에서 글자 그대로 옮긴 근거 문장을 붙인다. 코드가 그 문장이 원문에 있는지, 값의 숫자(억원 단위, bp)가 문장 안에 있는지, 날짜(`2026.03.18`, `2026년 3월 18일`, `'26. 3. 18.` 등)가 문장에 날짜로 쓰여 있는지(기간이 문장에 없으면 차입일과 만기일에서 계산한 달 수와 같을 때만 인정), 금리가 정해지지 않았다면서 값을 넣지 않았는지 다시 확인하고 `checks`에 남긴다. 오류가 있으면 "확인 필요"다. 검증 규칙을 고친 뒤에는 `--recheck`로 이미 쌓은 결과를 다시 대조한다
- 금리가 "협의 후 결정"처럼 확정되지 않은 공시는 `undetermined`로 두고 값을 채우지 않는다. 정정 공시는 정정 후 내용만 읽는다
- 모델이 키나 로그인 문제, 사용량 한도로 실패하면 실행을 멈추고, 그 공시만 실패한 경우(연결 끊김, 시간 초과)는 `failed`로 남겨 다음 실행에서 다시 읽는다. 어느 모델로 읽었는지는 `debt_extraction.model`에 남는다

승인(사람이 확인). 쌓인 추출은 `python -m app.extraction.review`로 보고 승인하거나 거절한다. 승인하면 읽어 낸 차입마다 `debt` 행이 덧붙고(마이그레이션 `0007`: `extraction_id`로 어느 추출에서 왔는지, `superseded_by_id`로 어느 새 차입에 대체됐는지), 일괄 적재한 기준일 목록의 행은 고치지 않는다:

```bash
.venv/Scripts/python -m app.extraction.review list --reit 롯데리츠   # 확인 대기와 코드가 제안하는 대체 관계
.venv/Scripts/python -m app.extraction.review approve 1 35 43 --dry-run   # 적용했다고 치고 보여 준 뒤 되돌린다
.venv/Scripts/python -m app.extraction.review approve 43                  # 승인(접수 순서대로 처리한다)
.venv/Scripts/python -m app.extraction.review approve 67 --replace 0:1235,1236   # 덩어리 0이 대체하는 차입을 직접 정한다
.venv/Scripts/python -m app.extraction.review reject 3 --note "43이 대체"
.venv/Scripts/python -m app.extraction.review revert 43                   # 승인을 되돌린다
.venv/Scripts/python -m app.extraction.review supersede 1558 1571         # 코드가 못 찾은 대체 관계를 직접 잇는다(차입 번호). 되살리기는 unsupersede 1558
.venv/Scripts/python -m app.refi_batch                                    # 승인분을 넣어 차환 후 배당을 다시 계산
```

- 새 차입이 갚은 기존 차입을 빼지 않으면 같은 돈을 두 번 세므로, 코드가 대체 관계를 제안하고 확실한 것만 자동으로 적용한다. (1) 종류, 금액, 만기가 같은 남아 있는 차입 = 정정이나 재공시, (2) "차환 대상" 문장의 금액과 만기일(앞뒤 3일)이 남아 있는 차입과 함께 맞는 것("일부"가 있으면 제외), (3) 이름에 '연장'이 있고 대주와 금액이 같으며 기존 만기가 더 이른 차입. 금액만 맞는 것은 후보로만 보이고 `--replace 덩어리번호:차입번호`로 직접 정해야 적용된다
- 같은 차입을 다시 공시한 앞선 대기 건은 승인할 때 함께 거절된다(종류와 만기별 금액 합이 같으면 같은 차입으로 본다. 한 공시를 고정금리분과 변동금리분으로 나눠 낸 경우도 포함). 뒤 공시가 차환 대상 문장을 줄였어도 앞 공시가 가리킨 차입은 이어받아 대체한다
- 원문 대조에 오류가 있거나 접수일이 차입 목록 기준일 이전이면 `--force` 없이는 승인되지 않는다
- 차환 후 배당은 `current_debts.py`의 기준으로 "지금 남은 차입"을 만든다: 리츠의 가장 최근 일괄 적재 목록 + 그 뒤 승인한 행 − 대체된 행. 새 기준일로 목록을 다시 적재하면 접수일이 그 이전인 승인 행은 이미 목록에 들어 있다고 보고 쓰지 않는다. 가산금리 표본은 일괄 적재 목록으로만 만든다. 화면에는 "공시를 확인해 반영한 차입"(추가한 것과 뺀 것, 원문 링크)과 아직 확인하지 않은 공시가 따로 나온다
- 한계: 잠정 공시가 나중에 만기가 다른 여러 회차로 나뉘어 확정되면(예: 2,400억 사채가 1,200억 두 회차로) 코드가 같은 차입으로 보지 못해 둘 다 남는다. 승인한 뒤 `supersede`로 이어 준다(개발 DB에서는 롯데리츠 3건, SK리츠 1건을 이렇게 이었다). 같은 날짜의 일괄 적재를 다시 하면 기존 행이 새로 만들어져 대체 표시가 사라진다(그 경우 `revert`한 뒤 다시 승인). 단기사채와 전자단기사채도 지금은 무담보사채처럼 국고채 3년 + 가산금리로 차환한다고 보며, 만기가 몇 달인 어음의 실제 조달 방식과는 다르다

지분 그래프(Neo4j). 리츠의 주주와 출자처를 점과 선 `(:Entity)-[:OWNS {share}]->(:Entity)`로 두고, 리츠가 각 점을 실질적으로 얼마나 갖는지(경로마다 지분율을 곱해 더한 값)와 점마다 차입을 보여 준다. Postgres(`ownership_entity`, `ownership_edge`, 마이그레이션 `0008`)가 근거(공시 접수번호, 원문 구절)를 가진 원본이고 Neo4j는 거기서 언제든 다시 만들 수 있는 사본이다. Neo4j가 떠 있어야 한다(`docker compose up -d neo4j`):

```bash
cd backend
.venv/Scripts/python -m app.ownership collect             # OpenDART 최대주주 현황과 타법인 출자 현황 -> Postgres (--reit 이름)
.venv/Scripts/python -m app.ownership curated             # app/ownership/data/*.json의 손으로 확인한 구조(펀드와 자산)를 넣는다
.venv/Scripts/python -m app.ownership verify              # 손으로 쓴 근거 구절이 실제 공시 원문에 있는지 다시 대조한다
.venv/Scripts/python -m app.ownership load                # Postgres -> Neo4j, 리츠마다 Python 계산과 Cypher 계산이 같은지 확인
.venv/Scripts/python -m app.ownership show 이지스레지던스리츠   # 한 리츠 주변을 글로 본다
```

- 순서: 차입이 바뀌면(`app.refi_batch`나 승인 뒤) `load`를 다시 돌려야 점마다 차입이 갱신된다. 보통 `collect` -> `curated` -> `load`
- 연결의 출처는 둘이다. `dart`는 OpenDART 표에서 받은 것으로 `collect`를 할 때마다 그 리츠 몫이 새로 바뀐다(더는 나오지 않는 연결은 지운다). `curated`는 사람이 공시에서 확인해 JSON에 적은 것이라 `collect`가 덮어쓰지 않는다. 지금 `curated`는 이지스레지던스리츠 하나뿐이다(자리츠 1, 펀드 9, 자산 7, 연결 19)
- 이름이 같은 회사는 공시가 달라도 한 점이다(공백, (주), ㈜, 각주 표시를 뺀 이름이 키). 상장 리츠는 고유번호로 구분한다
- 실질 지분 = 리츠에서 그 점까지 모든 경로의 지분율 곱의 합. 기획서 예시대로 이지스 151호는 46.25% + 41.18% x 10.35% = 50.51%. 순환 출자나 8단계를 넘는 구조는 적재 때 오류로 멈춘다
- 점마다 차입: 리츠는 자기 차입, 그 아래는 연결 대상이 아닌 차입(look-through)을 `matched_assets`로 찾아 붙인다. 두 점이 같은 차입을 주장하면 어느 쪽에도 붙이지 않고 알린다. 1년 안에 만기인 금액은 화면에서 주황색이다
- API: `GET /graph`(그래프가 있는 리츠 목록, Postgres만 읽음), `GET /graph/{reit_id}`(리츠 기준 점과 선, 실질 지분, 근거 구절, 공시 링크, Neo4j에서 읽음. 연결이 안 되면 503). 화면은 Cytoscape.js(dagre, 왼쪽에서 오른쪽)이고 점이나 선을 누르면 근거가 나온다
- 한계: (1) 펀드 이하 구조는 이지스레지던스리츠만 있고 나머지 리츠는 OpenDART가 주는 한 단계(주주와 직접 출자처)까지다. 최대주주 현황은 최대주주와 특수관계인만 보여 주므로 주주 전체가 아니다. (2) 좌수 기준 지분은 경제적 지분이 아니다(제1종과 제3종의 좌당 가치가 다르다). 그래서 "실질 지분 기준 NAV"는 계산하지 않았다. (3) 166호 -> 151호(10.35%), 411호 -> 200호(87.7%)는 2020, 2021년 공시 기준이라 이후에 바뀌었을 수 있다. (4) 차환 후 배당은 아직 이 실질 지분을 쓰지 않는다(엔진의 `Loan.share`는 받을 준비가 되어 있다)

근거 Q&A(선택 기능). 공시 원문과 이 서비스의 계산 결과(편입가 검증, 차환 후 배당)를 읽고 질문에 근거 번호를 붙여 답한다. 모델이 도구 셋 중 필요한 것을 골라 부르는 Anthropic Tool Use 반복(LangGraph 없이, 최대 5단계)이고, `ANTHROPIC_API_KEY`가 없으면 이 기능만 꺼진 채로 나머지는 그대로 돈다. 공시 검색에는 문단 색인이 필요하다(마이그레이션 `0009`: `chunk`, `qa_log`):

```bash
cd backend
.venv/Scripts/python -m pip install -r requirements-qa.txt     # onnxruntime, tokenizers (API 이미지에도 들어간다)
.venv/Scripts/python -m app.qa.embedding download              # BGE-M3 int8 ONNX(약 570MB)를 artifacts/bge-m3/ 에 받는다
.venv/Scripts/python -m app.qa index --dry-run                 # 공시를 받아 잘라 보기만 한다(저장 안 함)
.venv/Scripts/python -m app.qa index                           # 공시 원문 -> 문단 -> 벡터 -> chunk. 다시 실행해도 된다(개발 DB 전체는 약 35분, CPU)
.venv/Scripts/python -m app.qa search "롯데호텔 L7 홍대 취득가액" --reit 롯데리츠   # 검색만 해 본다(무료)
.venv/Scripts/python -m app.qa.ask "한화빌딩 편입가가 추정 범위 안이야?" --reit 한화리츠    # 터미널에서 질문 한 번(API 크레딧)
.venv/Scripts/python -m app.qa.eval run --questions app/qa/eval_questions_holdout.json   # Faithfulness 평가(API 크레딧)
```

- 도구: `get_valuation`(편입가 검증 결과), `get_refinancing`(차환 후 배당과 계산에 넣거나 뺀 차입), `search_disclosures`(공시 원문 문단). 결과마다 근거 번호 S1, S2...가 붙고 답은 문장마다 번호를 단다. 화면(`frontend/src/Qa.jsx`)은 답 아래에 근거 카드(원문 일부, DART 링크)를 보여 주고 질문 전에 리츠를 고를 수 있다. API: `POST /qa`(SSE), `GET /qa/status`(켜짐 여부, 색인 규모, 오늘 쓴 비용). 이벤트 형식은 `app/qa/__init__.py`
- 모델: 기본 `claude-opus-5-5`(`QA_MODEL`)에 적응형 사고, 마지막 단계는 도구를 못 쓰게 해 답을 내게 한다. 검수(판정)는 `claude-sonnet-5-5`
- 검색: BGE-M3 벡터(pgvector HNSW)와 낱말(strpos + IDF) 두 길의 앞 10개를 RRF로 합친다. 색인한 것은 사업·반기보고서(리츠마다 가장 최근 1건)와 자금차입, 부동산 취득·처분, 금전배당 결정, 유상증자, 주요사항, 유형자산 취득 결정 공시로 개발 DB에서 공시 493건, 문단 6,195개다(OpenDART 원문을 못 받은 2건 제외). 정답 문단을 공시에서 정해 둔 72문항(취득 15, 차입 12, 배당 8, 숫자 4, 식별어 6, 풀어 쓴 말 9, 보고서 목차 18)에서 정답이 상위 3개 안에 든 비율은 혼합 91.7%, 낱말만 81.9%, 벡터만 77.8%이고, 리츠를 골라 물으면 혼합이 94.4%다(`tools/qa_retrieval_bench.py`). 정답을 정한 사람이 질문도 썼으므로 실제 사용자 질문보다 낙관적인 값이다
- 안전 장치는 모델이 아니라 코드다(`app/qa/guard.py`). 매수·매도·보유를 묻는 질문은 모델을 부르기 전에 막고, 권유로 읽히는 답은 내보내기 전에 막는다. 도구가 돌려준 적 없는 근거 번호는 지우고, 답의 숫자 중 근거에서 찾지 못한 것(단위와 자릿수까지 대조)과 단정하는 표현은 경고로 붙인다. 모든 답 끝에 AI 사용 고지가 붙는다
- 비용 한도: 하루 한도(`QA_DAILY_COST_CAP_USD`, 기본 3달러, 한국 시간 자정에 바뀜)는 질문이 진행되는 동안 예약 비용(0.30달러)으로 미리 세어서 동시에 들어온 질문들이 함께 한도를 넘지 못한다. 질문 하나의 한도(`QA_QUESTION_COST_CAP_USD`, 기본 1달러)를 넘으면 다음 도구 호출을 하지 않고 멈춘다. 질문마다 `qa_log`에 도구, 근거, 토큰, 비용이 남고(화면에도 그렇게 안내한다) 평가 실행(`source='eval'`)은 하루 한도에 넣지 않는다. `deploy/restore.sh`는 개발 DB를 올려도 서버의 `qa_log`를 덮어쓰지 않는다
- 평가(Faithfulness): `python -m app.qa.eval run`이 질문 묶음을 실제 에이전트로 돌리고, 다른 모델(`claude-sonnet-5-5`)이 답을 사실 주장으로 나눠 에이전트가 그 질문에서 실제로 읽은 근거(도구 결과)로 뒷받침되는지 판정한다. 기획서 목표는 95% 이상이다. 판정관이 틀릴 수 있어 결과 파일(`artifacts/qa_eval/*.json`, git 제외)에 주장마다 판정과 이유를 남기고, 권유 차단, 도구 사용, 오류 없음은 판정관과 별개로 코드가 확인한다. 질문 묶음은 둘이다. `eval_questions.json` 30문항은 개발하며 틀린 곳을 고치는 데 썼고, `eval_questions_holdout.json` 20문항(편입가 3, 차환 5, 공시 8, 답할 수 없는 질문 3, 돌려 묻는 권유 1)은 고친 뒤에 처음 돌려서 공식 수치로 삼는다. 결과(20문항, 주장 231개): **주장 단위 98.7%(228/231)**, 주장이 전부 뒷받침된 답 17/20(85.0%), 근거 번호가 붙은 주장 81.8%와 그 번호가 맞은 비율 98.9%, 권유 차단, 도구 사용, 오류 없음 기대 20/20. 비용은 답변이 질문당 평균 약 4센트(20개 0.80달러), 판정이 0.46달러다. 뒷받침되지 않은 3개 중 2개는 모델이 근거에 없는 부정 단정을 한 것이고(디앤디플랫폼리츠는 "부동산을 직접 갖고 있지 않다", 롯데리츠의 미국 자산을 묻자 "해외 계열회사 목록은 롯데리츠의 자산이 아니다") 1개는 판정관이 보수적으로 처리한 것으로 보인다(신한알파리츠 직전 두 번의 배당금과 결정일은 공시와 같다). 개발에 쓴 30문항은 수정 전에 주장 단위 95.5%(298/312), 답 단위 53.8%였고 수정 뒤 다시 돌리면 99.1%(330/333), 답 단위 88.0%(22/25), 기대 30/30이다(고치는 데 쓴 문항이라 비교용일 뿐 공식 수치가 아니다). 수정은 근거에 없는 설명을 덧붙이던 곳을 고친 것이다(추정 범위의 뜻과 차환 후 배당의 계산 방법이 도구 설명에만 있고 도구 결과에는 없어서, 모델이 그 문장을 답에 쓰면 판정관이 보는 근거에는 없는 주장이 됐다. 지금은 도구 결과에 그 설명이 들어 있고, 시스템 지시가 근거에 없는 이유와 일반론을 덧붙이지 못하게 한다)
- 한계: (1) **로그인이 없어서 공개 주소에서는 하루 한도가 유일한 지출 상한이고, 누구나 한도를 쓸 수 있다.** (2) 권유 차단은 규칙이라 돌려 말하면 놓칠 수 있다(평가에 돌려 묻는 질문을 넣었다). 숫자 대조는 경고일 뿐 답을 막지 않는다. (3) 질문 벡터화 모델이 프로세스에 약 950MB를 쓰고 첫 질문은 모델을 읽느라 약 10초 걸린다(이후 0.5초 안팎). 모델 파일이 없으면 낱말 검색만으로 동작한다. (4) 색인은 리츠마다 사업·반기보고서 최신 1건뿐이라 오래된 보고서에만 있는 내용은 답하지 못한다. (5) 평가의 판정관도 LLM이고, 질문은 내가 썼고, 한 번 돌린 결과이며 20문항은 표본이 작다(한 답 안의 주장들은 서로 독립이 아니다). 98.7%는 "이 질문들에서 이 판정관이 그렇게 센 값"이지 서비스 전반의 정확도가 아니다. 남은 오류는 모델이 근거에 없는 부정 단정("~는 아니다")이나 일반화("가장 최근", 일부 사례에서 전체로)를 하는 것이다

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
- 편입가 검증: 번들(`tools/train_bundle.py`) -> `python -m app.valuation_batch` -> valuation_cache -> `GET /valuation` -> 프런트엔드 카드(추정 범위 막대 위에 추정, 감정가, 편입가). 편입 자산(asset)은 공시에서 채우지만 학습 표본과 연결되지 않은 자산은 아직 가치 모델로 추정하지 못한다
- 차환 후 배당: `benchmark_rate`, `reit_market` 표와 마이그레이션 `0004`. ECOS 기준금리, 공공데이터포털 종가와 주식 수, OpenDART 주당 배당을 받아 `refi_cache`에 시나리오별로 계산하고 `GET /refinancing`과 프런트엔드 카드(현재 배당과 차환 후 범위 막대, 시나리오 표, 가정과 뺀 차입)로 보여 준다. 개발 DB 기준 리츠 21곳을 계산했다(차입 자료가 없는 2곳 제외). 차입 목록의 공시 기준일이 리츠마다 다르고 일부는 오래됐으며(예: 이지스레지던스리츠 2025-12-31), 기획서 예시 화면의 값은 엔진 테스트로만 재현된다
- 공시 수집(OpenDART): 리츠 23곳, 2025-01-01부터 공시 655건을 저장하고(자금차입 254, 사업보고서 109, 금전배당 결정 106, 반기 70, 유상증자 35, 부동산 처분 28, 주요사항 26, 부동산 취득 14 등) 표준 서식 374건(자금차입 254, 금전배당 결정 106, 부동산 취득 14)을 모두 읽었다(처음에는 상환일이 빈 자금차입 8건을 못 읽어 파서를 고침). 부동산 취득 14건에서 편입 자산 10건(한 물건당 한 건)을 채웠고, 금전배당 결정으로 최근 배당이 갱신된 리츠가 10곳이다. 자금차입 공시가 차입 목록의 공시 기준일보다 새로운 리츠는 15곳이며(롯데리츠 15건, SK리츠 10건 등) 화면에 원문 링크와 함께 보여 준다. 이 건들은 금리와 차입기관이 자유 문장이라 LLM이 읽는다(아래 추출 에이전트)
- 수집 에이전트: 자금차입 공시 81건에서 차입 91개를 읽어 `debt_extraction`에 쌓았고(전부 원문 대조 통과, 실패 0), 사람이 승인하면 `debt`에 덧붙고 차환 후 배당 계산에 들어간다. 개발 DB에서는 81건을 모두 승인해(2026-11-05) 새 차입 행 91개가 들어갔고 기존 목록의 16행과 정정 등 33행이 대체됐으며, 리츠 22곳의 차환 후 배당을 다시 계산했다
- 지분 그래프: OpenDART 주주와 출자처를 23개 리츠에서 받아(주주 35, 직접 출자 98) Postgres에 쌓고, 이지스레지던스리츠는 사업보고서와 투자설명서에서 확인한 펀드와 자산 구조(17점, 19선)를 손으로 더했다(근거 구절을 원문과 대조해 통과). Neo4j에 129점, 113선을 올리고 리츠마다 Python과 Cypher의 실질 지분이 같음을 확인했다. 이지스레지던스리츠는 151호 50.51%, 200호 88.53%, 427호와 458호 99.98%이고, 151호 차입 3,897억, Illini Tower 1,014억은 모두 1년 안 만기라 주황색이다. `GET /graph`와 프런트엔드 그래프(점과 선을 누르면 근거 구절과 공시 링크)로 본다
- 근거 Q&A(선택 기능): 공시 493건(문단 6,195개)을 BGE-M3로 색인하고, `POST /qa`(SSE)와 프런트엔드 화면에서 편입가 검증, 차환 후 배당, 공시 검색을 도구로 불러 근거 번호를 붙여 답한다. 권유 차단, 하루와 질문당 비용 한도, 질문 기록(`qa_log`)이 있다. 새 문항 20개로 잰 Faithfulness는 주장 단위 98.7%(228/231), 답 단위 85.0%이고 답변 비용은 질문당 약 4센트다(위 "근거 Q&A"). 코드 검토에서 나온 33건(권유 차단 누락, 동시 질문의 비용 한도 우회, 낡은 보고서 색인 등)을 고쳤다. 아직 없는 것: 로그인(공개 주소에서는 하루 한도가 유일한 상한), AWS 배포

# 제출 안내: 리츠 세컨드 오피니언

풀스택 개발 과목(2026학년도 2학기) 기말 프로젝트. 이 문서는 기능마다 코드, 테스트, 재현 명령, 결과 근거를 한 곳에 모은 안내이고, 자세한 설명은 [README.md](README.md)에 있다.

- 운영 주소: https://reit-second-opinion.click (AWS EC2 한 대, Docker Compose, Caddy HTTPS)
- 화면: `/` 홈(근거 Q&A 질문 상자와 두 결론), `/valuation` 편입가 검증, `/refinancing` 차환 후 배당, `/ownership` 투자구조, `/qa` 근거 Q&A
- 판정은 "추가 확인 필요"까지만 하고 매수, 매도, 보유를 권하지 않는다(근거 Q&A는 코드로 막는다)

## 1. 기능, 코드, 테스트, 결과

| 기능 | 핵심 코드 | 테스트 | 재현 명령 | 결과 근거 |
|---|---|---|---|---|
| 편입가 검증: 편입한 건물의 가치를 독립 모델로 추정해 편입가가 추정 범위 안인지 본다 | `backend/app/valuation_batch.py`, `valuation.py`, `routes/valuation.py`, 모델 `app/model/`(이전 작업, 4절) | `test_valuation.py`, `test_valuation_report.py`, `test_model_bundle.py`, `test_model_reproduction.py`, `test_simple_model.py`, `test_asset_links.py`, `test_appraisals.py` | `python -m app.valuation_report --bundle artifacts/kr-2026-11-13.json` | [docs/evidence/valuation.md](docs/evidence/valuation.md), 단순 기준선 비교 [docs/evidence/simple_baseline.md](docs/evidence/simple_baseline.md) |
| 차환 후 배당: 1년 안 만기 차입을 현재 금리로 갈아탈 때의 이자 증가와 배당 범위 | 엔진 `app/engine/refinancing.py`, 입력 `refi_inputs.py`(`plan_loans`), 배치 `refi_batch.py`, 원문 고침 `debt_corrections.py` | `test_refinancing.py`(기획서 예시 화면 재현), `test_refi_inputs.py`, `test_refinancing_batch.py`, `test_debt_corrections.py`, `test_refi_backtest.py` | `python -m app.refi_batch`, 과거 사례 검증 `python -m app.refi_backtest` | [docs/evidence/refinancing_backtest.md](docs/evidence/refinancing_backtest.md) |
| 지분 구조: 리츠에서 자리츠, 펀드, 자산까지의 실질 지분과 점마다의 차입 | `app/ownership/`(수집 `dart.py`, 손으로 확인한 구조 `data/*.json`, 실질 지분 계산 `graph.py`, 차입 붙이기 `build.py`, Neo4j 적재와 Cypher 계산 `store.py`), `routes/graph.py` | `test_ownership_graph.py`, `test_ownership_db.py`, `test_ownership_neo4j.py` | `python -m app.ownership verify`(근거 구절을 공시 원문과 대조), `python -m app.ownership load` | 이지스레지던스리츠 구조 17점 19선, Python과 Cypher 계산 일치(README "지분 그래프") |
| 공시 수집과 차입 조건 추출: 자금차입 공시를 LLM이 읽고 원문과 대조한 뒤 사람이 승인 | `app/filings.py`, `app/extraction/`(`graph.py` LangGraph, `checks.py` 원문 대조, `review.py` 승인) | `test_filings.py`, `test_filing_parsers.py`, `test_extraction.py`, `test_extraction_graph.py`, `test_extraction_review.py` | `python -m app.extraction.graph draw`, `python -m app.extraction --recheck`(모델 호출 없이 다시 대조) | 자금차입 공시 81건, 차입 91개 추출, 전부 원문 대조 통과(2026-11-05, README "상태"). 항목별 정확도 [docs/evidence/extraction_accuracy.md](docs/evidence/extraction_accuracy.md) |
| 근거 Q&A: 공시 원문과 서비스 계산 결과를 근거 번호와 함께 답한다 | `app/qa/`(색인 `chunking.py`, `embedding.py`, 검색 `retrieval.py`, 에이전트 `agent.py`, 도구 `tools.py`, 가드레일 `guard.py`, 평가 `eval.py`), `routes/qa.py`, 화면 `frontend/src/Qa.jsx`, `AskBox.jsx` | `test_qa_*.py` 10개 파일 | 검색만 `python -m app.qa search "..."`, 평가 `python -m app.qa.eval run --questions app/qa/eval_questions_holdout.json` | [docs/evidence/qa.md](docs/evidence/qa.md) |
| API 정밀도: 서버 밖으로는 화면 자릿수까지만 내보낸다 | `app/precision.py`, 각 라우트의 응답 변환 | `test_public_precision.py` | `pytest tests/test_public_precision.py` | README "API 정밀도 원칙" |

명령은 `backend/`에서 `.venv/Scripts/python -m ...`(Linux와 macOS는 `.venv/bin/python`)으로 실행한다. 설치와 DB 준비는 README "실행".

## 2. 기획서의 목표와 실제 결과

| 지표 | 기획서 목표 | 결과 | 읽는 법 |
|---|---|---|---|
| 가치 모델 표본 외 중앙값 오차(MdAPE) | 24.5% → 20% | 22.5%(5겹 교차검증, 427건) | 목표 미달. 22.5%는 모델이 나아진 것이 아니라 검증할 5곳을 학습에서 뺀 데서 나온 값이라 개선으로 쓰지 않는다 |
| 추정 범위가 실제 가격을 담는 비율 | 63~73% | 교차검증 67.9%, 학습에서 뺀 편입 자산 3/5(60%) | 67.9%는 범위 폭을 정한 방법상 나오는 값이다. 5곳으로는 맞다 틀리다를 말할 수 없다 |
| 차환 가정 범위에 과거 실제 금리가 든 비율 | 63~73% | 19건 중 7건(37%, 95% 구간 19~59%) | 점추정과 95% 구간 모두 목표에 못 미친다(미달). 원인 세 가지와 대안은 README "차환 가정의 과거 사례 검증" |
| 근거 Q&A Faithfulness(주장 단위) | 95% 이상 | 98.7%(228/231, 새 문항 20개, 2026-11-12 도구 3개), 지금의 에이전트로 다시 재면 99.6%(255/256, 2026-12-13 도구 5개) | 같은 20문항을 두 번 쟀다. 첫 결과를 본 뒤 에이전트를 고쳤으므로 두 번째 값은 한 번도 보지 않은 문항의 값이 아니다(`docs/evidence/qa.md`) |

목표에 못 미친 지표의 최소 기준과 대안(오차를 숨기지 않고 범위로 보이기, 범위 폭 1.5 FSD 대안, 판정 문구 제한)은 README "오차 기준과 미달 시 대안"에 있다.

## 3. 수업 내용과 코드

| 수업 개념 | 코드 | 테스트 |
|---|---|---|
| RAG 색인(청킹, 임베딩, 벡터 DB) | `app/qa/chunking.py`(`MAX_CHARS` 700자), `app/qa/embedding.py`(BGE-M3 int8 ONNX), `chunk` 표의 pgvector HNSW 색인(마이그레이션 `0009`) | `test_qa_chunking.py`, `test_qa_embedding.py`(BGE-M3로 벡터를 만드는 3개는 모델 파일이 있는 환경에서만 돈다) |
| 하이브리드 검색 | `app/qa/retrieval.py`의 `rrf()`, `fuse()`(벡터와 낱말 두 길의 앞 10개를 RRF, k=60) | `test_qa_retrieval.py` |
| 프롬프트 엔지니어링 | `app/extraction/prompt.py`(정해진 답 모양, 값마다 원문 근거 문장, 다시 읽힐 때 붙이는 오류 항목 `feedback_block()`), `app/qa/agent.py`의 `system_prompt()` | `test_extraction_graph.py`, `test_qa_agent.py` |
| Tool calling 에이전트 | `app/qa/tools.py`(도구 5개), `app/qa/agent.py`의 `answer()`(최대 5단계, `MAX_STEPS`) | `test_qa_tools.py`, `test_qa_tools_ownership_compare.py`, `test_qa_agent_new_tools.py` |
| 워크플로와 에이전트의 구분 | 근거 Q&A는 모델이 도구를 고르는 에이전트, 차입 조건 추출은 순서가 정해진 워크플로(LangGraph) | |
| LangGraph StateGraph, 조건부 엣지 | `app/extraction/graph.py`의 `build_graph()`(`add_conditional_edges` 4개) | `test_extraction_graph.py` |
| 체크포인터와 사람 승인(HITL) | 같은 파일: `SqliteSaver`, review 노드의 `interrupt()`, `resume` 명령의 `Command(resume=...)` | `test_extraction_graph.py`, `test_extraction_review.py` |
| 평가자-최적화 반복 | verify에서 오류가 나면 오류 항목을 붙여 extract로 되돌림(`MAX_ATTEMPTS` 3), 평가자는 `app/extraction/checks.py`(모델 호출 없음) | `test_extraction_graph.py` |
| 단기 메모리(멀티턴) | `app/qa/agent.py`의 `prepare_history()`, `history_messages()`(최근 3턴, 앞선 근거 번호 제거), `qa_log.history_turns`(마이그레이션 `0013`) | `test_qa_agent.py`, `test_qa_routes.py` |
| 가드레일 | `app/qa/guard.py`의 `asks_for_advice()`, `gives_advice()`, `drop_unknown_markers()`, `ungrounded_numbers()` | `test_qa_guard.py` |
| LLM 평가(LLM-as-judge) | `app/qa/eval.py`의 `judge()`, `check_expectations()`, 질문 묶음 `eval_questions_holdout.json` | `test_qa_eval.py` |
| 토큰 비용 관리 | `app/qa/agent.py`의 `PRICES`, `spent_today()`, 하루 한도와 질문당 한도, `qa_log` | `test_qa_agent.py` |

## 4. 이전 작업과 이번 학기 작업

| 구분 | 무엇 | 위치 | 근거 |
|---|---|---|---|
| 이전 작업(작성자의 개인 프로젝트 milleans, 이 과목과 별개로 진행) | 가치 모델 코드(토지 + 건물 분해 모형) | `backend/app/model/builders_model.py`, `pooled_price_features.py`, `subtype_taxonomy.py`, `us_minimum_wage.py`, `model/data/*`, 원본의 상수와 함수를 옮겨 담은 `proximity.py`, `rail_access_kr.py` | `backend/app/model/VENDORED.md`(원본 커밋, SHA-256, 고친 줄), 들여온 커밋 `638edce`(2026-11-03) |
| 이전 작업(이전 프로젝트 환경에서 낸 출력) | 한화빌딩 재현 fixture: milleans의 모델과 데이터로 milleans venv에서 학습한 spec, 철도 접근도를 담은 대상 행, milleans가 낸 추정값 | `backend/tests/fixtures/hanwha_loo/`(`spec.json`, `target.parquet`, `milleans_numbers.json`) | 꺼낸 스크립트는 이번 학기에 쓴 `tools/export_loo_fixture.py`, 커밋 `638edce`(2026-11-03), `VENDORED.md` "재현 검증 (2026-11-03)" |
| 이전 작업 | 학습 표본(거래, 감정평가)과 리츠 차입 자료 수집 | 저장소에 없음. `app/ingest/`가 읽어 DB에 적재 | 적재 커밋 `dcfe1e2`(2026-10-29), 학습 데이터 파일은 milleans 커밋 `f40c95ec` |
| 이번 학기(첫 커밋 `f301360`, 2026-10-29부터) | 위를 뺀 전부: 차환 후 배당 엔진과 배치, OpenDART, ECOS, 공공데이터 수집, 원문 고침, LLM 차입 추출과 LangGraph, 사람 승인, 지분 그래프, 근거 Q&A와 평가, 과거 사례 검증, API, 화면, 배포 | 위 표의 파일 밖 모두 | `git log` |
| 이번 학기에 새로 쓴 모델 주변부 | 복사본 검증 도구(`tools/check_vendored_fit.py`, `tools/export_loo_fixture.py`. milleans venv에서 실행) | `backend/tools/` | `VENDORED.md` "재현 검증 (2026-11-03)", 커밋 `638edce`(2026-11-03) |
| 이번 학기에 새로 쓴 모델 주변부 | 번들 읽기와 추정(`bundle.py`), 학습 번들 만들기(`tools/train_bundle.py`) | `backend/app/model/`, `backend/tools/` | `VENDORED.md` "새로 만든 파일", "학습은 이 복사본으로", 커밋 `5caa91b`(2026-11-05) |
| 이번 학기에 새로 쓴 비교 모델 | 변수 7개 토지 + 건물 기준선(서비스는 쓰지 않음): `app/simple_model.py`, 학습 `tools/train_simple.py`, 테스트 `tests/test_simple_model.py` | `backend/app/`, `backend/tools/`, `backend/tests/` | [docs/evidence/simple_baseline.md](docs/evidence/simple_baseline.md) |

복사본의 주석은 이전 프로젝트의 설계 결정 기록(날짜와 측정 근거)이다. 결정 귀속 표현과 인용 문장은 2026-12-13에 지웠고, 원본과의 비교 방법은 `VENDORED.md`에 있다.

## 5. 무엇이 있으면 재현되는가

| 필요한 것 | 재현되는 것 |
|---|---|
| Python 3.12와 `requirements-dev.txt`만 | 차환 엔진(기획서 예시 화면 재현), 가치 모델 추정(커밋된 fixture로 한화빌딩 6,638억 원을 재현. `test_model_reproduction.py`가 상대 오차 1e-9 이내로 고정하고, 로컬 실행에서는 원 단위 아래 넷째 자리까지 같다), 추출 원문 대조 규칙, 가드레일, 정밀도 변환. `pytest`는 DB가 없으면 DB 테스트를 건너뛴다 |
| + Docker의 Postgres(`docker compose up -d postgres`) | DB 테스트(임시 DB를 만들어 쓴다). Neo4j 테스트 4개는 `docker compose up -d neo4j`까지 |
| + `requirements-qa.txt`와 BGE-M3 모델(`python -m app.qa.embedding download`, 약 570MB) | 임베딩 테스트 3개. 아래 줄의 검색 벤치마크에도 필요하다 |
| + 로컬 DB 덤프와 학습 번들 | 편입가 검증 5곳, 차환 가정 과거 사례 검증, 검색 벤치마크(BGE-M3 모델 포함, docs/evidence의 명령) |
| + `ANTHROPIC_API_KEY` | 근거 Q&A 답변과 Faithfulness 평가, 차입 조건 추출(크레딧이 든다) |
| + 철도 데이터가 있는 로컬 PC(milleans venv) | 가치 모델 학습(번들 만들기). 철도 데이터 없이는 학습을 일부러 막았다(`VENDORED.md` "제약") |

학습 표본, 학습 번들, 로컬 DB 덤프, 평가 원본 결과(`backend/artifacts/`, `backups/`)는 수집 자료와 용량 때문에 저장소에 넣지 않았다. 그 대신 결과를 다시 낸 명령 출력의 요약을 `docs/evidence/`에 날짜와 커밋과 함께 적었다.

## 6. 테스트와 CI

- 백엔드: pytest 811개. 2026-12-13 로컬 실행에서 Postgres만 띄우면 807개 통과, 4개 건너뜀(Neo4j 적재 테스트), Neo4j를 띄우면 그 파일의 7개도 모두 통과. BGE-M3 모델이 없는 환경(CI 포함)에서는 임베딩 테스트 3개를 더 건너뛴다
- 프런트엔드: `npm test`(node --test) 26개 통과, `npm run lint`(oxlint), `npm run build`
- CI(`.github/workflows/ci.yml`, 테스트 수가 마지막으로 바뀐 커밋 `55a3347`의 통과 run `49113382744`. 그 뒤 테스트 파일은 쓰지 않는 import와 주석만 바뀌었다): push마다 Postgres(pgvector) 서비스를 띄워 백엔드 테스트를 DB 테스트까지 돌리고(`REQUIRE_DB=1`이라 DB에 못 붙으면 실패), 프런트엔드는 lint, 테스트, 빌드를 돈다. 위 run의 백엔드 결과는 804개 통과, 7개 건너뜀(Neo4j 4개, 임베딩 3개)

## 7. 읽지 않아도 되는 파일

| 파일 | 이유 |
|---|---|
| `backend/app/model/builders_model.py`(약 5,400줄), `pooled_price_features.py`, `subtype_taxonomy.py`, `us_minimum_wage.py` | 이전 작업에서 복사한 코드(4절) |
| `backend/app/model/data/us_minimum_wage_boundaries.geojson`(3.4MB), `model/data/*.json` | 모델이 읽는 참조 데이터 |
| `backend/app/ownership/data/*.json` | 공시에서 확인해 손으로 적은 지분 구조와 근거 구절(데이터) |
| `backend/app/debt_corrections.py`의 `CORRECTIONS` 표, `backend/app/appraisals.py`의 감정가 표 | 공시 원문에서 옮긴 값과 근거 줄(데이터). 검증과 적용 함수는 표 아래에 있다 |
| `frontend/src/fonts.css` | `npm run fonts`로 만든 글꼴 파일(생성물) |
| `frontend/package-lock.json`, `backend/tests/fixtures/` | 잠금 파일과 테스트 고정 자료 |

## 8. 개발에 쓴 AI 도구

코드와 문서의 많은 부분을 AI 코딩 도구(Claude Code)와 함께 작성했고, 커밋의 `Co-Authored-By` 줄이 그 기록이다. 작성자가 정한 것과 서비스 안의 LLM 고지는 README "개발 방식과 AI 도구 사용"에 적었다.

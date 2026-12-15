# 가치 모델: milleans에서 가져온 부분

`C:\pywork\milleans`(Django 프로젝트, 별개 저장소)의 builder's model(토지 + 건물 분해 모형)을 이 폴더로 복사했다. 복사한 시점의 milleans HEAD는 `97bed1e7a`(2026-10-31)이고, 아래 파일은 그 시점에 작업 트리가 HEAD와 같았다(`git diff HEAD` 비어 있음).

## 복사한 파일

| 이 폴더 | milleans 원본 | 원본 git blob | 원본 SHA-256 (작업 트리 바이트) | 고친 곳 |
|---|---|---|---|---|
| `builders_model.py` | `investor_tools/modeling/builders_model.py` | `84ba137e8b25241ba1896cbc58ceb9d3b1cc494f` | `b4f8c210e59835069954386903b105dd6bf2338ecc5044a86e41c2c181f6eee0` | import 11줄, 주석, 출처 설명 문자열 1줄 |
| `pooled_price_features.py` | `investor_tools/modeling/pooled_price_features.py` | `b4f5482830ad65b6963498197037383033df5502` | `7e85d30d402602f13df0683f8f248087e52c1f3f2f600fa69a2f800c6253fce2` | 없음 |
| `subtype_taxonomy.py` | `investor_tools/subtype_taxonomy.py` | `de71932cc203fa6d8b6c5b9b8b3766e58f6b81be` | `9965d015c73117c362952546cbc9ef48e6a008b4127a9b2264ba749846a3d497` | `investor_tools.paths` import 1줄을 `data/` 경로로, 주석 |
| `us_minimum_wage.py` | `investor_tools/modeling/us_minimum_wage.py` | `56a7c6de7759801eb2bfd245273d731d4a4047e3` | `fa732afeab476455685073ea1f660fa4ae52028ae72b99ddb87f73e5686fd138` | 데이터 경로 3줄 |
| `data/mixed_use_area_splits.json` | `data/reference/mixed_use_area_splits.json` | | `f861c839e6a38a44088c31cea4ea4d3a98b4889b86d07db8b19d433a37d90859` | 설명 문자열의 귀속 표현 |
| `data/us_minimum_wage.json` | `data/reference/us_minimum_wage.json` | | `b043dab3d0d695bd0969f112f88f3adf0d4395a5a179647512490053b4d53507` | 설명 문자열의 귀속 표현 |
| `data/us_minimum_wage_boundaries.geojson` | `data/reference/us_minimum_wage_boundaries.geojson` | | `cacbb7217485dce868e160f9a055ae611d0bdef59f1f4be8c7021362c0251caa` | 없음 |

`builders_model.py`의 코드에서 고친 곳은 `investor_tools.*` import를 이 패키지로 바꾼 11줄과 출처 설명 문자열 1줄이다(주석에 남은 `investor_tools` 언급은 그대로 뒀다).

이 파일들은 작성자가 이 과목과 별개로 진행한 개인 프로젝트(milleans)의 코드다. 원본 주석에는 그 프로젝트를 AI 코딩 도구와 함께 개발하며 남긴 설계 결정 기록("user's decision 2026-09-29" 같은 귀속 표현과, 결정 때 쓴 한국어 문장 인용)이 있었다. 2026-12-13에 `builders_model.py`와 `subtype_taxonomy.py`의 주석, 데이터 JSON 2개의 설명 문자열(모델이 읽는 값은 그대로)에서 그 귀속 표현과 인용만 지우고("decided 2026-09-29" 식으로), 결정 날짜와 측정 근거는 남겼다. 같은 이유로 `FIXED_TIME_RATES_SOURCES`(출처 설명, 코드에서 읽지 않음)의 문자열 1줄도 고쳤다. 남은 "user"는 데이터센터의 실사용자(end user)를 뜻한다.

원본이 CRLF라서 `.py`는 LF로 바꿨다. 표의 SHA-256은 milleans 원본(CRLF) 바이트의 값이라, 고친 파일(`builders_model.py`, `subtype_taxonomy.py`, `us_minimum_wage.py`, `data/mixed_use_area_splits.json`, `data/us_minimum_wage.json`)은 이 값과 같지 않다. 고치지 않은 파일 가운데 `pooled_price_features.py`는 CRLF로 되돌리면 표의 값과 같고, geojson은 그대로 같다. milleans는 복사한 뒤에도 계속 바뀌었으므로 비교는 복사한 시점의 커밋과 한다. 주석 줄을 무시하고 비교하면 코드에서 다른 줄은 import 11줄과 위 문자열 1줄뿐이다.

```bash
git -C C:/pywork/milleans show 97bed1e7a:investor_tools/modeling/builders_model.py | diff --strip-trailing-cr -I '^ *#' - backend/app/model/builders_model.py
```

## 새로 만든 파일

- `bundle.py`(이번 학기에 새로 씀, 커밋 `5caa91b`): `tools/train_bundle.py`가 만든 학습 번들을 읽어 학습에서 뺀 행을 추정한다.

아래 두 파일은 파일만 새로 만들고 내용은 원본에서 옮겼다(이전 작업).

- `proximity.py`: 원본 `modeling/create_training_dataset.py`(7,919줄, scikit-learn, requests, tqdm 의존)에서 모델이 쓰는 상수만 옮겼다(역세권 밴드 경계, 고속도로 밴드 경계, 수급 중립값). 원본 2213-2216, 2262, 2294행.
- `rail_access_kr.py`: 원본 `investor_tools/rail_access_kr.py`(Django `settings`와 matplotlib을 import함)에서 데이터가 필요 없는 함수(`coverable`, `month_key`, `site_key`, `frame_months`, `frame_keys`)를 그대로 옮겼다. 철도망과 인구로 접근도를 계산하는 부분은 옮기지 않았다.

## 가져오지 않은 것

- Django 앱 전체와 `.env`(AWS 키가 들어 있음).
- 철도망 원자료와 캐시(`data/cache/rail_kr` 98MB), 주민등록 인구(`data/cache/population/kr_jumin` 7.4MB), SGIS 행정동 경계(`data/cache/population/kr` 264MB), `rail_network_kr.py`, `population_radius.py`.
- `models/*.pkl`.

## 제약: 학습은 철도 데이터가 있는 곳에서

철도 접근 인구 항의 감쇠 모수(tau)는 `fit()`이 학습 중에 철도망과 인구로 매번 다시 계산하며 배운다. 그 데이터를 가져오지 않았으므로 이 복사본에서 한국 행이 있는 `fit()`은 `RailAccessError`로 멈춘다(항을 빼고 조용히 학습하지 않도록 일부러 그렇게 했다). 추정(`predict`, `predict_components`)은 학습된 spec이 있으면 된다. 행에 저장된 `rail_access`가 spec의 tau와 같고(`rail_access_tau`) 그 행의 월과 같은 달(`rail_access_month`)이어야 읽는다. 아니면 그 행은 NaN이라 가격이 나오지 않는다. milleans도 같은 방식으로 운영한다(서버는 모델을 돌리지 않고 로컬에서 계산한 값을 올린다).

## 학습은 이 복사본으로, 데이터는 커밋된 파일로 (2026-11-13)

`tools/train_bundle.py`는 milleans의 `builders_model`이 아니라 이 복사본(`app/model`)으로 학습하고, 철도 접근도 모듈만 milleans의 것을 끼운다(`tools/check_vendored_fit.py`와 같은 방식). 학습 데이터도 인자(`--dataset`)로 받는다. milleans의 작업 트리가 계속 바뀌기 때문이다. 2026-11-13에 보니 `builders_model.py`에 커밋되지 않은 변경(지하철 일자리 거점 접근도 항, 주택법 기준 주거 부분유형)이 있었고 학습 데이터도 국내 435행에서 470행으로 늘어 있었다. 그 모델로 학습한 spec을 이 복사본이 같은 값으로 추정한다고는 확인하지 않았다.

그래서 번들은 복사본의 모델과 커밋된 데이터 파일로 만든다. 번들에 쓴 데이터는 `git -C C:/pywork/milleans show f40c95ec:data/datasets/price_pooled_training_dataset.parquet`로 꺼낸다(기존 번들의 `milleans_head`이고, 국내 행 435개가 번들의 철도 접근도 행과 id까지 같다). 번들에는 데이터 파일과 복사본 모델의 SHA-256이 남는다(`dataset`, `model_sha256`).

## 실행 환경

원본 수치를 낸 환경과 같은 버전으로 고정했다(`requirements-model.txt`): numpy 2.2.6, pandas 2.2.2, scipy 1.13.1, shapely 2.1.2, pyarrow 24.0.0. pandas 3.x에서는 문자열 dtype과 복사 의미가 바뀌어, 같은 수치가 나온다고 확인하지 않았다.

## 재현 검증 (2026-11-03)

대상은 기획서 예시 화면의 장교동 한화빌딩(한화빌딩을 뺀 국내 434건으로 학습, 추정 6,638억 원).

1. milleans에서 `figures/loo_hanwha.py`와 같은 방식으로 다시 학습하니 추정 663,836,101,904.6378원, tau 13.887382657657653이 나왔다. 기획서에 쓴 `loo_hanwha.json`의 값과 소수점 아래까지 같다(학습 256초, 그 스크립트의 약 13분은 5겹 교차검증 포함).
2. **추정**: 그 spec과 한화빌딩 행(철도 접근도를 tau 13.887에서 계산해 저장한 열 포함)을 `backend/tests/fixtures/hanwha_loo/`에 넣고, milleans도 Django도 없는 이 환경에서 `predict_components`를 돌리면 총액 663,836,101,904.6378원, 토지 166,028,590,767.5611원, 건물 497,807,511,137.0767원으로 milleans와 같다. `tests/test_model_reproduction.py`가 이를 고정한다.
3. **학습**: 복사본의 `fit()`을 milleans 환경에서 돌리되 철도 접근도 모듈만 원본으로 바꿔 끼웠다(`tools/check_vendored_fit.py`). 학습된 tau, 추정, spec 전체(`to_dict()`)가 같았고(307초), 미국 256행의 최저임금 조회도 원본과 같았다.
4. 한 번 만든 fixture는 `tools/export_loo_fixture.py`(milleans 환경)로 다시 만들 수 있다. 그 스크립트가 쓰는 파일 이름은 `loo_spec.json`, `target_with_stored_rail_access.parquet`이고 fixture에서는 `spec.json`, `target.parquet`으로 바꿨다.

확인하지 않은 것: 철도 데이터 없이 이 복사본만으로 학습(할 수 없게 막아 뒀다), pandas 3.x에서의 결과, 미국 행으로 학습한 spec의 추정(최저임금 조회 자체는 위에서 같음을 확인).

# 배포

EC2 한 대에 compose로 전부 올린다(`docker-compose.prod.yml`): Postgres, 마이그레이션, API, 화면(Caddy). 학습은 하지 않는다. 학습은 철도 데이터가 있는 PC에서만 하고(`backend/tools/train_bundle.py`), 여기에는 결과만 올린다.

## 구성

| 서비스 | 하는 일 | 밖에 열림 |
|---|---|---|
| `web` | 빌드한 화면을 서빙하고 `/api/*`를 백엔드로 넘긴다. 도메인을 주면 HTTPS 인증서도 받는다 | 80, 443 |
| `backend` | FastAPI(`api` 이미지, 약 310MB) | 아니오 |
| `migrate` | 시작할 때 `alembic upgrade head`를 한 번 하고 끝난다 | 아니오 |
| `postgres` | pgvector 16. 데이터는 `pgdata` 볼륨 | 아니오 |
| `valuation-batch` | 번들로 추정 가치를 계산(`--profile batch`, 931MB). 보통은 로컬에서 계산하니 서버에는 안 올려도 된다 | 아니오 |

Neo4j는 지분 그래프를 만들 때 추가한다(지금은 쓰는 곳이 없다).

## 근거 Q&A를 켜려면

`POST /api/qa`는 Anthropic API를 부르고(크레딧이 든다) 질문을 벡터로 바꾸는 BGE-M3 모델(int8 약 570MB)을 API 컨테이너 안에서 돌린다.

1. `.env.prod`에 `ANTHROPIC_API_KEY`를 넣는다. 비워 두면 Q&A만 꺼지고 나머지는 그대로 돈다. `QA_DAILY_COST_CAP_USD`(기본 3달러)를 넘으면 그날은 답하지 않고, 하루는 **한국 시간 자정**에 바뀐다. 질문 하나는 `QA_QUESTION_COST_CAP_USD`(기본 1달러)를 넘으면 도구를 더 부르지 않고 멈춘다. **로그인이 아직 없으므로 공개 주소에서는 하루 한도가 지출의 상한이다.** 질문과 답은 `qa_log` 표에 남고(화면에도 그렇게 안내한다), Caddy는 `/api/qa`의 요청 본문을 8KB로 제한한다.
2. 모델 파일을 서버의 `backend/artifacts/bge-m3/`에 둔다. **`docker compose up` 전에 `mkdir -p backend/artifacts/bge-m3`로 폴더를 먼저 만든다.** 없으면 Docker가 root 소유로 만들어 서버에서 모델을 내려받을 수 없다. 서버에서 `python -m app.qa.embedding download`로 받거나 로컬 폴더를 `scp`한다. 폴더는 컨테이너에 읽기 전용으로 붙는다.
3. 색인(chunk 표)은 로컬에서 만들어(`python -m app.qa index`) DB 덤프에 실어 올린다. 서버에서 공시를 받아 임베딩하지 않는다.
4. 메모리와 시간: 모델을 올린 프로세스가 약 950MB를 쓴다(Docker 이미지에서 측정, 질문 하나를 벡터로 바꾸고 난 뒤의 최대치). 그래서 t3.small(2GB)은 빠듯하고 t3.medium(4GB) 이상을 권한다. 첫 질문은 모델을 여느라 약 10초 걸리고 그다음부터 질문 벡터화는 0.5초 안팎이다. 모델 파일이 없으면 Q&A는 낱말 검색만으로 계속 동작한다(정확도는 낮아진다). Caddy는 `/api/qa`를 압축 없이 바로 흘려 보낸다(SSE).

## 한 PC에서 시험하기

```bash
cp .env.prod.example .env.prod      # POSTGRES_PASSWORD를 채운다. 같은 PC에 80이 쓰이면 WEB_PORT=8080, WEB_TLS_PORT=8443
docker compose -f docker-compose.prod.yml --env-file .env.prod up -d --build
curl http://localhost/api/health
```

## EC2에 올리기(처음 한 번)

1. 인스턴스: Amazon Linux 2023 또는 Ubuntu 24.04, t3.small(메모리 2GB) 이상, 디스크 20GB 이상. 계정 예산 알림을 먼저 걸어 둔다
2. 보안그룹: 80, 443은 전체에, 22(SSH)는 내 IP에서만. 5432와 8000은 열지 않는다
3. Docker와 compose 플러그인을 설치한다
4. `git clone`, `mkdir -p backend/artifacts/bge-m3`(Q&A 모델 폴더. 위 "근거 Q&A를 켜려면" 2번), `.env.prod` 작성(`SITE_ADDRESS`에 도메인을 넣으려면 DNS A 레코드가 이 서버의 IP를 가리켜야 한다), 위 `up -d --build`
5. 데이터는 로컬 DB를 덤프해 올린다(아래)

## 로컬에서 계산하고 결과를 올리기(매달)

```bash
# 이 PC: 학습(milleans venv) -> 번들 -> 개발 DB에 계산. 데이터와 빼는 행은 README "편입가 검증"
cd backend && .venv/Scripts/python -m app.asset_links && cd ..
python backend/tools/train_bundle.py --dataset backend/artifacts/price_pooled_training_dataset-f40c95ec.parquet --out backend/artifacts/kr-2026-12-01.json $(cd backend && .venv/Scripts/python -m app.asset_links --train-args)
cd backend && .venv/Scripts/python -m app.valuation_batch --bundle artifacts/kr-2026-12-01.json && cd ..

# 개발 DB를 덤프해 서버로 옮기고 복원한다
COMPOSE_FILE=docker-compose.yml ENV_FILE= deploy/backup.sh          # backups/reit-....dump
scp backups/reit-....dump ec2:~/reit-second-opinion/backups/
ssh ec2 'cd reit-second-opinion && deploy/restore.sh backups/reit-....dump --yes'
```

DB는 작다(표본 729행, 차입 357건). 통째로 덮어쓰지만, 서버에서 쌓이는 질문 기록(`qa_log`)만은 `restore.sh`가 지금 것을 그대로 두고 덤프 안의 것은 버린다. 이 표는 사용자 질문이고 하루 비용 한도를 세는 근거이기도 해서, 덮어쓰면 그날 쓴 비용이 0으로 돌아가 한도가 풀리기 때문이다. 복원 전에 떠 둔 기록은 되돌린 뒤에 지우고, 되돌리지 못하면 `backups/`에 남긴다. 운영 DB의 백업으로 새 서버를 되살릴 때는 `--qa-log-from-dump`를 붙여 덤프 안의 질문 기록을 그대로 쓴다. 서버에서 직접 쌓는 데이터가 더 생기면(수집 에이전트 등) 이 방식은 바꿔야 한다.

## 백업

`deploy/backup.sh`가 `backups/`에 덤프를 만든다. 서버에서는 cron으로 매일 돌리고 S3나 내 PC로 복사해 둔다. 복원은 `deploy/restore.sh`. 복원이 되는지는 한 번 해 봐야 안다.

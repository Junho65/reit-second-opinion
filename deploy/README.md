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
4. `git clone`, `.env.prod` 작성(`SITE_ADDRESS`에 도메인을 넣으려면 DNS A 레코드가 이 서버의 IP를 가리켜야 한다), 위 `up -d --build`
5. 데이터는 로컬 DB를 덤프해 올린다(아래)

## 로컬에서 계산하고 결과를 올리기(매달)

```bash
# 이 PC: 학습(milleans venv) -> 번들 -> 개발 DB에 계산
python backend/tools/train_bundle.py --out backend/artifacts/kr-2026-12-01.json --exclude-ids 624
cd backend && .venv/Scripts/python -m app.valuation_batch --bundle artifacts/kr-2026-12-01.json && cd ..

# 개발 DB를 덤프해 서버로 옮기고 복원한다
COMPOSE_FILE=docker-compose.yml ENV_FILE= deploy/backup.sh          # backups/reit-....dump
scp backups/reit-....dump ec2:~/reit-second-opinion/backups/
ssh ec2 'cd reit-second-opinion && deploy/restore.sh backups/reit-....dump --yes'
```

DB는 작다(표본 729행, 차입 357건). 통째로 덮어쓰므로, 서버에서 직접 쌓는 데이터가 생기면(수집 에이전트 등) 이 방식은 바꿔야 한다.

## 백업

`deploy/backup.sh`가 `backups/`에 덤프를 만든다. 서버에서는 cron으로 매일 돌리고 S3나 내 PC로 복사해 둔다. 복원은 `deploy/restore.sh`. 복원이 되는지는 한 번 해 봐야 안다.

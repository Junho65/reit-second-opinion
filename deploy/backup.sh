#!/usr/bin/env bash
# DB를 backups/ 폴더에 덤프 파일로 저장하고 그 경로를 출력한다.
#   deploy/backup.sh                                   # 운영 DB(docker-compose.prod.yml, .env.prod)
#   COMPOSE_FILE=docker-compose.yml ENV_FILE= deploy/backup.sh   # 로컬 DB
set -euo pipefail
cd "$(dirname "$0")/.."

COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
ENV_FILE="${ENV_FILE-.env.prod}"
compose=(docker compose -f "$COMPOSE_FILE")
[ -n "$ENV_FILE" ] && compose+=(--env-file "$ENV_FILE")

mkdir -p backups
out="backups/reit-$(date +%Y%m%d-%H%M%S).dump"
"${compose[@]}" exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" -Fc "$POSTGRES_DB"' > "$out"
echo "$out"

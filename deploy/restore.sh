#!/usr/bin/env bash
# 덤프 파일로 DB를 되돌린다. 지금 있는 테이블과 데이터는 덤프의 것으로 덮어쓴다.
#   deploy/restore.sh backups/reit-20261105-120000.dump          # 운영 DB
#   deploy/restore.sh backups/reit-20261105-120000.dump --yes    # 확인 없이
# 개발 DB를 덤프해 운영 DB에 올리는 것이 "로컬에서 계산하고 결과만 올리는" 방법이다.
set -euo pipefail
cd "$(dirname "$0")/.."

dump="${1:?덤프 파일 경로를 준다}"
[ -f "$dump" ] || { echo "파일이 없다: $dump" >&2; exit 1; }

COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
ENV_FILE="${ENV_FILE-.env.prod}"
compose=(docker compose -f "$COMPOSE_FILE")
[ -n "$ENV_FILE" ] && compose+=(--env-file "$ENV_FILE")

if [ "${2:-}" != "--yes" ]; then
  read -r -p "$COMPOSE_FILE의 DB를 $dump 로 덮어쓴다. 계속할까요? [y/N] " answer
  [ "$answer" = "y" ] || { echo "취소"; exit 1; }
fi

"${compose[@]}" exec -T postgres sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists --no-owner --no-privileges' < "$dump"
echo "복원 완료: $dump"

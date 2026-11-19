#!/usr/bin/env bash
# 덤프 파일로 DB를 되돌린다. 지금 있는 테이블과 데이터는 덤프의 것으로 덮어쓴다. 단, 질문 기록(qa_log)은 지금 DB의 것을 그대로 둔다.
#   deploy/restore.sh backups/reit-20261105-120000.dump          # 운영 DB
#   deploy/restore.sh backups/reit-20261105-120000.dump --yes    # 확인 없이
#   deploy/restore.sh backups/reit-20261105-120000.dump --qa-log-from-dump   # 질문 기록도 덤프의 것으로(운영 DB의 백업을 되살릴 때)
# 개발 DB를 덤프해 운영 DB에 올리는 것이 "로컬에서 계산하고 결과만 올리는" 방법이다.
# 복원이 끝나면 지분 그래프(Neo4j)도 Postgres에서 다시 만든다(backend와 neo4j가 떠 있을 때).
#
# qa_log는 이 DB에서 쌓인 사용자 질문과 비용 기록이고, 하루 비용 한도(QA_DAILY_COST_CAP_USD)도 이 표의 오늘 비용으로 센다.
# 개발 PC의 덤프를 그대로 덮어쓰면 운영의 질문 기록이 사라지고 그날 쓴 비용이 0으로 돌아가 한도가 풀린다(개발 중 시험 질문이 대신 들어오기도 한다).
# 그래서 복원 전에 지금 DB의 qa_log 행을 backups/에 따로 떠 두었다가, 복원이 끝나면 덤프에서 온 qa_log를 비우고 그 행을 되돌린다.
# 운영 DB의 백업으로 새 서버를 되살릴 때는 --qa-log-from-dump로 덤프 안의 질문 기록을 그대로 쓴다.
set -euo pipefail
cd "$(dirname "$0")/.."

dump=""
assume_yes=0
qa_from_dump=0
for arg in "$@"; do
  case "$arg" in
    --yes) assume_yes=1 ;;
    --qa-log-from-dump) qa_from_dump=1 ;;
    -*) echo "알 수 없는 옵션: $arg" >&2; exit 1 ;;
    *) dump="$arg" ;;
  esac
done
[ -n "$dump" ] || { echo "덤프 파일 경로를 준다" >&2; exit 1; }
[ -f "$dump" ] || { echo "파일이 없다: $dump" >&2; exit 1; }

COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
ENV_FILE="${ENV_FILE-.env.prod}"
compose=(docker compose -f "$COMPOSE_FILE")
[ -n "$ENV_FILE" ] && compose+=(--env-file "$ENV_FILE")

if [ "$assume_yes" != 1 ]; then
  if [ "$qa_from_dump" = 1 ]; then note="질문 기록 qa_log도 덤프의 것으로 바뀐다"; else note="질문 기록 qa_log는 지금 것을 유지한다"; fi
  read -r -p "$COMPOSE_FILE의 DB를 $dump 로 덮어쓴다($note). 계속할까요? [y/N] " answer
  [ "$answer" = "y" ] || { echo "취소"; exit 1; }
fi

# SQL은 표준 입력으로 준다(따옴표 이스케이프를 피하려고). 결과는 머리글 없이 값만 나온다.
sql() { "${compose[@]}" exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -tA'; }

keep=""
if [ "$qa_from_dump" != 1 ]; then
  exists=$(echo "SELECT to_regclass('public.qa_log') IS NOT NULL" | sql)   # t 또는 f
  if [ "$exists" = "t" ]; then
    mkdir -p backups
    keep="backups/qa_log-before-restore-$(date +%Y%m%d-%H%M%S).dump"
    "${compose[@]}" exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" -Fc --data-only --table=qa_log "$POSTGRES_DB"' > "$keep"
  fi
fi

"${compose[@]}" exec -T postgres sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists --no-owner --no-privileges' < "$dump"

if [ "$qa_from_dump" != 1 ]; then
  exists=$(echo "SELECT to_regclass('public.qa_log') IS NOT NULL" | sql)
  if [ "$exists" = "t" ]; then
    echo "TRUNCATE qa_log" | sql > /dev/null   # 덤프에서 온 기록은 버린다
    if [ -n "$keep" ]; then
      if ! "${compose[@]}" exec -T postgres sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --data-only --no-owner --no-privileges' < "$keep"; then
        echo "복원은 끝났지만 이전 질문 기록을 되돌리지 못했다(qa_log가 비어 있다). 떠 둔 파일을 보관한다: $keep" >&2
        exit 1
      fi
      echo "SELECT setval(pg_get_serial_sequence('qa_log', 'id'), COALESCE(MAX(id), 1), COUNT(*) > 0) FROM qa_log" | sql > /dev/null
      rm -f "$keep"
    fi
  elif [ -n "$keep" ]; then
    echo "복원한 덤프에 qa_log 표가 없다. 이전 질문 기록은 이 파일에 있다. 마이그레이션 뒤에 올린다: $keep" >&2
  fi
fi
# 지분 그래프(Neo4j)는 Postgres의 사본이다. 복원한 데이터로 다시 만들지 않으면 지난 그래프가 남는다.
# backend와 neo4j가 둘 다 떠 있을 때만 한다(없으면 어떻게 하는지만 알려 준다).
running=$("${compose[@]}" ps --status running --services 2>/dev/null || true)
graph_cmd="${compose[*]} exec backend python -m app.ownership load"
if grep -qx neo4j <<<"$running" && grep -qx backend <<<"$running"; then
  ready=0
  for _ in $(seq 1 12); do   # neo4j가 막 떴으면 연결될 때까지 기다린다(최대 1분)
    if "${compose[@]}" exec -T backend python -c "from app.ownership.store import Neo4jStore, connect; Neo4jStore(connect()).ping()" >/dev/null 2>&1; then ready=1; break; fi
    sleep 5
  done
  if [ "$ready" != 1 ] || ! "${compose[@]}" exec -T backend python -m app.ownership load; then
    echo "복원은 끝났지만 지분 그래프를 다시 올리지 못했다. neo4j가 뜬 뒤 다시 실행한다: $graph_cmd" >&2
    exit 1
  fi
else
  echo "neo4j나 backend가 떠 있지 않아 지분 그래프는 다시 올리지 않았다. 띄운 뒤: $graph_cmd"
fi
echo "복원 완료: $dump"

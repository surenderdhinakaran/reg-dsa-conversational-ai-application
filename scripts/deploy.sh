#!/usr/bin/env bash
# Safe redeploy of the chatbot backend on a single VM, keeping the SQLite data.
#
# Run from the repository root on the VM:
#     ./scripts/deploy.sh                 # build the image here, then redeploy
#     DRY_RUN=1 ./scripts/deploy.sh       # print every step without changing anything
#
# Steps:
#   1. Refuse to run if the data folder is missing (the database lives there).
#   2. Build or pull the new image while the old container keeps serving users.
#   3. Stop the old container gently, so running chats finish and usage analytics are flushed.
#   4. Back up every SQLite database in the data folder (safe: nothing is writing),
#      check the copies, and keep only the newest KEEP_BACKUPS backups.
#   5. Start the new container with the same data volume, then wait for /health.
#   6. If it does not become healthy, put the old container back and exit with an error.
#
# Every setting below can be overridden from the environment, e.g. DOCKER="sudo docker".
set -euo pipefail

DOCKER="${DOCKER:-docker}"
CONTAINER="${CONTAINER:-distribution-db-chatbot}"
IMAGE="${IMAGE:-distribution-db-chatbot:latest}"
IMAGE_SOURCE="${IMAGE_SOURCE:-build}"          # build | pull | none
DATA_DIR="${DATA_DIR:-$PWD/data}"
CREDENTIALS_DIR="${CREDENTIALS_DIR:-$PWD/credentials}"
ENV_FILE="${ENV_FILE:-}"                       # e.g. .env; leave empty when settings come from AWS Secrets Manager
APP_SECRETS_NAME="${APP_SECRETS_NAME:-}"       # only needed when the image was not built with it
STOP_TIMEOUT="${STOP_TIMEOUT:-60}"
KEEP_BACKUPS="${KEEP_BACKUPS:-7}"
HEALTH_URL="${HEALTH_URL:-http://localhost:8000/health}"
HEALTH_WAIT="${HEALTH_WAIT:-180}"
EXTRA_RUN_ARGS="${EXTRA_RUN_ARGS:-}"           # anything else the current docker run uses
DRY_RUN="${DRY_RUN:-0}"

BACKUP_ROOT="$DATA_DIR/backups"
PREVIOUS="$CONTAINER-previous"
STAMP="$(date +%Y%m%d-%H%M%S)"

log() { printf '[deploy %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
fail() { log "ERROR: $*"; exit 1; }
run() {
    log "+ $*"
    if [ "$DRY_RUN" != "1" ]; then "$@"; fi
}
docker_cmd() { run $DOCKER "$@"; }   # DOCKER may be "sudo docker", so it is split on purpose
container_exists() { $DOCKER container inspect "$1" >/dev/null 2>&1; }

# ---------------------------------------------------------------- 1. preflight
[ -d "$DATA_DIR" ] || fail "data folder $DATA_DIR not found. Run from the repository root or set DATA_DIR. Refusing to deploy: the database lives there."
if [ -n "$ENV_FILE" ] && [ ! -f "$ENV_FILE" ]; then fail "ENV_FILE=$ENV_FILE not found"; fi
command -v curl >/dev/null || fail "curl is required for the health check"
$DOCKER version >/dev/null 2>&1 || fail "cannot run '$DOCKER'. Try DOCKER=\"sudo docker\""
log "data folder: $DATA_DIR"

# ---------------------------------------------------------------- 2. new image (old container still serving)
case "$IMAGE_SOURCE" in
    build) docker_cmd build -t "$IMAGE" . ;;
    pull) docker_cmd pull "$IMAGE" ;;
    none) log "using existing image $IMAGE" ;;
    *) fail "IMAGE_SOURCE must be build, pull or none" ;;
esac
if [ "$DRY_RUN" != "1" ] && ! $DOCKER image inspect "$IMAGE" >/dev/null 2>&1; then fail "image $IMAGE not found"; fi

# ---------------------------------------------------------------- 3. stop gently
had_old=0
if container_exists "$CONTAINER"; then
    had_old=1
    log "stopping $CONTAINER (up to ${STOP_TIMEOUT}s for running chats to finish)"
    docker_cmd stop -t "$STOP_TIMEOUT" "$CONTAINER"
else
    log "no running $CONTAINER found: first deploy"
fi

# ---------------------------------------------------------------- 4. back up the databases
backup_dir="$BACKUP_ROOT/$STAMP"
mapfile -t databases < <(find "$DATA_DIR" -path "$BACKUP_ROOT" -prune -o -type f -name '*.db' -print 2>/dev/null)
if [ "${#databases[@]}" -eq 0 ]; then
    log "no .db files yet: nothing to back up"
else
    run mkdir -p "$backup_dir"
    for db in "${databases[@]}"; do
        rel="${db#"$DATA_DIR"/}"
        run mkdir -p "$backup_dir/$(dirname "$rel")"
        for f in "$db" "$db-wal" "$db-shm"; do
            if [ -f "$f" ]; then run cp -p "$f" "$backup_dir/$(dirname "$rel")/"; fi
        done
    done
    if [ "$DRY_RUN" != "1" ]; then
        # Check the copies with the image's own Python (the VM may not have sqlite3).
        $DOCKER run --rm --entrypoint python -v "$backup_dir:/backup:ro" "$IMAGE" -c '
import pathlib, sqlite3, sys
bad = 0
for p in sorted(pathlib.Path("/backup").rglob("*.db")):
    ok = sqlite3.connect(f"file:{p}?mode=ro", uri=True).execute("PRAGMA quick_check").fetchone()[0]
    rel = p.relative_to(pathlib.Path("/backup"))
    print(f"  backup {rel}: {ok}")
    bad += ok != "ok"
sys.exit(1 if bad else 0)
' || log "WARNING: a backup copy failed its integrity check; the original may already be damaged. Continuing; investigate before deleting backups."
    fi
    log "backup saved: $backup_dir"
    if [ "$DRY_RUN" != "1" ]; then
        # Keep the newest KEEP_BACKUPS backup folders.
        mapfile -t old < <(ls -1d "$BACKUP_ROOT"/*/ 2>/dev/null | sort | head -n -"$KEEP_BACKUPS")
        for d in "${old[@]}"; do run rm -rf "$d"; done
    fi
fi

# ---------------------------------------------------------------- 5. start the new container
if [ "$had_old" = "1" ]; then
    if container_exists "$PREVIOUS"; then docker_cmd rm -f "$PREVIOUS"; fi
    docker_cmd rename "$CONTAINER" "$PREVIOUS"
fi

run_args=(run -d --name "$CONTAINER" --network host --restart unless-stopped
          --stop-timeout "$STOP_TIMEOUT" -v "$DATA_DIR:/app/data")
if [ -d "$CREDENTIALS_DIR" ]; then run_args+=(-v "$CREDENTIALS_DIR:/app/credentials:ro"); fi
if [ -n "$ENV_FILE" ]; then
    run_args+=(--env-file "$ENV_FILE")
    # Also mount it read-only so settings the app re-reads at runtime (the Cloud Billing
    # API key for automatic price updates) apply within minutes after editing .env,
    # without recreating the container.
    run_args+=(-v "$(cd "$(dirname "$ENV_FILE")" && pwd)/$(basename "$ENV_FILE"):/app/.env:ro")
fi
if [ -n "$APP_SECRETS_NAME" ]; then run_args+=(-e "APP_SECRETS_NAME=$APP_SECRETS_NAME"); fi
# shellcheck disable=SC2206
if [ -n "$EXTRA_RUN_ARGS" ]; then run_args+=($EXTRA_RUN_ARGS); fi
run_args+=("$IMAGE")
docker_cmd "${run_args[@]}"

rollback() {
    log "new container is not healthy; last log lines:"
    $DOCKER logs --tail 40 "$CONTAINER" 2>&1 || true
    docker_cmd rm -f "$CONTAINER"
    if [ "$had_old" = "1" ]; then
        docker_cmd rename "$PREVIOUS" "$CONTAINER"
        docker_cmd start "$CONTAINER"
        fail "rolled back to the previous container (the database was not changed by the failed start beyond additive analytics tables)"
    fi
    fail "first deploy failed; nothing to roll back to"
}

if [ "$DRY_RUN" = "1" ]; then
    log "dry run: would wait up to ${HEALTH_WAIT}s for $HEALTH_URL"
    exit 0
fi

log "waiting up to ${HEALTH_WAIT}s for $HEALTH_URL"
deadline=$((SECONDS + HEALTH_WAIT))
until curl -fsS -m 5 "$HEALTH_URL" >/dev/null 2>&1; do
    if [ "$($DOCKER inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != "true" ] || [ $SECONDS -ge $deadline ]; then
        rollback
    fi
    sleep 3
done

# ---------------------------------------------------------------- 6. done
log "healthy. Startup lines:"
$DOCKER logs "$CONTAINER" 2>&1 | grep -E "Analytics schema ready|recovered|Loaded [0-9]+ settings|LLM backend|Refusing" | tail -10 || true
if [ "$had_old" = "1" ]; then docker_cmd rm "$PREVIOUS"; fi
log "deploy finished. Backup: ${backup_dir:-none}"

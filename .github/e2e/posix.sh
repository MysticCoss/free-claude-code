#!/bin/bash
# The fork's in-app update, end to end, on a GitHub-hosted Linux or macOS runner
# with FCC started from a terminal; then real requests through the updated server.
# Run by .github/workflows/release-gate.yml, which sets the E2E_* variables.
# usage: posix.sh <published|auto|desktop-auto|server-manual|cli>
#
# published     : a published version (main, or an older release) updates itself
#                 to the branch with its own guardian, "Update" as the Admin UI asks.
# auto          : the branch, installed with a lower version, updates itself
#                 automatically, so with the branch's own guardian.
# desktop-auto  : the same for FCC Desktop (macOS).
# server-manual : the branch's own guardian, "Update" as the Admin UI asks.
# cli           : the branch's own fcc-update, from a terminal.
#
# A fresh HOME and, on Linux, every system tool but Git and Node. Written for the
# bash 3.2 that macOS ships, which also runs the update guardian.
set -u

SCENARIO="${1:?scenario}"
if [ "${GITHUB_ACTIONS:-}" != true ] || [ "${RUNNER_ENVIRONMENT:-}" != github-hosted ]; then
    echo "This script only runs on a GitHub-hosted runner." >&2
    exit 2
fi
need() { for name in "$@"; do eval "value=\"\${$name:-}\""; [ -n "$value" ] || { echo "$name is not set" >&2; exit 2; }; done; } # bash 3.2
need E2E_REPO E2E_BRANCH E2E_TARGET E2E_PYTHON
SYSTEM="$(uname -s)"
case "$SCENARIO" in
published) need E2E_PUBLISHED_REPO E2E_PUBLISHED_REF E2E_PUBLISHED_VERSION E2E_PUBLISHED_PYTHON ;;
auto | server-manual | cli) ;;
desktop-auto) [ "$SYSTEM" = Darwin ] || { echo "desktop-auto runs on macOS only" >&2; exit 2; } ;;
*) echo "unknown scenario $SCENARIO" >&2; exit 2 ;;
esac
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$E2E_REPO"
BRANCH="$E2E_BRANCH"
TARGET="$E2E_TARGET"
PYTHON="$E2E_PYTHON"
OLD="6.19.60+f1.0"
PUBLISHED_REPO="${E2E_PUBLISHED_REPO:-}"
PUBLISHED_REF="${E2E_PUBLISHED_REF:-}"
PUBLISHED="${E2E_PUBLISHED_VERSION:-}"
PUBLISHED_AS="${E2E_PUBLISHED_AS:-}"
PUBLISHED_PYTHON="${E2E_PUBLISHED_PYTHON:-}"
PORT=8082
DESKTOP_PORT=8083
PROVIDER_PORT=18999
AREA="${RUNNER_TEMP:?}/fcc"
FRESH="$AREA/home"
OUT="$AREA/out"
BIN="$FRESH/.local/bin"
FAILED=0
STAGE=""

mkdir -p "$FRESH/.fcc" "$AREA/tmp" "$AREA/work" "$OUT"

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$OUT/run.log"; }
check() { if [ "$2" = 1 ]; then log "PASS $1 ${3:-}"; else log "FAIL $1 ${3:-}"; FAILED=1; fi; }
fatal() { log "FATAL $*"; FAILED=1; finish; }
if [ "$SYSTEM" = Darwin ]; then
    SYSTEM_PATH="/usr/bin:/bin:/usr/sbin:/sbin"
else
    mkdir -p "$AREA/system"
    for tool in /usr/bin/*; do
        case "${tool##*/}" in git* | node* | npm* | npx* | corepack* | codex* | claude* | pwsh*) continue ;; esac
        ln -sf "$tool" "$AREA/system/${tool##*/}"
    done
    SYSTEM_PATH="$AREA/system"
fi
run() { # every FCC, uv and client process runs in this environment
    env -i HOME="$FRESH" USER="${USER:-runner}" LOGNAME="${LOGNAME:-runner}" SHELL=/bin/bash LANG=en_US.UTF-8 \
        TMPDIR="$AREA/tmp" PATH="$BIN:$SYSTEM_PATH" "$@"
}
json() { /usr/bin/python3 -c 'import json,sys
try: value = json.load(sys.stdin)
except Exception: sys.exit(0)
value = value.get(sys.argv[1]) if isinstance(value, dict) else None
print("" if value is None else value)' "$1"; }
get() { curl -fsS --max-time "${2:-60}" "http://127.0.0.1:$PORT$1" 2>/dev/null; }
post() { curl -fsS --max-time 90 -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$PORT$1" 2>/dev/null; }
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_up() { for _ in $(seq 1 "${1:-240}"); do [ "$(get /health 5 | json status)" = healthy ] && return 0; sleep 1; done; return 1; }
stop_fcc() { pkill -f "$FRESH/" 2>/dev/null; for _ in $(seq 1 60); do port_open "$PORT" || return 0; sleep 1; done; return 1; }

finish() {
    if [ "$FAILED" != 0 ]; then
        for file in "$FRESH/.fcc/update/progress.json" "$FRESH/.fcc/tmp/update/guardian.log" "$FRESH/.fcc/tmp/update/install.err" \
            "$FRESH/.fcc/tmp/update/pytest.err" "$FRESH/.fcc/tmp/update/export.err" "$FRESH/.fcc/tmp/update/check.out" \
            "$FRESH/.fcc/tmp/update/check.err" "$OUT"/*.txt "$OUT/server.log"; do
            [ -f "$file" ] && { echo "::group::$(basename "$file") (last 25 lines)"; tail -25 "$file" | cut -c1-300; echo "::endgroup::"; }
        done
    fi
    if [ -f "$FRESH/.fcc/tmp/update/pytest.out" ]; then
        echo "::group::pytest.out (failures and summary)"
        grep -E '^(FAILED|ERROR) |passed|failed' "$FRESH/.fcc/tmp/update/pytest.out" | tail -60 | cut -c1-250
        echo "::endgroup::"
        [ "$STAGE" = error ] && { echo "::group::pytest.out (last 160 lines)"; tail -160 "$FRESH/.fcc/tmp/update/pytest.out" | cut -c1-250; echo "::endgroup::"; }
    fi
    mkdir -p "$OUT/work" "$OUT/logs"
    find "$FRESH/.fcc/tmp/update" -maxdepth 1 -type f ! -name source.zip -exec cp {} "$OUT/work/" \; 2>/dev/null
    cp "$FRESH/.fcc/logs/"* "$OUT/logs/" 2>/dev/null
    stop_fcc || true
    pkill -f "probe.py serve" 2>/dev/null
    echo "===== $SYSTEM $SCENARIO ($BRANCH) ====="
    cat "$OUT/run.log"
    if [ "$FAILED" = 0 ]; then echo "RESULT $SCENARIO PASS"; else echo "RESULT $SCENARIO FAIL"; fi
    exit "$FAILED"
}

write_config() {
    cat >"$FRESH/.fcc/.env" <<EOF
MODEL=llamacpp/test-model
LLAMACPP_BASE_URL=http://127.0.0.1:$PROVIDER_PORT/v1
PROVIDER_RATE_LIMIT=1000
PROVIDER_RATE_WINDOW=1
PROVIDER_MAX_CONCURRENCY=16
MESSAGING_PLATFORM=none
VOICE_NOTE_ENABLED=false
FCC_OPEN_BROWSER=false
PROXY_AUTH_ENABLED=false
HOST=127.0.0.1
PORT=$PORT
ENABLE_CLAUDE_DESKTOP_3P=true
CLAUDE_DESKTOP_PORT=$DESKTOP_PORT
FCC_UPDATE_REPO=$REPO
FCC_UPDATE_BRANCH=$BRANCH
FCC_UPDATE_AUTO=$1
FCC_UPDATE_POLL_HOURS=0.01
EOF
}
version_is() {
    text="$(run "$BIN/fcc-server" --version 2>&1)"
    case "$text" in *"$2"*) check "$1 version is $2" 1 "$text" ;; *) check "$1 version is $2" 0 "$text" ;; esac
}
start_fcc() {
    log "starting $1"
    (cd "$FRESH" && run nohup "$BIN/$1" >>"$OUT/server.log" 2>&1 &)
    wait_up 240 || fatal "$1 did not start listening"
}
running_is() {
    if wait_up "${3:-360}"; then check "$1 server answers on $PORT" 1; else check "$1 server answers on $PORT" 0; return; fi
    current="$(get /admin/api/update | json current_version)"
    if [ "$current" = "$2" ]; then check "$1 server runs $2" 1; else check "$1 server runs $2" 0 "$current"; fi
    for _ in $(seq 1 30); do port_open "$DESKTOP_PORT" && break; sleep 1; done
    # A published version answers 503 while it still retries its provider, which
    # is deliberately unreachable before the update.
    served=0
    for _ in $(seq 1 40); do
        if curl -fsS --max-time 60 "http://127.0.0.1:$DESKTOP_PORT/v1/models" 2>/dev/null | grep -q '"data"'; then served=1; break; fi
        sleep 4
    done
    check "$1 port $DESKTOP_PORT serves the model list" "$served"
}
set_version() { # pyproject.toml, version: the first "version =" line is [project]'s
    awk -v version="$2" '!done && /^version = "/ { print "version = \"" version "\""; done = 1; next } { print }' "$1" >"$1.new" && mv "$1.new" "$1"
    grep -q "^version = \"$2\"\$" "$1" || fatal "the version of $1 was not set to $2"
}
unpack() { # url, folder: sets SRC to the source folder in it
    curl -fsSL --retry 5 -o "$AREA/$2.zip" "$1" || fatal "download of $1 failed"
    mkdir -p "$AREA/$2" && unzip -q "$AREA/$2.zip" -d "$AREA/$2" || fatal "$1 could not be extracted"
    SRC="$(find "$AREA/$2" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
}
install_pinned() { # python, source folder, log: as FCC's installer does, every dependency at its uv.lock version
    # Unpinned, uv takes the newest of each, and a dependency released since the
    # source was tested can break it before the update under test even starts.
    run uv export --project "$2" --frozen --no-default-groups --all-extras --no-emit-project --no-hashes \
        --format requirements.txt --color never --quiet --output-file "$AREA/$3-lock.txt" >"$OUT/$3-export.txt" 2>&1 ||
        fatal "the uv.lock of $2 could not be exported: $(tail -3 "$OUT/$3-export.txt")"
    sed -E 's/^([A-Za-z0-9][A-Za-z0-9._-]*==[^+;[:space:]]+)\+[^;[:space:]]+/\1/' "$AREA/$3-lock.txt" >"$AREA/$3-constraints.txt" ||
        fatal "the pins of $2 could not be written"
    run uv tool install --python "$1" --constraints "$AREA/$3-constraints.txt" --no-sources "free-claude-code@$2" >"$OUT/$3.txt" 2>&1
}
install_old() { # the branch itself, with a lower version
    log "installing the branch as $OLD"
    unpack "https://github.com/$REPO/archive/refs/heads/$BRANCH.zip" old
    src="$SRC"
    grep -q "^version = \"$TARGET\"\$" "$src/pyproject.toml" || fatal "the branch archive is not $TARGET: $(grep -m1 '^version = ' "$src/pyproject.toml")"
    set_version "$src/pyproject.toml" "$OLD"
    install_pinned "$PYTHON" "$src" install-old || fatal "installing the old build failed: $(tail -3 "$OUT/install-old.txt")"
    version_is before "$OLD"
}
install_published() {
    archive="https://github.com/$PUBLISHED_REPO/archive/$PUBLISHED_REF.zip"
    unpack "$archive" published
    src="$SRC"
    if [ -z "$PUBLISHED_AS" ]; then
        log "installing $PUBLISHED_REF, $PUBLISHED"
    else
        # The branch has no newer version: what is installed gets a lower one.
        log "installing $PUBLISHED_REF as $PUBLISHED_AS"
        set_version "$src/pyproject.toml" "$PUBLISHED_AS"
    fi
    install_pinned "$PUBLISHED_PYTHON" "$src" install-published ||
        fatal "installing the published version failed: $(tail -3 "$OUT/install-published.txt")"
    version_is published "$PUBLISHED"
}
offered() { # GitHub's raw cache may still serve an older pyproject.toml for a while
    for _ in $(seq 1 36); do
        answer="$(post /admin/api/update/check)"
        if [ "$(printf '%s' "$answer" | json update_available)" = True ] && [ "$(printf '%s' "$answer" | json latest_version)" = "$TARGET" ]; then
            check "$1 is offered $TARGET" 1
            return 0
        fi
        log "  not offered yet: $answer"
        sleep 10
    done
    check "$1 is offered $TARGET" 0 "$answer"
    return 1
}
apply_update() {
    answer="$(post /admin/api/update/apply)"
    if [ "$(printf '%s' "$answer" | json scheduled)" = True ]; then check "apply schedules the update" 1; else check "apply schedules the update" 0 "$answer"; fi
}
wait_update() {
    deadline=$(( $(date +%s) + ${1:-25} * 60 )); file="$FRESH/.fcc/update/progress.json"; last=""
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if [ -f "$file" ]; then
            now="$(json stage <"$file")"
            if [ -n "$now" ] && [ "$now" != "$last" ]; then last="$now"; log "guardian stage: $now $(json message <"$file") $(json error <"$file")"; fi
            case "$now" in done | error) STAGE="$now"; return 0 ;; esac
        fi
        sleep 2
    done
    STAGE="timeout after '$last'"
}
start_provider() {
    (run uv run --no-project --python "$PYTHON" "$HERE/probe.py" serve "$PROVIDER_PORT" >"$OUT/provider.txt" 2>&1 &)
    for _ in $(seq 1 60); do port_open "$PROVIDER_PORT" && return 0; sleep 1; done
    fatal "the stand-in provider did not start"
}
requests_work() { # real requests through the server that was just updated
    start_provider
    run uv run --no-project --python "$PYTHON" "$HERE/probe.py" check "$PORT" "$DESKTOP_PORT" >"$OUT/probe.txt" 2>&1; code=$?
    while IFS= read -r line; do log "  $line"; done <"$OUT/probe.txt"
    if [ "$code" = 0 ]; then check "real requests work" 1 "$(grep -c '^PASS' "$OUT/probe.txt") checks"; else check "real requests work" 0; fi
}
updated_is() {
    version_is "$1" "$TARGET"
    running_is "$1" "$TARGET"
    answer="$(post /admin/api/update/check)"
    if [ "$(printf '%s' "$answer" | json update_available)" = False ]; then check "no further update is offered" 1 "latest $(printf '%s' "$answer" | json latest_version)"; else check "no further update is offered" 0 "$answer"; fi
    requests_work
}

if [ "$SYSTEM" = Darwin ]; then name="macOS $(sw_vers -productVersion) $(uname -m)"; else name="$(. /etc/os-release; echo "$PRETTY_NAME") $(uname -m)"; fi
log "scenario $SCENARIO on $name: $REPO $BRANCH ($TARGET); guardian shell: $(run bash --version | head -n 1)"
[ "$SCENARIO" = published ] && log "published: $PUBLISHED_REPO $PUBLISHED_REF as $PUBLISHED, Python $PUBLISHED_PYTHON"
for tool in git node npm python3 unzip timeout uv; do log "  $tool: $(run sh -c "command -v $tool" || echo none)"; done
run sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh' >"$OUT/uv-install.txt" 2>&1 || fatal "uv installer failed: $(tail -3 "$OUT/uv-install.txt")"
log "$(run uv --version)"
port_open "$PORT" && fatal "port $PORT is in use"

case "$SCENARIO" in
published)
    write_config false
    install_published
    start_fcc fcc-server
    running_is published "$PUBLISHED"
    if offered "the published version"; then
        apply_update
        wait_update
        if [ "$STAGE" = done ]; then check "its guardian installs the update" 1; updated_is after; else check "its guardian installs the update" 0 "$STAGE"; fi
    fi
    ;;
auto | desktop-auto)
    program=fcc-server; [ "$SCENARIO" = desktop-auto ] && program=fcc-desktop
    write_config true
    install_old
    start_fcc "$program"
    running_is before "$OLD"
    wait_update
    if [ "$STAGE" = done ]; then
        check "automatic update finished" 1
        updated_is after
        check "$program was started again" "$(pgrep -f "/bin/$program" >/dev/null && echo 1 || echo 0)"
    else
        check "automatic update finished" 0 "$STAGE"
    fi
    ;;
server-manual)
    write_config false
    install_old
    start_fcc fcc-server
    running_is before "$OLD"
    if offered "the old build"; then
        apply_update
        wait_update
        if [ "$STAGE" = done ]; then check "update finished" 1; updated_is after; else check "update finished" 0 "$STAGE"; fi
    fi
    ;;
cli)
    write_config false
    install_old
    run "$BIN/fcc-update" >"$OUT/fcc-update.txt" 2>&1; code=$?
    if [ "$code" = 0 ]; then check "fcc-update exits 0" 1; else STAGE=error; check "fcc-update exits 0" 0 "exit $code"; fi
    version_is after "$TARGET"
    run "$BIN/fcc-update" >"$OUT/again.txt" 2>&1; code=$?
    if [ "$code" = 0 ]; then check "a second fcc-update has nothing to do" 1 "$(cat "$OUT/again.txt")"; else check "a second fcc-update has nothing to do" 0 "exit $code"; fi
    start_fcc fcc-server
    updated_is started
    ;;
esac
finish

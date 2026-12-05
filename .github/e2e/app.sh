#!/bin/bash
# The fork's in-app update of FCC started from the macOS app, on a GitHub-hosted
# runner that is first made to look like a new Mac: no Xcode, no Command Line
# Tools (hence no Git), and an app that has only the PATH which Finder gives it.
# Run by .github/workflows/release-gate.yml, which sets the E2E_* variables.
# usage: app.sh <app-published|app-self>
#
# app-published : a published version (main) in the script app that its
#                 installer made: "Update" from the app, then the app once more.
# app-self      : the branch, installed with a lower version, in such an app
#                 updates itself automatically, so with the branch's own guardian
#                 and app refresh; then the app once more.
set -u

SCENARIO="${1:?scenario}"
case "$SCENARIO" in app-published | app-self) ;; *) echo "unknown scenario $SCENARIO" >&2; exit 2 ;; esac
if [ "${GITHUB_ACTIONS:-}" != true ] || [ "${RUNNER_ENVIRONMENT:-}" != github-hosted ]; then
    echo "This script only runs on a GitHub-hosted runner." >&2
    exit 2
fi
need() { for name in "$@"; do eval "value=\"\${$name:-}\""; [ -n "$value" ] || { echo "$name is not set" >&2; exit 2; }; done; } # bash 3.2
need E2E_REPO E2E_BRANCH E2E_TARGET E2E_PYTHON
[ "$SCENARIO" = app-published ] && need E2E_PUBLISHED_REPO E2E_PUBLISHED_REF E2E_PUBLISHED_VERSION E2E_PUBLISHED_PYTHON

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
PROVIDER_PORT=18999
PORT=8082
DESKTOP_PORT=8083
AREA="${RUNNER_TEMP:?}/fcc"
OUT="$AREA/out"
BIN="$HOME/.local/bin"
APP="$HOME/Applications/Free Claude Code.app"
LINK="$HOME/Desktop/Free Claude Code.app"
BUNDLE_ID="io.github.alishahryar1.free-claude-code"
SYSTEM_PATH="/usr/bin:/bin:/usr/sbin:/sbin"
FAILED=0
STAGE=""
mkdir -p "$OUT"

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$OUT/run.log"; }
check() { if [ "$2" = 1 ]; then log "PASS $1 ${3:-}"; else log "FAIL $1 ${3:-}"; FAILED=1; fi; }
fatal() { log "FATAL $*"; FAILED=1; finish; }
terminal() { # as typed in Terminal after the uv installer
    env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" SHELL=/bin/zsh LANG=en_US.UTF-8 TMPDIR="$TMPDIR" PATH="$BIN:$SYSTEM_PATH" "$@"
}
finder() { # as a double click: no shell, no profile
    env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" TMPDIR="$TMPDIR" PATH="$SYSTEM_PATH" "$@"
}
# Perl, not Python: /usr/bin/python3 asks to install the developer tools here.
json() { /usr/bin/perl -MJSON::PP -e 'local $/; my $v = eval { decode_json(<STDIN>) }; exit 0 unless ref $v eq "HASH";
    my $x = $v->{$ARGV[0]}; print(!defined $x ? "" : JSON::PP::is_bool($x) ? ($x ? "True" : "False") : $x)' "$1"; }
get() { curl -fsS --max-time "${2:-60}" "http://127.0.0.1:$PORT$1" 2>/dev/null; }
post() { curl -fsS --max-time 90 -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$PORT$1" 2>/dev/null; }
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_up() { for _ in $(seq 1 "${1:-240}"); do [ "$(get /health 5 | json status)" = healthy ] && return 0; sleep 1; done; return 1; }
app_pids() { pgrep -f "Free Claude Code.app/Contents/MacOS/fcc-desktop|/bin/fcc-desktop" | tr '\n' ' '; }
stop_fcc() {
    for _ in 1 2 3; do pkill -f "Contents/MacOS/fcc-desktop" 2>/dev/null; pkill -f "/bin/fcc-" 2>/dev/null; pkill -f "tools/free-claude-code/" 2>/dev/null; sleep 2; done
    pkill -9 -f "Contents/MacOS/fcc-desktop" 2>/dev/null; pkill -9 -f "tools/free-claude-code/" 2>/dev/null
    for _ in $(seq 1 60); do port_open "$PORT" || return 0; sleep 1; done
    return 1
}
show_process() { # what the running FCC really has
    for pid in $(app_pids); do
        log "  process $pid: $(ps -o command= -p "$pid" | cut -c1-200)"
        ps eww -o command= -p "$pid" 2>/dev/null | tr ' ' '\n' | grep -E '^(PATH|LANG|UV_[A-Z_]*)=' | sed 's/^/      /' | tee -a "$OUT/run.log"
    done
}
process_path() { for pid in $(app_pids); do ps eww -o command= -p "$pid" 2>/dev/null | tr ' ' '\n' | sed -n 's/^PATH=//p' | tail -1; done | tail -1; }

finish() {
    # uv itself opens that dialog when it installs a Python on such a Mac. An
    # update to the same Python must not make anything open it.
    if [ "$SCENARIO" != app-self ]; then pgrep -f "Install Command Line Developer Tools" >/dev/null && log "INFO uv asked for developer tools"
    elif pgrep -f "Install Command Line Developer Tools" >/dev/null; then check "nothing asked to install developer tools" 0 "$(pgrep -fl "Install Command Line Developer Tools" | head -2)"; else check "nothing asked to install developer tools" 1; fi
    /usr/sbin/screencapture -x "$OUT/screen-at-the-end.png" 2>/dev/null
    for file in "$HOME/.fcc/update/progress.json" "$HOME/.fcc/tmp/update/guardian.log" "$HOME/.fcc/tmp/update/install.err" \
        "$HOME/.fcc/tmp/update/app.out" "$HOME/.fcc/tmp/update/pytest.err" "$HOME/.fcc/tmp/update/export.err" "$HOME/.fcc/tmp/update/check.out" \
        "$HOME/.fcc/tmp/update/check.err" "$OUT/install-old-export.txt" "$OUT/install-old.txt" \
        "$OUT/install-published-export.txt" "$OUT/install-published.txt" "$OUT/app.stderr"; do
        [ -f "$file" ] && { echo "::group::$(basename "$file") (last 30 lines)"; tail -30 "$file" | cut -c1-300; echo "::endgroup::"; }
    done
    if [ -f "$HOME/.fcc/tmp/update/pytest.out" ]; then
        echo "::group::pytest.out (failures and summary)"
        grep -E '^(FAILED|ERROR) |passed|failed' "$HOME/.fcc/tmp/update/pytest.out" | tail -60 | cut -c1-250
        echo "::endgroup::"
        [ "$STAGE" = error ] && { echo "::group::pytest.out (last 200 lines)"; tail -200 "$HOME/.fcc/tmp/update/pytest.out" | cut -c1-250; echo "::endgroup::"; }
    fi
    mkdir -p "$OUT/work" "$OUT/logs"
    find "$HOME/.fcc/tmp/update" -maxdepth 1 -type f -size -20000k -exec cp {} "$OUT/work/" \; 2>/dev/null
    rm -f "$OUT/work/source.zip"
    cp "$HOME/.fcc/logs/"* "$OUT/logs/" 2>/dev/null
    stop_fcc || true
    pkill -f "probe.py serve" 2>/dev/null
    echo "===== macOS $SCENARIO ($BRANCH) ====="
    cat "$OUT/run.log"
    if [ "$FAILED" = 0 ]; then echo "RESULT $SCENARIO PASS"; else echo "RESULT $SCENARIO FAIL"; fi
    exit "$FAILED"
}

hide_developer_tools() {
    sudo mkdir -p /private/var/fcc-hidden
    local item
    for item in /Applications/Xcode*.app /Library/Developer/CommandLineTools; do
        if [ -e "$item" ] || [ -L "$item" ]; then sudo mv "$item" /private/var/fcc-hidden/ || log "  could not move $item"; fi
    done
    sudo rm -f /var/db/xcode_select_link
    log "developer directory: $(xcode-select -p 2>&1 | head -1)"
    if xcode-select -p >/dev/null 2>&1; then check "the Mac has no developer tools" 0; else check "the Mac has no developer tools" 1; fi
}
write_config() {
    mkdir -p "$HOME/.fcc"
    cat >"$HOME/.fcc/.env" <<EOF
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
set_version() { # pyproject.toml, version: the first "version =" line is [project]'s
    awk -v version="$2" '!done && /^version = "/ { print "version = \"" version "\""; done = 1; next } { print }' "$1" >"$1.new" && mv "$1.new" "$1"
    grep -q "^version = \"$2\"\$" "$1" || fatal "the version of $1 was not set to $2"
}
unpack() { # url, folder: sets SRC to the source folder in it
    curl -fsSL --retry 5 -o "$AREA/$2.zip" "$1" || fatal "download of $1 failed"
    mkdir -p "$AREA/$2" && unzip -q "$AREA/$2.zip" -d "$AREA/$2" || fatal "$1 could not be extracted"
    SRC="$(find "$AREA/$2" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
}
install_uv() {
    [ -z "$(terminal sh -c 'command -v uv')" ] || fatal "uv is already there"
    terminal sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh' >"$OUT/uv-install.txt" 2>&1 || fatal "uv installer failed: $(tail -3 "$OUT/uv-install.txt")"
    log "$(terminal uv --version) at $(terminal sh -c 'command -v uv')"
    for tool in git node python3 unzip; do log "  $tool: $(terminal sh -c "command -v $tool" || echo none)"; done
    # Not by calling git: that alone opens the dialog which the end checks for.
    if terminal xcode-select -p >/dev/null 2>&1; then check "Git does not work on this Mac" 0; else check "Git does not work on this Mac" 1; fi
}
install_fcc() { # source folder, python, log: as FCC's installer does, every dependency at its uv.lock version
    # Unpinned, uv takes the newest of each, and a dependency released since the
    # source was tested can break it before the update under test even starts.
    terminal uv export --project "$1" --frozen --no-default-groups --all-extras --no-emit-project --no-hashes \
        --format requirements.txt --color never --quiet --output-file "$AREA/$3-lock.txt" >"$OUT/$3-export.txt" 2>&1 ||
        fatal "the uv.lock of $1 could not be exported: $(tail -3 "$OUT/$3-export.txt")"
    sed -E 's/^([A-Za-z0-9][A-Za-z0-9._-]*==[^+;[:space:]]+)\+[^;[:space:]]+/\1/' "$AREA/$3-lock.txt" >"$AREA/$3-constraints.txt" ||
        fatal "the pins of $1 could not be written"
    terminal uv tool install --managed-python --python "$2" --constraints "$AREA/$3-constraints.txt" --no-sources \
        "free-claude-code@$1" >"$OUT/$3.txt" 2>&1 || fatal "installing $1 failed: $(tail -3 "$OUT/$3.txt")"
}
install_old() { # the branch itself, with a lower version
    log "installing the branch as $OLD"
    unpack "https://github.com/$REPO/archive/refs/heads/$BRANCH.zip" old
    grep -q "^version = \"$TARGET\"\$" "$SRC/pyproject.toml" || fatal "the branch archive is not $TARGET: $(grep -m1 '^version = ' "$SRC/pyproject.toml")"
    set_version "$SRC/pyproject.toml" "$OLD"
    install_fcc "$SRC" "$PYTHON" install-old
    version_is before "$OLD"
}
install_published() {
    archive="https://github.com/$PUBLISHED_REPO/archive/$PUBLISHED_REF.zip"
    unpack "$archive" published
    if [ -z "$PUBLISHED_AS" ]; then
        log "installing $PUBLISHED_REF, $PUBLISHED"
    else
        # The branch has no newer version: what is installed gets a lower one.
        log "installing $PUBLISHED_REF as $PUBLISHED_AS"
        set_version "$SRC/pyproject.toml" "$PUBLISHED_AS"
    fi
    install_fcc "$SRC" "$PUBLISHED_PYTHON" install-published
    version_is published "$PUBLISHED"
}
make_script_app() { # what the installer writes for a source installation
    mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$HOME/Desktop"
    terminal "$BIN/fcc-desktop" --export-icon "$APP/Contents/Resources/AppIcon.icns" || fatal "no icon"
    printf '%s\n' "$BUNDLE_ID" >"$APP/Contents/.free-claude-code-owner"
    cat >"$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleDisplayName</key><string>Free Claude Code</string>
<key>CFBundleExecutable</key><string>fcc-desktop</string>
<key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundleName</key><string>Free Claude Code</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSMultipleInstancesProhibited</key><true/>
<key>LSUIElement</key><true/>
</dict></plist>
EOF
    printf "#!/bin/sh\nexec '%s'\n" "$BIN/fcc-desktop" >"$APP/Contents/MacOS/fcc-desktop"
    chmod +x "$APP/Contents/MacOS/fcc-desktop"
    ln -s "$APP" "$LINK"
}
close_tools_dialog() { # uv itself opens it when it installs a Python: install_name_tool
    pgrep -f "Install Command Line Developer Tools" >/dev/null && log "INFO a developer-tools dialog was open after the installation (uv)"
    pkill -9 -f "Install Command Line Developer Tools" 2>/dev/null
    sleep 3
    if pgrep -f "Install Command Line Developer Tools" >/dev/null; then log "INFO the dialog could not be closed"; else log "INFO the dialog is closed"; fi
}
open_app() { # seconds
    log "opening ${2:-$APP}"
    finder /usr/bin/open --stdout "$OUT/app.stdout" --stderr "$OUT/app.stderr" "${2:-$APP}" || { log "open failed"; return 1; }
    wait_up "${1:-120}"
}
version_is() {
    local text; text="$(terminal "$BIN/fcc-server" --version 2>&1)"
    case "$text" in *"$2"*) check "$1 version is $2" 1 "$text" ;; *) check "$1 version is $2" 0 "$text" ;; esac
}
running_is() { # label, version, expect the model list on the second port
    local current
    if wait_up 360; then check "$1 server answers on $PORT" 1; else check "$1 server answers on $PORT" 0; return; fi
    current="$(get /admin/api/update | json current_version)"
    if [ "$current" = "$2" ]; then check "$1 server runs $2" 1; else check "$1 server runs $2" 0 "$current"; fi
    show_process
    if [ "$(process_path)" = "$SYSTEM_PATH" ]; then check "$1 FCC has the PATH of the system only" 1; else check "$1 FCC has the PATH of the system only" 0 "$(process_path)"; fi
    [ "${3:-yes}" = yes ] || return 0
    for _ in $(seq 1 30); do port_open "$DESKTOP_PORT" && break; sleep 1; done
    if curl -fsS --max-time 150 "http://127.0.0.1:$DESKTOP_PORT/v1/models" 2>/dev/null | grep -q '"data"'; then check "$1 port $DESKTOP_PORT serves the model list" 1; else check "$1 port $DESKTOP_PORT serves the model list" 0; fi
}
app_kind() { if [ "$(head -c 2 "$APP/Contents/MacOS/fcc-desktop")" = '#!' ]; then echo script; else echo native; fi; }
offered() { # GitHub's raw cache may still serve an older pyproject.toml for a while
    local answer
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
wait_update() {
    local deadline file last now; deadline=$(( $(date +%s) + ${1:-25} * 60 )); file="$HOME/.fcc/update/progress.json"; last=""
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
updated_is() {
    local answer
    version_is "$1" "$TARGET"
    running_is "$1" "$TARGET"
    answer="$(post /admin/api/update/check)"
    if [ "$(printf '%s' "$answer" | json update_available)" = False ]; then check "no further update is offered" 1 "latest $(printf '%s' "$answer" | json latest_version)"; else check "no further update is offered" 0 "$answer"; fi
}
requests_work() { # real requests through the app that was just updated
    if ! port_open "$PROVIDER_PORT"; then
        (terminal uv run --no-project --managed-python --python "$PYTHON" "$HERE/probe.py" serve "$PROVIDER_PORT" >"$OUT/provider.txt" 2>&1 &)
        for _ in $(seq 1 60); do port_open "$PROVIDER_PORT" && break; sleep 1; done
    fi
    terminal uv run --no-project --managed-python --python "$PYTHON" "$HERE/probe.py" check "$PORT" "$DESKTOP_PORT" >"$OUT/probe.txt" 2>&1; code=$?
    while IFS= read -r line; do log "  $line"; done <"$OUT/probe.txt"
    if [ "$code" = 0 ]; then check "$1: real requests work" 1 "$(grep -c '^PASS' "$OUT/probe.txt") checks"; else check "$1: real requests work" 0; fi
}
reopen() { # label
    stop_fcc || check "$1 FCC stopped" 0
    if open_app 120; then check "$1 the app opens from Finder" 1; else check "$1 the app opens from Finder" 0 "$(tail -3 "$OUT/app.stderr" 2>/dev/null)"; fi
    running_is "$1" "$TARGET"
    requests_work "$1"
}

log "scenario $SCENARIO: $REPO $BRANCH ($TARGET), on macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion)) $(uname -m), open files: $(launchctl limit maxfiles | tr -s ' ')"
[ "$SCENARIO" = app-published ] && log "published: $PUBLISHED_REPO $PUBLISHED_REF as $PUBLISHED, Python $PUBLISHED_PYTHON"
port_open "$PORT" && fatal "port $PORT is in use"
[ ! -e "$HOME/.fcc" ] && [ ! -e "$APP" ] || fatal "FCC is already there"

case "$SCENARIO" in
app-published)
    hide_developer_tools
    install_uv
    write_config false
    install_published
    make_script_app
    close_tools_dialog
    open_app || fatal "FCC did not start from the app: $(tail -3 "$OUT/app.stderr" 2>/dev/null)"
    running_is published "$PUBLISHED" no
    if offered "the published version"; then
        answer="$(post /admin/api/update/apply)"
        if [ "$(printf '%s' "$answer" | json scheduled)" = True ]; then check "apply schedules the update" 1; else check "apply schedules the update" 0 "$answer"; fi
        wait_update
        if [ "$STAGE" = done ]; then
            check "the published version updates itself from the app" 1
            updated_is after
            check "the app is still a script app that starts FCC" "$([ "$(app_kind)" = script ] && echo 1 || echo 0)"
            reopen "reopened"
        else
            check "the published version updates itself from the app" 0 "$STAGE $(json error <"$HOME/.fcc/update/progress.json")"
        fi
    fi
    ;;
app-self)
    hide_developer_tools
    install_uv
    write_config true
    install_old
    make_script_app
    close_tools_dialog
    open_app || fatal "FCC did not start from the app: $(tail -3 "$OUT/app.stderr" 2>/dev/null)"
    # The automatic update may already stop this FCC: the model list comes after.
    running_is before "$OLD" no
    wait_update
    if [ "$STAGE" = done ]; then
        check "automatic update finished" 1
        updated_is after
        check "the app is still a script app that starts FCC" "$([ "$(app_kind)" = script ] && echo 1 || echo 0)"
        check "the link on the Desktop still leads to it" "$([ "$(readlink "$LINK")" = "$APP" ] && echo 1 || echo 0)"
        reopen "reopened"
    else
        check "automatic update finished" 0 "$STAGE $(json error <"$HOME/.fcc/update/progress.json")"
    fi
    ;;
esac
finish

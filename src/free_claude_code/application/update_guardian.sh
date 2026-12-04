#!/usr/bin/env bash
# Detached FCC update guardian (Linux/macOS twin of update_guardian.ps1).
#
# Spawned by the Admin "Update" flow (free_claude_code.application.updater).
# It waits for the old server process to exit, asserts that no FCC process
# is running (like scripts/install.sh), downloads the configured GitHub
# archive, pins its dependencies to the archive's uv.lock, checks that the new
# version installs and imports its server (update_startup_check.py; the test
# suite runs in CI, not here), installs with `uv tool install --force`, and
# relaunches the original command. The new version keeps the extras installed
# now and their PyTorch build. Progress is written to the guardian-owned JSON
# file consumed by the Admin UI.
set -u

if [ "$#" -lt 8 ]; then
    echo "usage: $0 <wait-pid> <archive-url> <target-version> <work-dir> <progress-file> <relaunch-b64> <python-spec> <cwd> [check-timeout] [wait-timeout] [extras] [torch-backend]" >&2
    exit 2
fi

WAIT_PID="$1"
ARCHIVE_URL="$2"
TARGET_VERSION="$3"
WORK_DIR="$4"
PROGRESS_FILE="$5"
RELAUNCH_B64="$6"
PYTHON_SPEC="$7"
CWD="$8"
CHECK_TIMEOUT="${9:-900}"
WAIT_PID_TIMEOUT="${10:-120}"
# The extras installed now, comma-separated as in free-claude-code[voice-local],
# and their PyTorch build as uv's --torch-backend names it (cpu, cu130).
EXTRAS="${11:-}"
TORCH_BACKEND="${12:-}"
# How long a startup check that is stopped has to end after TERM, before KILL.
CHECK_GRACE_SECONDS=5

# Mirrors scripts/install.ps1 $FccCommands (retired entry points included),
# except fcc-update: the command-line updater runs this guardian itself.
FCC_COMMANDS=(
    fcc-desktop fcc-server fcc-claude fcc-codex fcc-pi fcc-opencode
    fcc-cline fcc-hermes fcc-dsh fcc-grok fcc-muse fcc-aider fcc-agy
    fcc-doctor fcc-init free-claude-code
)

DONE_TS=""

# The macOS app and service managers start FCC with the system's own PATH only.
# Look for uv where it usually lives; the relaunched FCC keeps the PATH it had.
RELAUNCH_PATH="$PATH"
if ! command -v uv >/dev/null 2>&1; then
    for directory in "${XDG_BIN_HOME:-}" "${HOME:-}/.local/bin" "${CARGO_HOME:-${HOME:-}/.cargo}/bin" /opt/homebrew/bin /usr/local/bin; do
        if [ -x "$directory/uv" ]; then
            PATH="$PATH:$directory"
            break
        fi
    done
fi

# On macOS the installer uses uv's own Python builds only: the app loads their
# library, and Homebrew replaces its Python under an installed FCC.
UV=(uv)
MANAGED_PYTHON=()
if [ "$(uname -s)" = "Darwin" ]; then
    UV=(env -u UV_PYTHON_PREFERENCE uv)
    MANAGED_PYTHON=(--managed-python)
fi

epoch() { date +%s; }

write_state() { # stage message error
    local stage="$1" message="$2" error="$3"
    local json="{\"stage\":\"${stage}\",\"message\":\"${message}\",\"error\":\"${error}\",\"target_version\":\"${TARGET_VERSION}\",\"updated_ts\":$(epoch)}"
    if [ -n "$DONE_TS" ]; then
        json="${json%\}},\"done_ts\":${DONE_TS}}"
    fi
    mkdir -p "$(dirname "$PROGRESS_FILE")"
    printf '%s' "$json" > "$PROGRESS_FILE"
    echo "[guardian] ${stage}: ${message}${error}"
}

relaunch() {
    local argv exe line
    argv="$(printf '%s' "$RELAUNCH_B64" | base64 -d 2>/dev/null)" || argv=""
    if [ -z "$argv" ]; then return 0; fi
    exe=""
    local rest=()
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        if [ -z "$exe" ]; then
            exe="$line"
        else
            rest+=("$line")
        fi
    done << EOF
$argv
EOF
    [ -n "$exe" ] || return 0
    (
        cd "$CWD" 2>/dev/null || cd "$HOME" || exit 0
        # shellcheck disable=SC2086
        PATH="$RELAUNCH_PATH" nohup "$exe" ${rest[@]+"${rest[@]}"} >/dev/null 2>&1 &
        disown 2>/dev/null || true
    )
    echo "[guardian] relaunched: $exe"
}

fail() {
    write_state "error" "" "$1"
    relaunch
    exit 1
}

refresh_macos_app() {
    # The app may be bound to a Python that this update has taken away from it.
    # Without an app there is nothing to repair.
    local tool_bin
    [ "$(uname -s)" = "Darwin" ] || return 0
    [ -d "${HOME:-}/Applications/Free Claude Code.app" ] || return 0
    tool_bin="$(uv tool dir --bin 2>/dev/null)"
    "$tool_bin/fcc-desktop" --refresh-macos-app >"$WORK_DIR/app.out" 2>&1 ||
        echo "[guardian] the macOS app was not refreshed (exit $?); see $WORK_DIR/app.out or rerun the installer"
}

stop_check() {
    # TERM the check's process group, then KILL what is left of it: anything
    # still running would go on using the update folder.
    local tries=$((CHECK_GRACE_SECONDS * 2))
    kill -TERM -- "-$CHECK_PID" 2>/dev/null
    while kill -0 -- "-$CHECK_PID" 2>/dev/null; do
        if [ "$tries" -le 0 ]; then
            kill -KILL -- "-$CHECK_PID" 2>/dev/null
            break
        fi
        sleep 0.5
        tries=$((tries - 1))
    done
    wait "$CHECK_PID" 2>/dev/null
}

write_state "scheduled" "Waiting for the FCC server to stop..." ""

wait_deadline=$(( $(epoch) + WAIT_PID_TIMEOUT ))
while kill -0 "$WAIT_PID" 2>/dev/null; do
    if [ "$(epoch)" -ge "$wait_deadline" ]; then
        write_state "error" "" "The previous FCC process (PID $WAIT_PID) did not exit within $WAIT_PID_TIMEOUT seconds. Nothing was installed."
        # The old server is still the live process: do not relaunch.
        exit 1
    fi
    sleep 0.5
done

for name in "${FCC_COMMANDS[@]}"; do
    for pid in $(pgrep -x "$name" 2>/dev/null) $(pgrep -f "(^|/)${name}([[:space:]]|$)" 2>/dev/null); do
        if [ "$pid" != "$$" ] && kill -0 "$pid" 2>/dev/null; then
            fail "FCC process $name (PID $pid) is still running. Stop it and retry the update."
        fi
    done
done

command -v uv >/dev/null 2>&1 || fail "uv was not found on PATH. Install uv or update with scripts/install.sh."

write_state "downloading" "Downloading ${ARCHIVE_URL}" ""
rm -rf "$WORK_DIR/source" "$WORK_DIR/source.zip"
mkdir -p "$WORK_DIR/source"
if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$ARCHIVE_URL" -o "$WORK_DIR/source.zip" || fail "Could not download the update archive."
elif command -v wget >/dev/null 2>&1; then
    wget -q "$ARCHIVE_URL" -O "$WORK_DIR/source.zip" || fail "Could not download the update archive."
else
    fail "Neither curl nor wget is available to download the update archive."
fi
if command -v unzip >/dev/null 2>&1; then
    unzip -q "$WORK_DIR/source.zip" -d "$WORK_DIR/source" || fail "Could not extract the update archive."
elif command -v python3 >/dev/null 2>&1; then
    python3 -m zipfile -e "$WORK_DIR/source.zip" "$WORK_DIR/source" || fail "Could not extract the update archive."
else
    fail "Install unzip (or python3) to extract the update archive."
fi
src_dir="$(find "$WORK_DIR/source" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
[ -n "$src_dir" ] || fail "The update archive did not contain a source directory."

write_state "checking" "Checking that the new version installs and starts..." ""
# uv installs a tool with only the extras that its command names.
package="free-claude-code${EXTRAS:+[$EXTRAS]}"
# Dependencies come from where the installers take them (PyPI, and for PyTorch
# the index of the torch backend), not from the [tool.uv.sources] of the
# archive: its PyTorch index (CUDA 13.0) has no macOS wheels, and it would
# replace the PyTorch build installed now.
SOURCE_OPTIONS=(--no-sources)
[ -z "$TORCH_BACKEND" ] || SOURCE_OPTIONS+=(--torch-backend "$TORCH_BACKEND")
# Pin every dependency to the version in the new version's uv.lock, which CI
# tested: left to resolve, uv takes the newest of each. Read as it is, so that
# a mirror set for uv cannot make it look out of date; the check below refuses a
# lock that leaves something unpinned. A lock that is missing or unreadable, or
# needs a newer uv, stops the update here.
lock="$WORK_DIR/lock.txt"
constraints="$WORK_DIR/constraints.txt"
"${UV[@]}" export --project "$src_dir" --frozen --no-default-groups --all-extras --no-emit-project \
    --no-hashes --format requirements.txt --color never --output-file "$lock" \
    </dev/null >"$WORK_DIR/export.out" 2>"$WORK_DIR/export.err"
export_exit=$?
if [ "$export_exit" -ne 0 ]; then
    reason=""
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in "error: "*) reason="${line#error: }"; break ;; esac
    done <"$WORK_DIR/export.err"
    # What the progress JSON can hold as it is.
    reason=${reason//[[:cntrl:]]/}
    reason=${reason//\"/}
    reason=${reason//\\/}
    if [ -n "$reason" ]; then
        reason=". uv says: $reason"
    else
        reason="; see $WORK_DIR/export.err"
    fi
    fail "The new version's uv.lock could not be used (uv export exit $export_exit). Nothing was installed$reason"
fi
# The PyTorch build comes from the options above, not from the lock: each pin
# keeps its version without its local label (torch==2.14.1+cu130 becomes
# torch==2.14.1, which every build of 2.14.1 meets).
sed -E 's/^([A-Za-z0-9][A-Za-z0-9._-]*==[^+;[:space:]]+)\+[^;[:space:]]+/\1/' "$lock" >"$constraints" ||
    fail "The pins of the new version's uv.lock could not be written to $constraints. Nothing was installed."
# The check runs as a process group of its own, which the time limit and an
# interrupt (Ctrl+C in fcc-update, a closed terminal, a shutdown) end as a
# whole, KILLing what ignores TERM. This needs no `timeout`, which a stock Mac
# does not have.
stopped_by=""
trap 'stopped_by=SIGINT' INT
trap 'stopped_by=SIGTERM' TERM
trap 'stopped_by=SIGHUP' HUP
set -m
# A throwaway environment that uv builds as it builds the installed one: the
# new version has to import its server there before it replaces this one.
"${UV[@]}" tool run --isolated --refresh-package free-claude-code \
    ${MANAGED_PYTHON[@]+"${MANAGED_PYTHON[@]}"} --python "$PYTHON_SPEC" --constraints "$constraints" \
    "${SOURCE_OPTIONS[@]}" --from "${package}@${src_dir}" python "$WORK_DIR/update_startup_check.py" "$constraints" \
    </dev/null >"$WORK_DIR/check.out" 2>"$WORK_DIR/check.err" &
CHECK_PID=$!
set +m
check_deadline=$((SECONDS + CHECK_TIMEOUT))
while [ -z "$stopped_by" ] && kill -0 "$CHECK_PID" 2>/dev/null; do
    if [ "$CHECK_TIMEOUT" -gt 0 ] && [ "$SECONDS" -ge "$check_deadline" ]; then
        stop_check
        fail "The new version's startup check timed out after $CHECK_TIMEOUT seconds. Nothing was installed; see $WORK_DIR/check.err"
    fi
    sleep 0.5
done
# However the loop ended, never wait for a check that still runs: only a
# finished check gets past this point.
if [ -n "$stopped_by" ] || kill -0 "$CHECK_PID" 2>/dev/null; then
    stop_check
    fail "The update was stopped${stopped_by:+ by $stopped_by} during the new version's startup check. Nothing was installed."
fi
wait "$CHECK_PID"
check_exit=$?
trap - INT TERM HUP
if [ "$check_exit" -ne 0 ]; then
    fail "The new version's startup check failed (exit $check_exit). Nothing was installed; see $WORK_DIR/check.err"
fi

write_state "installing" "Installing ${package} from the checked archive..." ""
"${UV[@]}" tool install --force --refresh-package free-claude-code \
    ${MANAGED_PYTHON[@]+"${MANAGED_PYTHON[@]}"} --python "$PYTHON_SPEC" --constraints "$constraints" \
    "${SOURCE_OPTIONS[@]}" "${package}@${src_dir}" >"$WORK_DIR/install.out" 2>"$WORK_DIR/install.err"
install_exit=$?
if [ "$install_exit" -ne 0 ]; then
    fail "uv tool install failed (exit $install_exit); the previous version is still installed. See $WORK_DIR/install.err"
fi
refresh_macos_app

# Success: drop the big artifacts (extracted tree + archive) but keep the
# small check/install logs for post-mortem until the next apply wipes them.
rm -rf "$WORK_DIR/source" "$WORK_DIR/source.zip"

DONE_TS="$(epoch)"
write_state "done" "Installed version ${TARGET_VERSION}. Relaunching..." ""
relaunch
exit 0

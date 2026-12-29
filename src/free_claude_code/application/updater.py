"""In-app update orchestration from a GitHub branch.

The update flow is: ``check`` (read the remote ``pyproject.toml`` version via
raw.githubusercontent), ``apply`` (download the configured branch archive, then
schedule a detached guardian process), and a full server process exit. The
download happens here, so that a failed one leaves the server running and the
guardian's shell needs no network access of its own. The guardian
(``update_guardian.ps1`` / ``update_guardian.sh``) waits for this process to
exit, asserts no other FCC processes are running, unpacks the archive, pins its
dependencies to the archive's ``uv.lock``, checks that the new version
installs and imports its server (``update_startup_check.py``; the test suite
runs in CI, not here), installs with ``uv tool install --force``, and
relaunches the original command. The new version keeps the extras installed
now (local voice) and their PyTorch build, which this module finds for it, or
the CPU build of PyTorch when it does not start with that one.

Ownership split (avoids any read-modify-write races):

- ``state.json``    — written only by the server (check cache + scheduling).
- ``progress.json`` — written only by the guardian (stage + messages).
"""

import asyncio
import base64
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from importlib.metadata import distributions
from pathlib import Path

import httpx
from loguru import logger

from free_claude_code.application.update_startup_check import DISTRIBUTION
from free_claude_code.config.paths import (
    update_progress_path,
    update_state_path,
    update_work_dir_path,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.json_types import JsonObject, load_json_value
from free_claude_code.core.text import text_or
from free_claude_code.core.updates import (
    build_archive_url,
    is_newer_version,
    parse_pyproject_python,
    parse_pyproject_version,
    parse_receipt_extras,
    raw_pyproject_url,
    torch_backend,
    update_capable,
)
from free_claude_code.core.version import package_version

CHECK_TTL_SECONDS = 300.0
# A progress file older than this is treated as abandoned (e.g. the guardian
# was killed) so a crashed update run cannot block every future update.
PROGRESS_STALE_SECONDS = 4 * 60 * 60.0
# Guardian stages that mean an update run is still in flight.
ACTIVE_STAGES = frozenset({"scheduled", "checking", "installing"})
# What the guardian runs, beside it in the work dir, before it installs.
_STARTUP_CHECK = "update_startup_check.py"
# The branch archive in the work dir; both guardian scripts unpack this name.
_ARCHIVE_NAME = "source.zip"
# CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW (win32 only, by value so the
# module imports cleanly on every platform). DETACHED_PROCESS must NOT be
# used here: a console-detached powershell.exe starts with no usable stdio,
# so the guardian dies silently — empty guardian.log, no progress.json —
# and the Admin UI waits forever. CREATE_NO_WINDOW still hides the window
# while leaving the redirected log/progress handles working.
_WIN32_SPAWN_FLAGS = 0x00000200 | 0x08000000
_FETCH_TIMEOUT_SECONDS = 20.0
_DOWNLOAD_TIMEOUT_SECONDS = 600.0
# Guardian relaunch payload meaning "relaunch nothing": a lone newline, since
# PowerShell rejects an empty string for the mandatory -RelaunchB64.
_NO_RELAUNCH_B64 = base64.b64encode(b"\n").decode("ascii")


class UpdateDisabledError(Exception):
    """The running installation cannot update itself in place."""


class UpdateInProgressError(Exception):
    """Another update guardian run is still in flight."""


class UpdateCheckFailedError(Exception):
    """The update source could not be consulted."""


def _load_json(path: Path) -> JsonObject:
    try:
        data = load_json_value(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, payload: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    _ = tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def _str_field(payload: JsonObject, key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value != "" else None


def _num_field(payload: JsonObject, key: str) -> float | None:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _powershell_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


async def _fetch_text(url: str) -> str:
    async with httpx.AsyncClient(
        timeout=_FETCH_TIMEOUT_SECONDS, follow_redirects=True
    ) as client:
        response = await client.get(url)
        _ = response.raise_for_status()
        return response.text


async def download_archive(url: str, target: Path) -> None:
    async with (
        asyncio.timeout(_DOWNLOAD_TIMEOUT_SECONDS),
        httpx.AsyncClient(
            timeout=_FETCH_TIMEOUT_SECONDS, follow_redirects=True
        ) as client,
        client.stream("GET", url) as response,
    ):
        _ = response.raise_for_status()
        with target.open("wb") as archive:
            async for chunk in response.aiter_bytes():
                _ = archive.write(chunk)


def default_spawn(cmd: list[str]) -> None:
    """Launch the update guardian fully detached from this process."""

    log_path = update_work_dir_path() / "guardian.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_file:
        if sys.platform == "win32":
            _ = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                close_fds=True,
                creationflags=_WIN32_SPAWN_FLAGS,
            )
        else:
            _ = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                close_fds=True,
                start_new_session=True,
            )


class UpdateService:
    """Owns update state files, remote checks, and update scheduling."""

    def __init__(
        self,
        *,
        state_path: Path | None = None,
        progress_path: Path | None = None,
        work_dir: Path | None = None,
        spawn: Callable[[list[str]], None] | None = None,
        environment: Path | None = None,
    ) -> None:
        self._state_path = state_path if state_path is not None else update_state_path()
        self._progress_path = (
            progress_path if progress_path is not None else update_progress_path()
        )
        self._work_dir = work_dir if work_dir is not None else update_work_dir_path()
        self._spawn = spawn if spawn is not None else default_spawn
        # The environment that uv tool install made for this FCC.
        self._environment = environment if environment is not None else Path(sys.prefix)
        self._downloading = False

    def snapshot(self, settings: Settings) -> JsonObject:
        """Return the Admin-facing update state without touching the network."""

        current = package_version()
        capable = update_capable(current)
        state = _load_json(self._state_path)
        progress = _load_json(self._progress_path)
        remote = _str_field(state, "remote_version")
        stage = text_or(_str_field(progress, "stage"), "idle")
        in_progress = stage in ACTIVE_STAGES and not self._progress_stale(progress)
        if stage in ACTIVE_STAGES and not in_progress:
            stage = "idle"
        failed = stage == "error" and not in_progress
        return {
            "capable": capable,
            "current_version": current,
            "latest_version": remote if capable else None,
            "update_available": (
                capable and remote is not None and is_newer_version(remote, current)
            ),
            "repo": settings.fcc_update_repo,
            "branch": settings.fcc_update_branch,
            "auto": settings.fcc_update_auto,
            "poll_hours": settings.fcc_update_poll_hours,
            "stage": stage,
            "in_progress": in_progress,
            "message": (
                text_or(_str_field(progress, "message"), "") if in_progress else ""
            ),
            "last_check": _num_field(state, "checked_ts"),
            "check_error": _str_field(state, "check_error"),
            "last_error": _str_field(progress, "error") if failed else None,
            # What the guardian has to say about an update that went through,
            # such as the CPU build of PyTorch installed in place of FCC's own.
            "last_note": _str_field(progress, "note") if stage == "done" else None,
            "last_update": _num_field(progress, "done_ts"),
            "target_version": _str_field(state, "target_version"),
        }

    async def check(self, settings: Settings, *, force: bool = False) -> JsonObject:
        """Fetch (or reuse a recent fetch of) the remote version and return a snapshot."""

        current = package_version()
        if update_capable(current):
            state = _load_json(self._state_path)
            cached_remote = _str_field(state, "remote_version")
            checked_ts = _num_field(state, "checked_ts")
            fresh = (
                checked_ts is not None and time.time() - checked_ts < CHECK_TTL_SECONDS
            )
            if not force and cached_remote is not None and fresh:
                return self.snapshot(settings)
            url = raw_pyproject_url(
                settings.fcc_update_repo, settings.fcc_update_branch
            )
            remote: str | None = None
            remote_python: str | None = None
            error: str | None = None
            try:
                text = await _fetch_text(url)
            except (httpx.HTTPError, OSError) as exc:
                error = (
                    "Could not fetch the update source "
                    f"({type(exc).__name__}). Check your network and "
                    f"{settings.fcc_update_repo!r} branch {settings.fcc_update_branch!r}."
                )
                logger.warning("Update check failed: exc_type={}", type(exc).__name__)
            else:
                remote = parse_pyproject_version(text)
                remote_python = parse_pyproject_python(text)
                if remote is None:
                    error = "The update source pyproject.toml has no [project].version."
            self._save_state(
                {
                    "remote_version": remote,
                    "remote_python": remote_python,
                    "check_error": error,
                    "checked_ts": time.time(),
                }
            )
        return self.snapshot(settings)

    async def apply(
        self, settings: Settings, *, checked: JsonObject | None = None
    ) -> JsonObject:
        """Schedule the detached guardian run that installs the new version."""

        current = package_version()
        if not update_capable(current):
            raise UpdateDisabledError(
                "In-app updates are disabled when FCC runs from a source "
                "checkout. Reinstall with scripts/install.ps1 or install.sh."
            )
        snapshot = self.snapshot(settings)
        if self._downloading or snapshot["in_progress"] is True:
            raise UpdateInProgressError("An update is already running.")
        if checked is None:
            checked = await self.check(settings, force=True)
        check_error = checked.get("check_error")
        remote = checked.get("latest_version")
        if isinstance(check_error, str) and check_error != "":
            raise UpdateCheckFailedError(check_error)
        if not isinstance(remote, str):
            raise UpdateCheckFailedError("The update source version is unknown.")
        if checked.get("update_available") is not True:
            return {
                "scheduled": False,
                "from_version": current,
                "latest_version": remote,
                "message": f"FCC {current} is already up to date with "
                f"{settings.fcc_update_repo}@{settings.fcc_update_branch}.",
            }
        await self._download_update(settings)
        script = self._install_guardian_script()
        try:
            self._spawn(
                self._guardian_command(
                    script,
                    remote=remote,
                    wait_pid=os.getpid(),
                    relaunch_b64=base64.b64encode(
                        "\n".join(sys.argv).encode("utf-8")
                    ).decode("ascii"),
                )
            )
        except OSError as exc:
            raise UpdateCheckFailedError(
                f"Could not start the update guardian ({type(exc).__name__})."
            ) from exc
        self._save_state(
            {
                "from_version": current,
                "target_version": remote,
                "scheduled_ts": time.time(),
            }
        )
        logger.info(
            "Update scheduled: {} -> {} from {}/{}",
            current,
            remote,
            settings.fcc_update_repo,
            settings.fcc_update_branch,
        )
        return {
            "scheduled": True,
            "from_version": current,
            "target_version": remote,
            "message": "Update started. The server will stop, check that the "
            "new version starts, install it, and relaunch automatically. This "
            "usually takes a minute or two.",
        }

    async def prepare_cli_update(
        self, settings: Settings, launcher: Path
    ) -> tuple[JsonObject, bool]:
        """Stage a foreground guardian run for ``fcc-update``.

        Returns the fresh snapshot and whether the configured branch is newer;
        when it is, ``launcher`` (chosen by the native wrapper) now runs the
        guardian. The caller must exit before the launcher runs: ``uv tool
        install`` replaces its interpreter.
        """

        current = package_version()
        if not update_capable(current):
            raise UpdateDisabledError(
                "fcc-update is disabled when FCC runs from a source checkout. "
                "Reinstall with scripts/install.ps1 or install.sh."
            )
        if self.snapshot(settings)["in_progress"] is True:
            raise UpdateInProgressError("An update is already running.")
        checked = await self.check(settings, force=True)
        check_error = checked.get("check_error")
        remote = checked.get("latest_version")
        if isinstance(check_error, str) and check_error != "":
            raise UpdateCheckFailedError(check_error)
        if not isinstance(remote, str):
            raise UpdateCheckFailedError("The update source version is unknown.")
        if checked.get("update_available") is not True:
            return checked, False
        await self._download_update(settings)
        script = self._install_guardian_script()
        self._write_launcher(
            self._guardian_command(
                script,
                remote=remote,
                wait_pid=os.getpid(),
                relaunch_b64=_NO_RELAUNCH_B64,
            ),
            launcher,
        )
        self._save_state(
            {
                "from_version": current,
                "target_version": remote,
                "scheduled_ts": time.time(),
            }
        )
        return checked, True

    async def run_auto_tick(self, settings: Settings) -> bool:
        """Check and schedule when due; True when the process must stop now."""

        checked = await self.check(settings)
        if checked.get("update_available") is not True:
            return False
        try:
            result = await self.apply(settings, checked=checked)
        except UpdateCheckFailedError as exc:
            logger.warning("Automatic update skipped: {}", exc)
            return False
        return bool(result.get("scheduled"))

    def _progress_stale(self, progress: JsonObject) -> bool:
        updated_ts = _num_field(progress, "updated_ts")
        return updated_ts is None or time.time() - updated_ts > PROGRESS_STALE_SECONDS

    def _save_state(self, updates: JsonObject) -> None:
        state = _load_json(self._state_path)
        state.update(updates)
        _write_json(self._state_path, state)

    async def _download_update(self, settings: Settings) -> None:
        """Put the branch archive into a fresh work dir while FCC still runs."""

        if self._downloading:
            raise UpdateInProgressError("An update is already running.")
        self._downloading = True
        try:
            self._prepare_work_dir()
            archive = self._work_dir / _ARCHIVE_NAME
            await download_archive(
                build_archive_url(settings.fcc_update_repo, settings.fcc_update_branch),
                archive,
            )
            if not zipfile.is_zipfile(archive):
                raise UpdateCheckFailedError(
                    "The downloaded update is not a complete zip archive. "
                    "Nothing was installed."
                )
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("Update download failed: exc_type={}", type(exc).__name__)
            raise UpdateCheckFailedError(
                f"Could not download the update ({type(exc).__name__}). "
                "Nothing was installed."
            ) from exc
        finally:
            self._downloading = False

    def _prepare_work_dir(self) -> None:
        shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir.mkdir(parents=True, exist_ok=True)

    def _install_guardian_script(self) -> Path:
        name = (
            "update_guardian.ps1" if sys.platform == "win32" else "update_guardian.sh"
        )
        source = Path(__file__).with_name(name)
        target = self._work_dir / name
        _ = shutil.copyfile(source, target)
        if sys.platform != "win32":
            target.chmod(0o755)
        _ = shutil.copyfile(
            Path(__file__).with_name(_STARTUP_CHECK), self._work_dir / _STARTUP_CHECK
        )
        return target

    @staticmethod
    def _write_launcher(command: list[str], launcher: Path) -> None:
        if sys.platform == "win32":
            # cmd reads batch files in the OEM codepage, so non-ASCII paths
            # (user profiles) travel inside an ASCII -EncodedCommand payload.
            file_index = command.index("-File")
            invocation = " ".join(
                [
                    "&",
                    _powershell_quote(command[file_index + 1]),
                    # Guardian arguments are "-Name value" pairs.
                    *(
                        arg if index % 2 == 0 else _powershell_quote(arg)
                        for index, arg in enumerate(command[file_index + 2 :])
                    ),
                ]
            )
            encoded = base64.b64encode(
                f"{invocation}; exit $LASTEXITCODE".encode("utf-16-le")
            ).decode("ascii")
            _ = launcher.write_text(
                "@echo off\r\n"
                "powershell -NoProfile -ExecutionPolicy Bypass "
                f"-EncodedCommand {encoded}\r\n"
                "exit /b %errorlevel%\r\n",
                encoding="ascii",
                newline="",
            )
        else:
            _ = launcher.write_text(
                f"#!/bin/sh\nexec {shlex.join(command)}\n",
                encoding="utf-8",
                newline="",
            )
            launcher.chmod(0o755)

    def _python_version(self) -> str:
        """Interpreter for the install: the target's exact pin, else this one."""

        pinned = _str_field(_load_json(self._state_path), "remote_python")
        if pinned is not None:
            return pinned
        info = sys.version_info
        return f"{info.major}.{info.minor}.{info.micro}"

    def _installed_extras(self) -> str:
        """The extras uv installed this FCC with, comma-separated.

        uv records them in its receipt and installs a tool again with only the
        extras that its command names.
        """

        try:
            text = (self._environment / "uv-receipt.toml").read_text(encoding="utf-8")
        except OSError:
            return ""
        return ",".join(parse_receipt_extras(text, DISTRIBUTION))

    def _installed_torch_backend(self) -> str:
        """The PyTorch build beside this FCC, as uv's ``--torch-backend`` names it.

        uv does not record the backend it installed PyTorch with, but a build
        from a PyTorch index names it in its version. Empty for none.
        """

        environment = self._environment.resolve()
        for found in distributions(name="torch"):
            location = Path(str(found.locate_file(""))).resolve()
            if location.is_relative_to(environment):
                return text_or(torch_backend(found.version), "")
        return ""

    def _guardian_command(
        self,
        script: Path,
        *,
        remote: str,
        wait_pid: int,
        relaunch_b64: str,
    ) -> list[str]:
        relaunch = relaunch_b64
        python_version = self._python_version()
        extras = self._installed_extras()
        backend = self._installed_torch_backend()
        if sys.platform == "win32":
            python_spec = f"cpython-{python_version}-windows-x86_64-none"
            command = [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-WaitPid",
                str(wait_pid),
                "-TargetVersion",
                remote,
                "-WorkDir",
                str(self._work_dir),
                "-ProgressFile",
                str(self._progress_path),
                "-RelaunchB64",
                relaunch,
                "-PythonSpec",
                python_spec,
                "-Cwd",
                os.getcwd(),
            ]
            # PowerShell refuses an empty value for a parameter: name only these.
            if extras != "":
                command += ["-Extras", extras]
            if backend != "":
                command += ["-TorchBackend", backend]
            return command
        command = [
            "bash",
            str(script),
            str(wait_pid),
            remote,
            str(self._work_dir),
            str(self._progress_path),
            relaunch,
            python_version,
            os.getcwd(),
        ]
        if extras != "" or backend != "":
            # After the two time limits, which keep their defaults.
            command += ["", "", extras, backend]
        return command

import asyncio
import base64
import importlib
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path

import httpx
import pytest

from free_claude_code.application import update_startup_check
from free_claude_code.application import updater as updater_module
from free_claude_code.application.updater import (
    ACTIVE_STAGES,
    PROGRESS_STALE_SECONDS,
    UpdateCheckFailedError,
    UpdateDisabledError,
    UpdateInProgressError,
    UpdateService,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.json_types import JsonObject, is_wire_dict, load_json_value

_real_download = updater_module.download_archive


class SpawnRecorder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str]) -> None:
        self.calls.append(cmd)


def _service(tmp_path: Path, spawn: Callable[[list[str]], None]) -> UpdateService:
    return UpdateService(
        state_path=tmp_path / "state.json",
        progress_path=tmp_path / "progress.json",
        work_dir=tmp_path / "work",
        spawn=spawn,
        environment=tmp_path / "fcc",
    )


def _settings() -> Settings:
    """Pin the update fields so ambient process env cannot skew tests."""

    return Settings(
        fcc_update_repo="MysticCoss/free-claude-code",
        fcc_update_branch="main",
        fcc_update_auto=False,
        fcc_update_poll_hours=6.0,
    )


def _write_archive(target: Path) -> None:
    with zipfile.ZipFile(target, "w") as source:
        source.writestr("free-claude-code-main/pyproject.toml", "")


@pytest.fixture(autouse=True)
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve the branch archive locally and record the URLs asked for."""

    urls: list[str] = []

    async def fake_download(url: str, target: Path) -> None:
        urls.append(url)
        _write_archive(target)

    monkeypatch.setattr(updater_module, "download_archive", fake_download)
    return urls


@pytest.fixture
def installed_version(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(updater_module, "package_version", lambda: "5.22.4")
    return "5.22.4"


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def fake_fetch(url: str) -> str:
        calls.append(url)
        return '[project]\nversion = "5.23.0"\n'

    monkeypatch.setattr(updater_module, "_fetch_text", fake_fetch)
    return calls


def test_snapshot_defaults_to_idle_when_no_state_exists(
    tmp_path: Path, installed_version: str
) -> None:
    service = _service(tmp_path, SpawnRecorder())

    snapshot = service.snapshot(_settings())

    assert snapshot["capable"] is True
    assert snapshot["current_version"] == "5.22.4"
    assert snapshot["latest_version"] is None
    assert snapshot["update_available"] is False
    assert snapshot["stage"] == "idle"
    assert snapshot["in_progress"] is False
    assert snapshot["repo"] == "MysticCoss/free-claude-code"
    assert snapshot["branch"] == "main"


def test_snapshot_marks_source_checkouts_incapable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(updater_module, "package_version", lambda: "0+unknown")
    service = _service(tmp_path, SpawnRecorder())

    snapshot = service.snapshot(_settings())

    assert snapshot["capable"] is False
    assert snapshot["latest_version"] is None
    assert snapshot["update_available"] is False


def test_snapshot_reads_guardian_progress(
    tmp_path: Path, installed_version: str
) -> None:
    progress = tmp_path / "progress.json"
    _ = progress.write_text(
        json.dumps(
            {
                "stage": "checking",
                "message": "Checking that the new version installs and starts...",
                "updated_ts": time.time(),
            }
        ),
        encoding="utf-8",
    )
    service = _service(tmp_path, SpawnRecorder())

    snapshot = service.snapshot(_settings())

    assert snapshot["stage"] == "checking"
    assert snapshot["in_progress"] is True
    assert snapshot["message"] == "Checking that the new version installs and starts..."


def test_snapshot_ignores_stale_progress(
    tmp_path: Path, installed_version: str
) -> None:
    progress = tmp_path / "progress.json"
    _ = progress.write_text(
        json.dumps(
            {
                "stage": "installing",
                "updated_ts": time.time() - PROGRESS_STALE_SECONDS - 1,
            }
        ),
        encoding="utf-8",
    )
    service = _service(tmp_path, SpawnRecorder())

    snapshot = service.snapshot(_settings())

    assert snapshot["stage"] == "idle"
    assert snapshot["in_progress"] is False


def test_snapshot_surfaces_last_error(tmp_path: Path, installed_version: str) -> None:
    progress = tmp_path / "progress.json"
    _ = progress.write_text(
        json.dumps({"stage": "error", "error": "the startup check failed"}),
        encoding="utf-8",
    )
    service = _service(tmp_path, SpawnRecorder())

    snapshot = service.snapshot(_settings())

    assert snapshot["in_progress"] is False
    assert snapshot["last_error"] == "the startup check failed"


@pytest.mark.parametrize(
    ("stage", "note"),
    [
        ("done", "Local voice now runs on the CPU."),
        # Only an update that went through has something to add.
        ("error", None),
        ("installing", None),
    ],
)
def test_snapshot_surfaces_the_note_of_the_last_update(
    tmp_path: Path, installed_version: str, stage: str, note: str | None
) -> None:
    """FCC is stopped while its update runs: the Admin UI shows the note after."""

    progress = tmp_path / "progress.json"
    _ = progress.write_text(
        json.dumps(
            {
                "stage": stage,
                "note": "Local voice now runs on the CPU.",
                "updated_ts": time.time(),
            }
        ),
        encoding="utf-8",
    )
    service = _service(tmp_path, SpawnRecorder())

    snapshot = service.snapshot(_settings())

    assert snapshot["last_note"] == note


@pytest.mark.asyncio
async def test_check_fetches_remote_version_and_caches_it(
    tmp_path: Path, installed_version: str, no_network: list[str]
) -> None:
    service = _service(tmp_path, SpawnRecorder())

    first = await service.check(_settings())
    assert first["latest_version"] == "5.23.0"
    assert first["update_available"] is True
    assert no_network == [
        "https://raw.githubusercontent.com/MysticCoss/free-claude-code/main/pyproject.toml"
    ]

    second = await service.check(_settings())
    assert second["latest_version"] == "5.23.0"
    assert len(no_network) == 1, "the TTL cache must avoid a second fetch"

    forced = await service.check(_settings(), force=True)
    assert forced["latest_version"] == "5.23.0"
    assert len(no_network) == 2


@pytest.mark.asyncio
async def test_check_records_network_errors_without_raising(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing_fetch(url: str) -> str:
        raise httpx.ConnectError("boom")

    monkeypatch.setattr(updater_module, "_fetch_text", failing_fetch)
    service = _service(tmp_path, SpawnRecorder())

    snapshot = await service.check(_settings())

    assert snapshot["latest_version"] is None
    check_error = snapshot["check_error"]
    assert isinstance(check_error, str)
    assert "Could not fetch the update source" in check_error


@pytest.mark.asyncio
async def test_check_reports_unparseable_source(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def bad_toml(url: str) -> str:
        return "version = 5"

    monkeypatch.setattr(updater_module, "_fetch_text", bad_toml)
    service = _service(tmp_path, SpawnRecorder())

    snapshot = await service.check(_settings())

    check_error = snapshot["check_error"]
    assert isinstance(check_error, str)
    assert "pyproject.toml has no [project].version" in check_error


@pytest.mark.asyncio
async def test_check_skips_network_for_source_checkouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(updater_module, "package_version", lambda: "0+unknown")
    calls: list[str] = []

    async def spy_fetch(url: str) -> str:
        calls.append(url)
        return ""

    monkeypatch.setattr(updater_module, "_fetch_text", spy_fetch)
    service = _service(tmp_path, SpawnRecorder())

    snapshot = await service.check(_settings())

    assert calls == []
    assert snapshot["capable"] is False


@pytest.mark.asyncio
async def test_apply_refuses_source_checkouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(updater_module, "package_version", lambda: "0+unknown")
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)

    with pytest.raises(UpdateDisabledError):
        await service.apply(_settings())
    assert spawn.calls == []


@pytest.mark.asyncio
async def test_apply_schedules_guardian_when_update_available(
    tmp_path: Path, installed_version: str, no_network: list[str]
) -> None:
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)

    result = await service.apply(_settings())

    assert result["scheduled"] is True
    assert result["from_version"] == "5.22.4"
    assert result["target_version"] == "5.23.0"
    assert len(spawn.calls) == 1
    command = spawn.calls[0]
    win32 = sys.platform == "win32"
    assert command[0] == ("powershell" if win32 else "bash")
    script = Path(command[1] if not win32 else command[command.index("-File") + 1])
    assert script.name == ("update_guardian.ps1" if win32 else "update_guardian.sh")
    assert script.read_text(encoding="utf-8").strip() != ""
    # The guardian checks the new version with this file before installing it.
    check = Path(update_startup_check.__file__)
    assert (script.parent / check.name).read_bytes() == check.read_bytes()
    # The test suite runs in CI; no update runs it.
    assert "-TestExclude" not in command
    assert len([part for part in command if part.startswith("not test_")]) == 0
    assert "5.23.0" in command
    progress = service.snapshot(_settings())
    assert progress["target_version"] == "5.23.0"


@pytest.mark.asyncio
async def test_apply_downloads_the_archive_before_the_guardian_starts(
    tmp_path: Path, installed_version: str, no_network: list[str], downloads: list[str]
) -> None:
    ready: list[bool] = []
    archive = tmp_path / "work" / "source.zip"

    _ = await _service(
        tmp_path, lambda _command: ready.append(zipfile.is_zipfile(archive))
    ).apply(_settings())

    assert downloads == [_ARCHIVE]
    assert ready == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (httpx.ConnectError("offline"), "Could not download the update (ConnectError)"),
        (TimeoutError(), "Could not download the update (TimeoutError)"),
        (None, "not a complete zip archive"),
    ],
)
async def test_failed_download_leaves_fcc_running(
    tmp_path: Path,
    installed_version: str,
    no_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception | None,
    message: str,
    cli: bool,
) -> None:
    async def broken(url: str, target: Path) -> None:
        _ = target.write_bytes(b"PK cut short")
        if failure is not None:
            raise failure

    monkeypatch.setattr(updater_module, "download_archive", broken)
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)
    launcher = tmp_path / "launcher"

    for _attempt in range(2):  # A failure must not block the next attempt.
        with pytest.raises(UpdateCheckFailedError, match=re.escape(message)):
            if cli:
                _ = await service.prepare_cli_update(_settings(), launcher)
            else:
                _ = await service.apply(_settings())

    assert spawn.calls == []
    assert not launcher.exists()


@pytest.mark.asyncio
async def test_download_follows_redirects_and_refuses_error_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/moved":
            return httpx.Response(302, headers={"location": "https://cdn.test/zip"})
        if request.url.path == "/zip":
            return httpx.Response(200, content=b"archive")
        return httpx.Response(404, content=b"no such branch")

    transport = httpx.MockTransport(serve)
    monkeypatch.setattr(
        updater_module.httpx,
        "AsyncClient",
        partial(httpx.AsyncClient, transport=transport),
    )
    target = tmp_path / "source.zip"

    await _real_download("https://github.test/moved", target)
    assert target.read_bytes() == b"archive"

    with pytest.raises(httpx.HTTPStatusError):
        await _real_download("https://github.test/missing", target)


@pytest.mark.asyncio
async def test_second_apply_is_refused_while_the_first_downloads(
    tmp_path: Path,
    installed_version: str,
    no_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(url: str, target: Path) -> None:
        started.set()
        _ = await release.wait()
        _write_archive(target)

    monkeypatch.setattr(updater_module, "download_archive", slow)
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)

    first = asyncio.create_task(service.apply(_settings()))
    _ = await started.wait()
    with pytest.raises(UpdateInProgressError):
        _ = await service.apply(_settings())
    release.set()

    assert (await first)["scheduled"] is True
    assert len(spawn.calls) == 1


@pytest.mark.asyncio
async def test_apply_is_noop_when_already_up_to_date(
    tmp_path: Path,
    installed_version: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def same_version(url: str) -> str:
        return '[project]\nversion = "5.22.4"\n'

    monkeypatch.setattr(updater_module, "_fetch_text", same_version)
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)

    result = await service.apply(_settings())

    assert result["scheduled"] is False
    message = result["message"]
    assert isinstance(message, str)
    assert "up to date" in message
    assert spawn.calls == []


@pytest.mark.asyncio
async def test_apply_fails_when_check_is_unreachable(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing_fetch(url: str) -> str:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(updater_module, "_fetch_text", failing_fetch)
    service = _service(tmp_path, SpawnRecorder())

    with pytest.raises(UpdateCheckFailedError):
        await service.apply(_settings())


@pytest.mark.asyncio
async def test_apply_refuses_while_guardian_runs(
    tmp_path: Path, installed_version: str, no_network: list[str]
) -> None:
    progress = tmp_path / "progress.json"
    _ = progress.write_text(
        json.dumps({"stage": "checking", "updated_ts": time.time()}),
        encoding="utf-8",
    )
    service = _service(tmp_path, SpawnRecorder())

    with pytest.raises(UpdateInProgressError):
        await service.apply(_settings())


@pytest.mark.asyncio
async def test_apply_ignores_stale_progress_after_dead_guardian(
    tmp_path: Path, installed_version: str, no_network: list[str]
) -> None:
    progress = tmp_path / "progress.json"
    _ = progress.write_text(
        json.dumps({"stage": "checking", "updated_ts": time.time() - 5 * 3600}),
        encoding="utf-8",
    )
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)

    result = await service.apply(_settings())

    assert result["scheduled"] is True
    assert len(spawn.calls) == 1


@pytest.mark.asyncio
async def test_apply_maps_spawn_oserror_to_check_failed(
    tmp_path: Path, installed_version: str, no_network: list[str]
) -> None:
    def refusing_spawn(cmd: list[str]) -> None:
        raise OSError("cannot exec")

    service = _service(tmp_path, refusing_spawn)

    with pytest.raises(UpdateCheckFailedError, match="guardian"):
        await service.apply(_settings())


@pytest.mark.asyncio
async def test_run_auto_tick_applies_only_when_update_available(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def older(url: str) -> str:
        return '[project]\nversion = "5.0.0"\n'

    monkeypatch.setattr(updater_module, "_fetch_text", older)
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)

    assert await service.run_auto_tick(_settings()) is False
    assert spawn.calls == []

    async def newer(url: str) -> str:
        return '[project]\nversion = "5.23.0"\n'

    monkeypatch.setattr(updater_module, "_fetch_text", newer)
    (tmp_path / "state.json").unlink()  # expire the TTL cache between ticks

    assert await service.run_auto_tick(_settings()) is True
    assert len(spawn.calls) == 1


@pytest.mark.asyncio
async def test_run_auto_tick_swallows_check_failures(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing_fetch(url: str) -> str:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(updater_module, "_fetch_text", failing_fetch)
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)

    assert await service.run_auto_tick(_settings()) is False
    assert spawn.calls == []


@pytest.mark.asyncio
async def test_active_stages_cover_guardian_progress_windows() -> None:
    assert {"scheduled", "checking", "installing"} == set(ACTIVE_STAGES)


def test_guardian_scripts_ship_beside_the_updater_module() -> None:
    ps1 = (Path(updater_module.__file__).with_name("update_guardian.ps1")).read_text(
        encoding="utf-8"
    )
    sh = (Path(updater_module.__file__).with_name("update_guardian.sh")).read_text(
        encoding="utf-8"
    )
    for script in (ps1, sh):
        assert "uv tool install" in script
        # A startup check stands where the test suite ran: CI runs the tests.
        assert Path(update_startup_check.__file__).name in script
        assert "pytest" not in script
        # FCC downloads the archive itself: a policy may keep the guardian's
        # shell off the network, as the Windows firewall can do to PowerShell.
        assert "source.zip" in script
        assert re.search(r"Invoke-WebRequest|curl|wget|https?://", script) is None
    # A successful update must clean the extracted tree and archive behind it
    # after a successful install, and never the archive before unpacking it.
    assert sh.count('rm -rf "$WORK_DIR/source" "$WORK_DIR/source.zip"') == 1
    assert "Remove-Item -LiteralPath $leftover -Recurse -Force" in ps1


@pytest.mark.parametrize("script", ["update_guardian.ps1", "update_guardian.sh"])
def test_guardian_refuses_every_installed_command(script: str) -> None:
    # A running entry point keeps its executable open, so `uv tool install`
    # cannot replace it: a command missing here fails the install half-way.
    pyproject: dict[str, dict[str, dict[str, str]]] = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )
    project = pyproject["project"]
    commands = {*project["scripts"], *project["gui-scripts"]} - {"_fcc-update-check"}
    text = Path(updater_module.__file__).with_name(script).read_text(encoding="utf-8")

    listed = set(re.findall(r"(?<![\w-])fcc-[a-z]+(?![\w-])", text))

    assert commands <= listed


def test_win32_spawn_flags_hide_window_without_detaching() -> None:
    # DETACHED_PROCESS makes a spawned powershell.exe die silently (no log,
    # no progress.json), so the guardian must hide its window with
    # CREATE_NO_WINDOW instead while staying in its own process group.
    detached_process = 0x00000008
    create_new_process_group = 0x00000200
    create_no_window = 0x08000000
    flags = updater_module._WIN32_SPAWN_FLAGS
    assert flags & create_new_process_group != 0
    assert flags & create_no_window != 0
    assert flags & detached_process == 0


def test_default_spawn_uses_hidden_window_flags_on_win32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(updater_module, "update_work_dir_path", lambda: tmp_path)
    monkeypatch.setattr(updater_module.subprocess, "Popen", FakePopen)

    updater_module.default_spawn(["powershell", "-NoProfile"])

    assert (tmp_path / "guardian.log").exists()
    kwargs = captured["kwargs"]
    assert is_wire_dict(kwargs)
    assert kwargs.get("creationflags") == updater_module._WIN32_SPAWN_FLAGS
    assert kwargs.get("stdin") is updater_module.subprocess.DEVNULL


def test_default_spawn_starts_new_session_on_posix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(updater_module, "update_work_dir_path", lambda: tmp_path)
    monkeypatch.setattr(updater_module.subprocess, "Popen", FakePopen)

    updater_module.default_spawn(["/bin/sh"])

    kwargs = captured["kwargs"]
    assert is_wire_dict(kwargs)
    assert kwargs.get("start_new_session") is True
    assert "creationflags" not in kwargs


def _fetch_returning(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    async def fake_fetch(url: str) -> str:
        return text

    monkeypatch.setattr(updater_module, "_fetch_text", fake_fetch)


def _python_arg(command: list[str]) -> str:
    if sys.platform == "win32":
        return command[command.index("-PythonSpec") + 1]
    return command[7]


@pytest.mark.asyncio
async def test_guardian_installs_with_the_target_exact_python_pin(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fetch_returning(
        monkeypatch,
        '[project]\nversion = "5.23.0"\nrequires-python = "==3.14.9"\n',
    )
    spawn = SpawnRecorder()

    await _service(tmp_path, spawn).apply(_settings())

    expected = (
        "cpython-3.14.9-windows-x86_64-none" if sys.platform == "win32" else "3.14.9"
    )
    assert _python_arg(spawn.calls[0]) == expected


@pytest.mark.asyncio
async def test_guardian_falls_back_to_running_python_without_exact_pin(
    tmp_path: Path, installed_version: str, no_network: list[str]
) -> None:
    spawn = SpawnRecorder()

    await _service(tmp_path, spawn).apply(_settings())

    info = sys.version_info
    assert f"{info.major}.{info.minor}.{info.micro}" in _python_arg(spawn.calls[0])


_ARCHIVE = "https://github.com/MysticCoss/free-claude-code/archive/refs/heads/main.zip"


def _distribution(site: Path, name: str, version: str) -> None:
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    _ = (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8"
    )


def _installed_fcc(
    environment: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    extras: tuple[str, ...] | None = None,
    torch: str | None = None,
) -> None:
    """An environment of FCC as uv tool install leaves it, on ``sys.path``.

    ``extras`` go into uv's receipt, which is absent for ``None``.
    """

    site = environment / "site-packages"
    site.mkdir(parents=True)
    monkeypatch.setattr(sys, "path", [str(site), *sys.path])
    importlib.invalidate_caches()
    if extras is not None:
        listed = ", ".join(f'"{extra}"' for extra in extras)
        fcc = (
            f'{{ name = "free-claude-code", extras = [{listed}], url = "{_ARCHIVE}" }}'
        )
        _ = (environment / "uv-receipt.toml").write_text(
            f"[tool]\nrequirements = [{fcc}]\n", encoding="utf-8"
        )
    if torch is not None:
        _distribution(site, "torch", torch)


def _kept(command: list[str]) -> tuple[str, str]:
    """The extras and the PyTorch build that a guardian command names."""

    if sys.platform == "win32":
        named = dict(zip(command[6::2], command[7::2], strict=True))
        return named.get("-Extras", ""), named.get("-TorchBackend", "")
    # bash, the script and its seven arguments; then two empty time limits.
    if len(command) == 9:
        return "", ""
    assert len(command) == 13 and command[9:11] == ["", ""], command
    return command[11], command[12]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extras", "torch", "kept"),
    [
        # Local voice with the CUDA 13.0 build of PyTorch.
        (("voice-local",), "2.14.1+cu130", ("voice-local", "cu130")),
        (("voice-local",), "2.14.1+cpu", ("voice-local", "cpu")),
        # A build from PyPI names no backend: the update takes PyPI's again.
        (("voice-local",), "2.14.1", ("voice-local", "")),
        # Nor does one built from source, whose label uv would refuse.
        (("voice-local",), "2.14.0a0+gitabc1234", ("voice-local", "")),
        (("a", "voice-local"), None, ("a,voice-local", "")),
        # A plain installation.
        ((), None, ("", "")),
        # No receipt: not an installation of uv's.
        (None, None, ("", "")),
    ],
)
async def test_guardian_keeps_the_extras_and_pytorch_build_installed(
    tmp_path: Path,
    installed_version: str,
    no_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    extras: tuple[str, ...] | None,
    torch: str | None,
    kept: tuple[str, str],
) -> None:
    """uv installs a tool again with only the extras that its command names.

    An update removed local voice: the guardian installed plain FCC.
    """

    _installed_fcc(tmp_path / "fcc", monkeypatch, extras=extras, torch=torch)
    spawn = SpawnRecorder()

    await _service(tmp_path, spawn).apply(_settings())

    assert _kept(spawn.calls[0]) == kept


@pytest.mark.asyncio
async def test_guardian_takes_the_pytorch_build_of_this_installation_only(
    tmp_path: Path,
    installed_version: str,
    no_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PyTorch elsewhere on the path, as PYTHONPATH can add one, is not FCC's."""

    _installed_fcc(tmp_path / "fcc", monkeypatch, extras=("voice-local",))
    elsewhere = tmp_path / "elsewhere"
    _distribution(elsewhere, "torch", "2.14.1+cu130")
    monkeypatch.setattr(sys, "path", [str(elsewhere), *sys.path])
    importlib.invalidate_caches()
    spawn = SpawnRecorder()

    await _service(tmp_path, spawn).apply(_settings())

    assert _kept(spawn.calls[0]) == ("voice-local", "")


@pytest.mark.asyncio
async def test_prepare_cli_update_keeps_the_extras_and_pytorch_build(
    tmp_path: Path,
    installed_version: str,
    no_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _installed_fcc(
        tmp_path / "fcc", monkeypatch, extras=("voice-local",), torch="2.14.1+cpu"
    )
    launcher = tmp_path / "launcher"

    await _service(tmp_path, SpawnRecorder()).prepare_cli_update(_settings(), launcher)

    text = _launcher_payload(launcher)
    if sys.platform == "win32":
        assert text.endswith(
            " -Extras 'voice-local' -TorchBackend 'cpu'; exit $LASTEXITCODE"
        )
    else:
        assert text.endswith(" '' '' voice-local cpu\n")


@pytest.mark.asyncio
async def test_prepare_cli_update_stages_foreground_launcher(
    tmp_path: Path,
    installed_version: str,
    no_network: list[str],
    downloads: list[str],
) -> None:
    spawn = SpawnRecorder()
    service = _service(tmp_path, spawn)
    launcher = tmp_path / "launcher"

    snapshot, available = await service.prepare_cli_update(_settings(), launcher)

    assert available is True
    assert spawn.calls == []
    assert snapshot["latest_version"] == "5.23.0"
    text = _launcher_payload(launcher)
    guardian = (
        "update_guardian.ps1" if sys.platform == "win32" else "update_guardian.sh"
    )
    assert guardian in text
    assert "5.23.0" in text
    assert downloads == [_ARCHIVE]
    assert zipfile.is_zipfile(tmp_path / "work" / "source.zip")
    # No relaunch: the CLI caller is a one-shot command, not a server.
    assert updater_module._NO_RELAUNCH_B64 in text
    assert service.snapshot(_settings())["target_version"] == "5.23.0"


def _launcher_payload(launcher: Path) -> str:
    text = launcher.read_bytes().decode("utf-8")
    if "-EncodedCommand " not in text:
        return text
    encoded = text.split("-EncodedCommand ", 1)[1].split("\r\n", 1)[0]
    return base64.b64decode(encoded).decode("utf-16-le")


@pytest.mark.asyncio
async def test_prepare_cli_update_skips_when_up_to_date(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fetch_returning(monkeypatch, '[project]\nversion = "5.22.4"\n')
    service = _service(tmp_path, SpawnRecorder())
    launcher = tmp_path / "launcher"

    snapshot, available = await service.prepare_cli_update(_settings(), launcher)

    assert available is False
    assert snapshot["update_available"] is False
    assert not launcher.exists()
    assert not (tmp_path / "work").exists()


@pytest.mark.asyncio
async def test_prepare_cli_update_raises_on_unreachable_source(
    tmp_path: Path, installed_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing_fetch(url: str) -> str:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(updater_module, "_fetch_text", failing_fetch)

    with pytest.raises(UpdateCheckFailedError):
        await _service(tmp_path, SpawnRecorder()).prepare_cli_update(
            _settings(), tmp_path / "launcher"
        )


@pytest.mark.asyncio
async def test_prepare_cli_update_refuses_source_checkouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(updater_module, "package_version", lambda: "0+unknown")

    with pytest.raises(UpdateDisabledError):
        await _service(tmp_path, SpawnRecorder()).prepare_cli_update(
            _settings(), tmp_path / "launcher"
        )


@pytest.mark.asyncio
async def test_prepare_cli_update_refuses_while_guardian_runs(
    tmp_path: Path, installed_version: str, no_network: list[str]
) -> None:
    _ = (tmp_path / "progress.json").write_text(
        json.dumps({"stage": "installing", "updated_ts": time.time()}),
        encoding="utf-8",
    )

    with pytest.raises(UpdateInProgressError):
        await _service(tmp_path, SpawnRecorder()).prepare_cli_update(
            _settings(), tmp_path / "launcher"
        )


def test_win32_launcher_is_ascii_and_quotes_powershell_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(updater_module.sys, "platform", "win32")
    launcher = tmp_path / "launcher.cmd"
    command = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        "C:\\Users\\José's 测试\\update_guardian.ps1",
        "-Cwd",
        "C:\\100%\\it's",
        "-TargetVersion",
        "-not-a-flag",
    ]

    UpdateService._write_launcher(command, launcher)

    raw = launcher.read_bytes()
    assert raw.isascii()
    text = raw.decode("ascii")
    assert text.startswith("@echo off\r\n")
    assert text.endswith("exit /b %errorlevel%\r\n")
    assert _launcher_payload(launcher) == (
        "& 'C:\\Users\\José''s 测试\\update_guardian.ps1' -Cwd 'C:\\100%\\it''s' "
        "-TargetVersion '-not-a-flag'; exit $LASTEXITCODE"
    )


@pytest.mark.skipif(sys.platform != "win32", reason="cmd + PowerShell launcher")
def test_win32_launcher_runs_guardian_at_unicode_path_and_keeps_exit_code(
    tmp_path: Path,
) -> None:
    area = tmp_path / "José's 测试 100%"
    area.mkdir()
    guardian = area / "update_guardian.ps1"
    _ = guardian.write_text(
        "param([string]$Cwd, [string]$WorkDir)\n"
        'Write-Output "cwd=$Cwd|work=$WorkDir"\n'
        "exit 7\n",
        encoding="utf-8-sig",
    )
    launcher = area / "launcher.cmd"
    UpdateService._write_launcher(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(guardian),
            "-Cwd",
            str(area),
            "-WorkDir",
            "C:\\fcc update\\work dir",
        ],
        launcher,
    )

    result = subprocess.run(
        ["cmd.exe", "/d", "/c", str(launcher)],
        capture_output=True,
        timeout=60,
    )

    assert result.returncode == 7, result.stderr
    output = result.stdout.decode("utf-8", errors="replace")
    assert "work=C:\\fcc update\\work dir" in output
    assert "cwd=" in output


# Loads the guardian's functions without running an update.
_GUARDIAN_HARNESS = r"""
param([string]$Guardian, [string]$Case, [string]$Python, [string]$Record, [string]$Area)
$ErrorActionPreference = "Stop"
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Guardian, [ref]$null, [ref]$null)
$isFunction = { param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] }
foreach ($function in $ast.FindAll($isFunction, $false)) {
    . ([scriptblock]::Create($function.Extent.Text))
}
$values = Get-Content -LiteralPath $Case -Raw -Encoding UTF8 | ConvertFrom-Json
$logged = @($Record, (Join-Path $Area "logged.json")) + $values
$exit = Invoke-LoggedProcess -FilePath $Python -ProcessArguments $logged `
    -OutFile (Join-Path $Area "out.txt") -ErrFile (Join-Path $Area "err.txt") -TimeoutSeconds 60
$Cwd = $Area
$relaunch = @($Python, $Record, (Join-Path $Area "relaunched.json")) + $values
$RelaunchB64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($relaunch -join "`n"))
Start-Relaunch
exit $exit
"""


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_passes_each_argument_whole(tmp_path: Path) -> None:
    """``Start-Process`` joins its argument list with bare spaces.

    Unquoted, a value holding a space reached the program as several: a test
    expression once ran no tests at all, and a profile path would break the same
    way.
    """

    area = tmp_path / "José's 测试 100% dir"
    area.mkdir()
    values = [
        "--from",
        "free-claude-code@C:/Users/Ana Núñez/.fcc/update/source",
        "C:\\Users\\Ana Núñez\\.fcc\\update\\update_startup_check.py",
        "not a and not b",
        "C:\\ends with a backslash\\",
        'say "hi" \\" twice',
        "plain",
        "back\\slash",
    ]
    case = area / "case.json"
    _ = case.write_text(json.dumps(values), encoding="utf-8")
    record = area / "record argv.py"
    _ = record.write_text(
        "import json, os, sys\n"
        "path = sys.argv[1]\n"
        "with open(path + '.tmp', 'w', encoding='utf-8') as stream:\n"
        "    json.dump(sys.argv[2:], stream)\n"
        "os.replace(path + '.tmp', path)\n",
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    _ = harness.write_text(_GUARDIAN_HARNESS, encoding="ascii")

    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(harness),
            "-Guardian",
            str(Path(updater_module.__file__).with_name("update_guardian.ps1")),
            "-Case",
            str(case),
            "-Python",
            # No console window flashes up for the relaunched process.
            str(Path(sys.executable).with_name("pythonw.exe")),
            "-Record",
            str(record),
            "-Area",
            str(area),
        ],
        capture_output=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    relaunched = area / "relaunched.json"
    deadline = time.monotonic() + 30
    while not relaunched.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    for name in ("logged.json", "relaunched.json"):
        received = load_json_value((area / name).read_text(encoding="utf-8"))
        assert received == values, name


_LOGGED_PROCESS_HARNESS = r"""
param([string]$Guardian, [string]$Python, [string]$Area, [string]$Cases)
$ErrorActionPreference = "Stop"
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Guardian, [ref]$null, [ref]$null)
$isFunction = { param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] }
foreach ($function in $ast.FindAll($isFunction, $false)) {
    . ([scriptblock]::Create($function.Extent.Text))
}
# A busy machine: a short process has ended before anyone looks at it.
function Start-Process {
    param(
        $FilePath, $ArgumentList, $WorkingDirectory, [switch]$NoNewWindow,
        [switch]$PassThru, $RedirectStandardOutput, $RedirectStandardError
    )
    $started = Microsoft.PowerShell.Management\Start-Process @PSBoundParameters
    Start-Sleep -Milliseconds 500
    $started
}
$list = Get-Content -LiteralPath $Cases -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($case in $list) {
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    $exit = Invoke-LoggedProcess -FilePath $Python -ProcessArguments @("-c", $case.code) `
        -OutFile (Join-Path $Area "$($case.name).out") -ErrFile (Join-Path $Area "$($case.name).err") `
        -TimeoutSeconds $case.timeout -WorkingDirectory $Area
    Write-Output "$($case.name)=$exit $($watch.ElapsedMilliseconds)"
}
"""

# Python that runs for 20 s, or until the test makes a file named "stop".
_UNTIL_STOPPED = (
    "import os, time; "
    "any(os.path.exists('stop') or time.sleep(0.1) for _ in range(200))"
)


def _released(path: Path) -> bool:
    """Whether the file can go: Windows refuses while a process holds it open."""
    deadline = time.monotonic() + 5
    while True:
        try:
            path.unlink()
            return True
        except PermissionError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_judges_a_process_by_its_exit_code(tmp_path: Path) -> None:
    """``Start-Process`` finds the process again by its number.

    The exit code of one that had ended by then was lost, so on a busy machine a
    gate that passed at once was red: "pytest failed (exit )". A gate that runs
    too long ends with all it started: killed alone, ``uv.exe`` left its pytest
    running in the update tree.
    """

    area = tmp_path / "José's 测试 dir"
    area.mkdir()
    size = 300_000
    child = "held = open('child.held', 'w'); " + _UNTIL_STOPPED
    sources: dict[str, tuple[str, int]] = {
        "passes": ("", 60),
        "fails": ("raise SystemExit(7)", 60),
        "without limit": ("raise SystemExit(5)", 0),
        "much output": (
            f"import sys; sys.stdout.write('o' * {size}); sys.stderr.write('e' * {size})",
            60,
        ),
        # Like uv.exe, it starts a process that outlives a kill of its parent.
        "too long": (
            "import os, subprocess, sys, time; held = open('too long.held', 'w'); "
            f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
            "any(os.path.exists('child.held') or time.sleep(0.05) for _ in range(400)); "
            f"print('begun', flush=True); {_UNTIL_STOPPED}",
            5,
        ),
        "leaves a child": (
            "import subprocess, sys; "
            f"subprocess.Popen([sys.executable, '-c', {_UNTIL_STOPPED!r}], "
            "stdout=sys.stdout, stderr=sys.stderr); "
            "print('done', flush=True); raise SystemExit(3)",
            60,
        ),
    }
    cases = area / "cases.json"
    _ = cases.write_text(
        json.dumps(
            [
                {"name": name, "code": code, "timeout": timeout}
                for name, (code, timeout) in sources.items()
            ]
        ),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    _ = harness.write_text(_LOGGED_PROCESS_HARNESS, encoding="ascii")
    log = tmp_path / "harness.log"

    try:
        # A file, not a pipe: a pipe would keep the test waiting for whatever a
        # case left running, until it ended on its own.
        with log.open("wb") as output:
            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(harness),
                    "-Guardian",
                    str(Path(updater_module.__file__).with_name("update_guardian.ps1")),
                    "-Python",
                    sys.executable,
                    "-Area",
                    str(area),
                    "-Cases",
                    str(cases),
                ],
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=120,
            )
        text = log.read_bytes().decode(errors="replace")

        assert result.returncode == 0, text
        results = [line.partition("=") for line in text.splitlines()]
        assert {name: outcome.split()[0] for name, _, outcome in results} == {
            "passes": "0",
            "fails": "7",
            "without limit": "5",
            "much output": "0",
            "too long": "-99",
            "leaves a child": "3",
        }, text
        assert (area / "much output.out").read_bytes() == b"o" * size
        assert (area / "much output.err").read_bytes() == b"e" * size
        assert (area / "too long.out").read_bytes().split() == [b"begun"]
        assert (area / "leaves a child.out").read_bytes().split() == [b"done"]
        # Nobody waits 20 s for a process that runs too long, or for what a
        # process leaves holding its output.
        took = {name: int(outcome.split()[1]) for name, _, outcome in results}
        assert took["too long"] < 15_000, text
        assert took["leaves a child"] < 15_000, text
        # The process that ran too long is gone, and so is the one it started.
        assert _released(area / "too long.held")
        assert _released(area / "child.held"), "the timeout left a child running"
    finally:
        (area / "stop").touch()


_GUARDIAN_PYTHON = "cpython-3.14.9-windows-x86_64-none"
# How both guardians export the new version's uv.lock as constraints: every
# pin, read as it is, of what the install gets with any of its extras (the
# project itself comes from the archive).
_LOCK_EXPORT = (
    "--frozen --no-default-groups --all-extras --no-emit-project --no-hashes"
    " --format requirements.txt --color never"
)
# The export of a stub uv: PyTorch's CUDA 13.0 build pinned for some platforms.
_EXPORTED_LOCK = (
    "# This file was autogenerated by uv via the following command:\n"
    "#    uv export --frozen --all-extras\n"
    "fastapi==0.141.1\n"
    "    # via free-claude-code\n"
    "pytorch-triton==3.5.0+git8d4d3ba7\n"
    "torch==2.14.1+cu130 ; sys_platform == 'linux' or sys_platform == 'win32'\n"
    "    # via free-claude-code\n"
)
# The constraints of the install: each version, whatever the PyTorch build.
_PINS = (
    "# This file was autogenerated by uv via the following command:\n"
    "#    uv export --frozen --all-extras\n"
    "fastapi==0.141.1\n"
    "    # via free-claude-code\n"
    "pytorch-triton==3.5.0\n"
    "torch==2.14.1 ; sys_platform == 'linux' or sys_platform == 'win32'\n"
    "    # via free-claude-code\n"
)
# What uv says when the archive has no uv.lock.
_NO_LOCK = (
    "Unable to find lockfile at `uv.lock`, but `--frozen` was provided. To create"
    " a lockfile, run `uv lock` or `uv sync` without the flag."
)


def _cpu_fallback_note(kept: str, check_err: Path | str) -> str:
    """What the Admin UI shows after an update that fell back to the CPU build."""

    return (
        "Local voice now runs on the CPU: the last update installed the CPU build of"
        f" PyTorch, since the new version did not start with {kept} (see {check_err})."
        " The README's Update section shows how to reinstall FCC with another build."
    )


# What uv says when the pins leave no version of the PyTorch build that FCC has.
_NO_SOLUTION = "error: No solution found when resolving tool dependencies"
# What the startup check says when that build brings what the pins lack, as the
# Intel GPU build does.
_UNPINNED = (
    f"{update_startup_check.UNPINNED}, which may be out of date: intel-sycl-rt 2025.1"
)
# A failure that says nothing against the build.
_DOWNLOAD_FAILED = "error: Request failed after 3 retries"


def _run_win32_guardian(
    tmp_path: Path,
    *,
    module_path: str | None = None,
    check_exit: int = 0,
    check_errors: tuple[str, ...] = (),
    retry_exit: int = 0,
    check_seconds: int = 0,
    check_timeout: int | None = None,
    export_exit: int = 0,
    export_errors: tuple[str, ...] = (),
    extras: str = "",
    torch_backend: str = "",
) -> tuple[int, JsonObject, list[str]]:
    """Run a whole update on a local archive with a stub uv.

    The stub's export of the lock writes ``_EXPORTED_LOCK`` and the lines
    ``export_errors``, and exits with ``export_exit``. Its first startup check
    writes the lines ``check_errors``, takes about ``check_seconds`` and exits
    with ``check_exit``; any later one copies the progress file to
    ``tools/retry-progress.json`` and exits with ``retry_exit`` at once.
    Returns the guardian's exit code, its final state and every call to uv.
    """

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    _write_archive(work_dir / "source.zip")
    tools = tmp_path / "tools"
    tools.mkdir()
    _ = (tools / "exported.txt").write_text(_EXPORTED_LOCK, encoding="utf-8")
    # ping waits a second between its echoes, in a process of its own.
    wait = (
        f"ping -n {check_seconds + 1} 127.0.0.1 >nul & " if check_seconds != 0 else ""
    )
    # No path written into the stub: cmd reads it in the OEM code page.
    _ = (tools / "uv.cmd").write_text(
        '@>>"%~dp0calls.txt" echo %*\n'
        '@if "%1"=="export" goto export\n'
        '@if "%1 %2"=="tool run" goto check\n'
        "@exit /b 0\n"
        ":check\n"
        '@if exist "%~dp0checked" goto retry\n'
        '@type nul >"%~dp0checked"\n'
        + "".join(f"@>&2 echo {line}\n" for line in check_errors)
        + f"@{wait}exit /b {check_exit}\n"
        ":retry\n"
        '@copy /y "%~dp0..\\progress.json" "%~dp0retry-progress.json" >nul\n'
        f"@exit /b {retry_exit}\n"
        ":export\n"
        '@copy /y "%~dp0exported.txt" "%~dp0..\\work\\lock.txt" >nul\n'
        + "".join(f"@>&2 echo {line}\n" for line in export_errors)
        + f"@exit /b {export_exit}\n",
        encoding="ascii",
        newline="\r\n",
    )
    script = Path(updater_module.__file__).with_name("update_guardian.ps1")
    # Whoever runs this test may be using FCC meanwhile; the guardian would refuse.
    text, patched = re.subn(
        r"\$FccCommands = @\([^)]*\)",
        "$FccCommands = @()",
        script.read_text(encoding="utf-8"),
    )
    assert patched == 1
    guardian = tmp_path / "update_guardian.ps1"
    _ = guardian.write_text(text, encoding="utf-8-sig")
    progress = tmp_path / "progress.json"
    environment = {
        **os.environ,
        "PATH": os.pathsep.join([str(tools), os.environ["PATH"]]),
    }
    if module_path is not None:
        environment["PSMODULEPATH"] = module_path

    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(guardian),
            "-WaitPid",
            "999999999",
            "-TargetVersion",
            "5.23.0",
            "-WorkDir",
            str(work_dir),
            "-ProgressFile",
            str(progress),
            "-RelaunchB64",
            updater_module._NO_RELAUNCH_B64,
            "-PythonSpec",
            _GUARDIAN_PYTHON,
            "-Cwd",
            str(tmp_path),
            *(
                ["-CheckTimeoutSeconds", str(check_timeout)]
                if check_timeout is not None
                else []
            ),
            *(["-Extras", extras] if extras != "" else []),
            *(["-TorchBackend", torch_backend] if torch_backend != "" else []),
        ],
        env=environment,
        capture_output=True,
        timeout=120,
    )

    state = load_json_value(progress.read_text(encoding="utf-8"))
    assert isinstance(state, dict), result.stdout + result.stderr
    # cmd writes in the OEM code page: a profile path may not decode as UTF-8.
    calls = (tools / "calls.txt").read_text(encoding="utf-8", errors="replace")
    return result.returncode, state, calls.splitlines()


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_checks_on_the_interpreter_it_installs(tmp_path: Path) -> None:
    """FCC on Windows is x64, also on Arm64 machines.

    Left to choose, uv takes a native interpreter there, and some dependencies
    have no wheels for it: the check would fail for a reason the install never
    meets.
    """

    exit_code, state, calls = _run_win32_guardian(tmp_path)

    assert (exit_code, state["stage"]) == (0, "done"), state
    _export, check, install = calls
    assert check.startswith(
        "tool run --isolated --refresh-package free-claude-code "
        f"--python {_GUARDIAN_PYTHON} --constraints "
    )
    assert "\\work\\update_startup_check.py" in check.split(" python ", 1)[1]
    assert install.startswith("tool install ")
    assert f" --python {_GUARDIAN_PYTHON} " in install


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_pins_the_check_and_the_install_to_the_lock(
    tmp_path: Path,
) -> None:
    """CI tests the versions in uv.lock; left to resolve, uv takes the newest.

    The check also gets the pins, to refuse what they leave out.
    """

    exit_code, state, calls = _run_win32_guardian(tmp_path)

    assert (exit_code, state["stage"]) == (0, "done"), state
    work = tmp_path / "work"
    constraints = work / "constraints.txt"
    assert calls[0] == (
        f"export --project {work / 'source' / 'free-claude-code-main'} {_LOCK_EXPORT}"
        f" --output-file {work / 'lock.txt'}"
    )
    assert constraints.read_text(encoding="utf-8").splitlines() == _PINS.splitlines()
    _export, check, install = calls
    assert (
        f" --constraints {constraints} --no-sources --from free-claude-code@" in check
    )
    assert check.endswith(f" {work / 'update_startup_check.py'} {constraints}")
    assert f" --constraints {constraints} --no-sources free-claude-code@" in install


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_keeps_the_extras_and_pytorch_build(tmp_path: Path) -> None:
    """uv installs a tool again with only the extras that its command names.

    And the archive's source for torch, the CUDA 13.0 index, would replace the
    PyTorch build installed: the backend that the update names goes with
    --no-sources.
    """

    exit_code, state, calls = _run_win32_guardian(
        tmp_path, extras="a,voice-local", torch_backend="cpu"
    )

    assert (exit_code, state["stage"]) == (0, "done"), state
    export, check, install = calls
    assert f" {_LOCK_EXPORT} " in export
    kept = " --no-sources --torch-backend cpu "
    assert f"{kept}--from free-claude-code[a,voice-local]@" in check
    assert f"{kept}free-claude-code[a,voice-local]@" in install
    assert "note" not in state


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
@pytest.mark.parametrize(
    ("errors", "ending"),
    [
        (
            ("warning: first", f"error: {_NO_LOCK}", "hint: last"),
            f". uv says: {_NO_LOCK}",
        ),
        (("uv stopped",), "; see {work}\\export.err"),
    ],
)
def test_win32_guardian_installs_nothing_without_a_usable_lock(
    tmp_path: Path, errors: tuple[str, ...], ending: str
) -> None:
    """A lock that is missing, unreadable, or needs a newer uv: uv says which."""

    exit_code, state, calls = _run_win32_guardian(
        tmp_path, export_exit=2, export_errors=errors
    )

    assert (exit_code, state["stage"]) == (1, "error"), state
    assert state["error"] == (
        "The new version's uv.lock could not be used (uv export exit 2)."
        " Nothing was installed" + ending.format(work=tmp_path / "work")
    )
    assert [call.split()[0] for call in calls] == ["export"]


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
@pytest.mark.parametrize(
    ("extras", "torch_backend", "error"),
    [
        ("", "", _NO_SOLUTION),
        # The CPU build already, or no PyTorch to change: no second check.
        ("voice-local", "cpu", _NO_SOLUTION),
        ("", "cu132", _NO_SOLUTION),
        # Nor after a failure that says nothing against the build: the CPU
        # build would take the GPU away for nothing.
        ("voice-local", "cu132", _DOWNLOAD_FAILED),
    ],
)
def test_win32_guardian_installs_nothing_after_a_failed_check(
    tmp_path: Path, extras: str, torch_backend: str, error: str
) -> None:
    exit_code, state, calls = _run_win32_guardian(
        tmp_path,
        check_exit=3,
        check_errors=(error,),
        extras=extras,
        torch_backend=torch_backend,
    )

    assert (exit_code, state["stage"]) == (1, "error"), state
    assert state["error"] == (
        "The new version's startup check failed (exit 3). Nothing was installed;"
        f" see {tmp_path / 'work' / 'check.err'}"
    )
    assert [call.split()[:2] for call in calls] == [
        ["export", "--project"],
        ["tool", "run"],
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
@pytest.mark.parametrize(
    ("torch_backend", "kept", "first", "error"),
    [
        (
            "cu132",
            "the cu132 build of PyTorch",
            " --torch-backend cu132 --from ",
            _NO_SOLUTION,
        ),
        ("", "PyTorch from PyPI", " --no-sources --from ", _NO_SOLUTION),
        ("xpu", "the xpu build of PyTorch", " --torch-backend xpu --from ", _UNPINNED),
    ],
    ids=["cuda", "pypi", "intel"],
)
def test_win32_guardian_falls_back_to_the_cpu_build_of_pytorch(
    tmp_path: Path, torch_backend: str, kept: str, first: str, error: str
) -> None:
    """A build that the new uv.lock cannot use, such as a Linux CUDA build whose
    libraries it pins at other versions: local voice goes on, on the CPU.
    """

    exit_code, state, calls = _run_win32_guardian(
        tmp_path,
        check_exit=1,
        check_errors=(error,),
        extras="voice-local",
        torch_backend=torch_backend,
    )

    assert (exit_code, state["stage"]) == (0, "done"), state
    work = tmp_path / "work"
    _export, check, retry, install = calls
    assert f"{first}free-claude-code[voice-local]@" in check
    cpu = " --no-sources --torch-backend cpu "
    assert f"{cpu}--from free-claude-code[voice-local]@" in retry
    assert f"{cpu}free-claude-code[voice-local]@" in install
    retrying = load_json_value(
        (tmp_path / "tools" / "retry-progress.json").read_text(encoding="utf-8")
    )
    assert isinstance(retrying, dict)
    assert (retrying["stage"], retrying["message"]) == (
        "checking",
        f"The new version's startup check failed with {kept};"
        " checking with the CPU build...",
    )
    assert state["message"] == (
        "Installed version 5.23.0 with the CPU build of PyTorch, since its startup"
        f" check failed with {kept} (see {work / 'check.err'}). Relaunching..."
    )
    assert state["note"] == _cpu_fallback_note(kept, work / "check.err")
    assert (work / "check-cpu.out").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_installs_nothing_when_the_cpu_build_fails_too(
    tmp_path: Path,
) -> None:
    exit_code, state, calls = _run_win32_guardian(
        tmp_path,
        check_exit=1,
        check_errors=(_NO_SOLUTION,),
        retry_exit=4,
        extras="voice-local",
        torch_backend="cu132",
    )

    assert (exit_code, state["stage"]) == (1, "error"), state
    work = tmp_path / "work"
    assert state["error"] == (
        "The new version's startup check failed (exit 1) with the cu132 build of"
        " PyTorch, and failed (exit 4) with the CPU build. Nothing was installed;"
        f" see {work / 'check.err'} and {work / 'check-cpu.err'}"
    )
    assert [call.split()[:2] for call in calls] == [
        ["export", "--project"],
        ["tool", "run"],
        ["tool", "run"],
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_stops_a_check_that_takes_too_long(tmp_path: Path) -> None:
    """Nor does a check with the CPU build follow: it could take as long."""

    started = time.monotonic()

    exit_code, state, calls = _run_win32_guardian(
        tmp_path,
        check_errors=(_NO_SOLUTION,),
        check_seconds=60,
        check_timeout=2,
        extras="voice-local",
        torch_backend="cu132",
    )

    assert (exit_code, state["stage"]) == (1, "error"), state
    assert "startup check timed out after 2 seconds" in str(state["error"])
    assert [call.split()[:2] for call in calls] == [
        ["export", "--project"],
        ["tool", "run"],
    ]
    # Nobody waits for the check, or for what it started, to end on its own.
    assert time.monotonic() - started < 30


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell update guardian")
def test_win32_guardian_survives_the_module_path_of_powershell_7(
    tmp_path: Path,
) -> None:
    """FCC started from PowerShell 7 hands its module path to the guardian.

    Windows PowerShell then loaded the Expand-Archive of PowerShell 7, which
    needs a newer .NET: no update could be unpacked.
    """

    modules = tmp_path / "PowerShell 7 modules"
    archive_module = modules / "Microsoft.PowerShell.Archive"
    archive_module.mkdir(parents=True)
    _ = (archive_module / "Microsoft.PowerShell.Archive.psd1").write_text(
        "@{ RootModule = 'Microsoft.PowerShell.Archive.psm1'; ModuleVersion = '1.2.5';"
        " FunctionsToExport = 'Expand-Archive' }\n",
        encoding="ascii",
    )
    _ = (archive_module / "Microsoft.PowerShell.Archive.psm1").write_text(
        "function Expand-Archive { throw 'This module needs a newer .NET.' }\n",
        encoding="ascii",
    )

    exit_code, state, calls = _run_win32_guardian(
        tmp_path,
        module_path=os.pathsep.join([str(modules), os.environ.get("PSMODULEPATH", "")]),
    )

    assert (exit_code, state["stage"]) == (0, "done"), state
    export, check, install = calls
    assert export.startswith("export ")
    assert check.startswith("tool run ")
    assert install.startswith("tool install ")


def test_guardians_export_this_lock_as_pins_that_the_check_reads(
    tmp_path: Path,
) -> None:
    """Every installed guardian exports the lock of each later version this way.

    A lock that uv cannot export so stops every update, and a dependency that
    is not pinned by version (a Git or path one) fails every startup check.
    """

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    root = Path(__file__).resolve().parents[2]
    constraints = tmp_path / "constraints.txt"

    result = subprocess.run(
        [
            uv,
            "export",
            "--project",
            str(root),
            *_LOCK_EXPORT.split(),
            "--output-file",
            str(constraints),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    pins = [
        line
        for line in constraints.read_text(encoding="utf-8").splitlines()
        if line != "" and not line.startswith(("#", " "))
    ]
    assert len(pins) > 50
    assert [line for line in pins if update_startup_check.PIN.match(line) is None] == []
    assert not any(
        line.lower().startswith(f"{update_startup_check.DISTRIBUTION}==")
        for line in pins
    )


def test_updates_ignore_no_source_but_the_pytorch_index() -> None:
    """Guardians install with --no-sources, from where the installers install.

    The source for torch, the CUDA 13.0 index, has no macOS wheels and would
    replace the PyTorch build installed. A source for anything else would be
    ignored too, and its pin looked up on PyPI, where it may not be.
    """

    pyproject: dict[str, dict[str, dict[str, dict[str, object]]]] = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )

    assert set(pyproject["tool"]["uv"].get("sources", {})) <= {"torch"}


# What the POSIX guardian calls, next to uv and the program it relaunches.
_POSIX_GUARDIAN_TOOLS = (
    "base64",
    "cat",
    "date",
    "dirname",
    "env",
    "find",
    "grep",
    "gzip",
    "head",
    "mkdir",
    "nohup",
    "pgrep",
    "python3",
    "rm",
    "sed",
    "sh",
    "sleep",
    "unzip",
)


def _executable(path: Path, body: str) -> None:
    _ = path.write_text(f"#!/bin/sh\n{body}", encoding="utf-8", newline="\n")
    path.chmod(0o755)


def _run_posix_guardian(
    tmp_path: Path,
    *,
    uv_directory: str = "system",
    system: str = "Linux",
    app: bool = False,
    app_exit: int = 0,
    check: str = "",
    check_timeout: int | None = None,
    export: str = "",
    extras: str = "",
    torch_backend: str = "",
) -> tuple[JsonObject, list[str], str, str]:
    """Run a whole update on a local archive with only stubs around it.

    ``check`` and ``export`` are shell code that the stub uv runs as the startup
    check and as the export of the lock; the export writes ``_EXPORTED_LOCK``
    unless told otherwise. Returns the final state, every call to uv and to the
    app installer, the PATH of the relaunched program, and the guardian's own
    output. Fails when anything that the update started still runs after it:
    the relaunched stub ends at once.
    """

    # The macOS app, opened from Finder, finds the system's bash 3.2.
    bash = "/bin/bash" if Path("/bin/bash").is_file() else shutil.which("bash")
    if bash is None:
        pytest.skip("the guardian needs bash")
    if shutil.which("unzip") is None and shutil.which("python3") is None:
        pytest.skip("the guardian needs unzip or python3")
    home = tmp_path / "home of a user"
    tools = tmp_path / "system"
    tool_bin = tmp_path / "tool bin"
    for directory in (home, tools, tool_bin):
        directory.mkdir()
    for name in _POSIX_GUARDIAN_TOOLS:
        found = shutil.which(name)
        if found is not None:
            (tools / name).symlink_to(found)
    _executable(tools / "uname", f"echo {system}\n")
    calls = tmp_path / "calls.txt"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    _write_archive(work_dir / "source.zip")
    exported = tmp_path / "exported lock.txt"
    _ = exported.write_text(_EXPORTED_LOCK, encoding="utf-8")
    if export == "":
        export = f"cat '{exported}' >'{work_dir}/lock.txt'\n"
    uv = tools / "uv" if uv_directory == "system" else home / uv_directory / "uv"
    uv.parent.mkdir(parents=True, exist_ok=True)
    _executable(
        uv,
        f"printf '%s' \"$PATH\" >'{tmp_path / 'path of uv.txt'}'\n"
        f"echo \"uv $*${{UV_PYTHON_PREFERENCE:+ (preference)}}\" >>'{calls}'\n"
        f"[ \"$*\" != 'tool dir --bin' ] || echo '{tool_bin}'\n"
        + (f'if [ "$1 $2" = "tool run" ]; then\n{check}fi\n' if check != "" else "")
        + f'if [ "$1" = "export" ]; then\n{export}fi\n',
    )
    _executable(
        tool_bin / "fcc-desktop",
        f"echo \"fcc-desktop $*\" >>'{calls}'\necho 'from the app'\nexit {app_exit}\n",
    )
    if app:
        (home / "Applications/Free Claude Code.app").mkdir(parents=True)
    relaunched = tmp_path / "relaunched.txt"
    program = tmp_path / "relaunched program"
    _executable(
        program,
        f"printf '%s' \"$PATH\" >'{relaunched}.tmp'\n"
        f"/bin/mv '{relaunched}.tmp' '{relaunched}'\n",
    )
    script = Path(updater_module.__file__).with_name("update_guardian.sh")
    # Whoever runs this test may be using FCC meanwhile; the guardian would refuse.
    text, patched = re.subn(
        r"FCC_COMMANDS=\([^)]*\)",
        "FCC_COMMANDS=(fcc-no-such-command)",
        script.read_text(encoding="utf-8"),
    )
    assert patched == 1
    # A stopped check gets one second between TERM and KILL: the tests stay short.
    text, patched = re.subn(
        r"^CHECK_GRACE_SECONDS=\d+$", "CHECK_GRACE_SECONDS=1", text, flags=re.MULTILINE
    )
    assert patched == 1
    guardian = tmp_path / "update_guardian.sh"
    _ = guardian.write_text(text, encoding="utf-8", newline="\n")
    progress = tmp_path / "progress.json"
    command = [
        bash,
        str(guardian),
        "999999999",
        "5.23.0",
        str(work_dir),
        str(progress),
        base64.b64encode(str(program).encode()).decode("ascii"),
        "3.14.9",
        str(tmp_path),
    ]
    limit = "" if check_timeout is None else str(check_timeout)
    if extras != "" or torch_backend != "":
        # As the updater passes them: after the time limits, empty for defaults.
        command += [limit, "", extras, torch_backend]
    elif limit != "":
        command.append(limit)

    # Every process that the update starts inherits this pipe, which reads as
    # closed only once none of them runs any more.
    watch, held = os.pipe()
    with open(watch, "rb", buffering=0) as running:
        try:
            result = subprocess.run(
                command,
                env={
                    "HOME": str(home),
                    "PATH": str(tools),
                    "UV_PYTHON_PREFERENCE": "system",
                },
                capture_output=True,
                encoding="utf-8",
                timeout=120,
                # In a session of its own, as the updater starts it.
                start_new_session=True,
                pass_fds=(held,),
            )
        finally:
            os.close(held)
        deadline = time.monotonic() + 30
        while not relaunched.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        ended = select.select([running], [], [], 10)[0]

    assert len(ended) > 0, "the update left a process running"
    state = load_json_value(progress.read_text(encoding="utf-8"))
    assert isinstance(state, dict)
    made = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    path = relaunched.read_text(encoding="utf-8")
    return state, made, path, result.stdout + result.stderr


_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="bash update guardian")


@_POSIX_ONLY
@pytest.mark.parametrize("directory", ["system", ".local/bin", ".cargo/bin"])
def test_posix_guardian_finds_uv_without_a_login_shell(
    tmp_path: Path, directory: str
) -> None:
    """The macOS app, started from Finder, has only the system's own PATH.

    uv is not on it, so no update could start from the app.
    """

    state, calls, path, output = _run_posix_guardian(tmp_path, uv_directory=directory)

    assert state["stage"] == "done", output
    export, check, install = calls
    assert check.startswith(
        "uv tool run --isolated --refresh-package free-claude-code "
        "--python 3.14.9 --constraints "
    )
    assert "/work/update_startup_check.py " in check.split(" python ", 1)[1]
    assert install.startswith("uv tool install --force ")
    assert "--managed-python" not in check + install
    assert all(call.endswith("(preference)") for call in (export, check, install))
    # Only the update looks further, and only where uv is: whatever else is
    # installed there would join the update. FCC comes back with the PATH it had.
    assert path == str(tmp_path / "system")
    searched = (tmp_path / "path of uv.txt").read_text(encoding="utf-8")
    added = (
        "" if directory == "system" else f":{tmp_path / 'home of a user'}/{directory}"
    )
    assert searched == path + added


@_POSIX_ONLY
def test_posix_guardian_reports_a_missing_uv(tmp_path: Path) -> None:
    # Homebrew's uv is in one of these; no other HOME can hide it.
    if any(
        Path(shared, "uv").exists()
        for shared in ("/opt/homebrew/bin", "/usr/local/bin")
    ):
        pytest.skip("uv is installed for every user here")

    state, calls, path, output = _run_posix_guardian(
        tmp_path, uv_directory="somewhere else"
    )

    assert state["stage"] == "error", output
    assert "uv was not found" in str(state["error"])
    assert calls == []
    assert path == str(tmp_path / "system")


@_POSIX_ONLY
@pytest.mark.parametrize(
    ("system", "app", "refreshed"),
    [("Darwin", True, True), ("Darwin", False, False), ("Linux", True, False)],
)
def test_posix_guardian_repairs_an_installed_macos_app(
    tmp_path: Path, system: str, app: bool, refreshed: bool
) -> None:
    """The app may be bound to a Python that the update has replaced."""

    state, calls, _path, output = _run_posix_guardian(tmp_path, system=system, app=app)

    assert state["stage"] == "done", output
    assert (
        "fcc-desktop --refresh-macos-app" in calls,
        len(calls),
        "not refreshed" in output,
    ) == (refreshed, 5 if refreshed else 3, False)


@_POSIX_ONLY
def test_posix_guardian_uses_only_managed_pythons_on_macos(tmp_path: Path) -> None:
    """As the installer does: the app loads the library of such a Python.

    uv refuses --managed-python together with a preference from the environment.
    """

    state, calls, _path, output = _run_posix_guardian(tmp_path, system="Darwin")

    assert state["stage"] == "done", output
    export, check, install = calls
    assert check.startswith(
        "uv tool run --isolated --refresh-package free-claude-code "
        "--managed-python --python 3.14.9 --constraints "
    )
    assert install.startswith("uv tool install --force ")
    assert " --managed-python --python 3.14.9 " in install
    assert "(preference)" not in export + check + install


@_POSIX_ONLY
def test_posix_guardian_keeps_an_update_whose_app_was_not_repaired(
    tmp_path: Path,
) -> None:
    state, calls, path, output = _run_posix_guardian(
        tmp_path, system="Darwin", app=True, app_exit=3
    )

    assert state["stage"] == "done", output
    assert calls[-1] == "fcc-desktop --refresh-macos-app"
    assert "the macOS app was not refreshed (exit 3)" in output
    assert (tmp_path / "work/app.out").read_text(encoding="utf-8") == "from the app\n"
    assert path != ""


@_POSIX_ONLY
def test_posix_guardian_pins_the_check_and_the_install_to_the_lock(
    tmp_path: Path,
) -> None:
    """CI tests the versions in uv.lock; left to resolve, uv takes the newest.

    The check also gets the pins, to refuse what they leave out.
    """

    state, calls, _path, output = _run_posix_guardian(tmp_path)

    assert state["stage"] == "done", output
    work = tmp_path / "work"
    constraints = work / "constraints.txt"
    assert calls[0] == (
        f"uv export --project {work}/source/free-claude-code-main {_LOCK_EXPORT}"
        f" --output-file {work}/lock.txt (preference)"
    )
    assert constraints.read_text(encoding="utf-8") == _PINS
    _export, check, install = calls
    assert (
        f" --constraints {constraints} --no-sources --from free-claude-code@" in check
    )
    assert check.endswith(f" {work}/update_startup_check.py {constraints} (preference)")
    assert f" --constraints {constraints} --no-sources free-claude-code@" in install


@_POSIX_ONLY
def test_posix_guardian_keeps_the_extras_and_pytorch_build(tmp_path: Path) -> None:
    """uv installs a tool again with only the extras that its command names.

    And the archive's source for torch, the CUDA 13.0 index, has no macOS
    wheels: the backend that the update names goes with --no-sources.
    """

    state, calls, _path, output = _run_posix_guardian(
        tmp_path, system="Darwin", extras="a,voice-local", torch_backend="cpu"
    )

    assert state["stage"] == "done", output
    export, check, install = calls
    assert f" {_LOCK_EXPORT} " in export
    kept = " --no-sources --torch-backend cpu "
    assert f"{kept}--from free-claude-code[a,voice-local]@" in check
    assert f"{kept}free-claude-code[a,voice-local]@" in install
    assert "installing: Installing free-claude-code[a,voice-local] from " in output
    assert "note" not in state


@_POSIX_ONLY
@pytest.mark.parametrize(
    ("stderr", "ending"),
    [
        (f"warning: first\nerror: {_NO_LOCK}\nhint: last\n", f". uv says: {_NO_LOCK}"),
        (
            # Quotes, backslashes and control characters would break the JSON.
            'error: The "uv.lock" at C:\\x\\y is bad\t\x1b.\n',
            ". uv says: The uv.lock at C:xy is bad.",
        ),
        # Nor is the last line lost without a newline.
        ("error: Required uv version `>=9`", ". uv says: Required uv version `>=9`"),
        ("uv stopped\n", "; see {work}/export.err"),
    ],
)
def test_posix_guardian_installs_nothing_without_a_usable_lock(
    tmp_path: Path, stderr: str, ending: str
) -> None:
    """A lock that is missing, unreadable, or needs a newer uv: uv says which."""

    state, calls, path, output = _run_posix_guardian(
        tmp_path, export=f"printf '%s' '{stderr}' >&2\nexit 2\n"
    )

    assert state["stage"] == "error", output
    assert state["error"] == (
        "The new version's uv.lock could not be used (uv export exit 2)."
        " Nothing was installed" + ending.format(work=tmp_path / "work")
    )
    assert len(calls) == 1 and calls[0].startswith("uv export "), calls
    assert path == str(tmp_path / "system")


@_POSIX_ONLY
@pytest.mark.parametrize(
    ("extras", "torch_backend", "error"),
    [
        ("", "", _NO_SOLUTION),
        # The CPU build already, or no PyTorch to change: no second check.
        ("voice-local", "cpu", _NO_SOLUTION),
        ("", "cu132", _NO_SOLUTION),
        # Nor after a failure that says nothing against the build: the CPU
        # build would take the GPU away for nothing.
        ("voice-local", "cu132", _DOWNLOAD_FAILED),
    ],
)
def test_posix_guardian_installs_nothing_after_a_failed_check(
    tmp_path: Path, extras: str, torch_backend: str, error: str
) -> None:
    state, calls, path, output = _run_posix_guardian(
        tmp_path,
        check=f'echo "{error}" >&2\nexit 3\n',
        extras=extras,
        torch_backend=torch_backend,
    )

    assert state["stage"] == "error", output
    assert state["error"] == (
        "The new version's startup check failed (exit 3). Nothing was installed;"
        f" see {tmp_path}/work/check.err"
    )
    assert len(calls) == 2, calls
    assert path == str(tmp_path / "system")


# A startup check that fails with ``{error}`` with any PyTorch but the CPU
# build, which exits with ``{cpu}``.
_FAILS_BUT_ON_THE_CPU = (
    'case "$*" in *" --torch-backend cpu "*) exit {cpu} ;; esac\n'
    'echo "{error}" >&2\nexit 1\n'
)


@_POSIX_ONLY
@pytest.mark.parametrize(
    ("torch_backend", "kept", "first", "error"),
    [
        (
            "cu132",
            "the cu132 build of PyTorch",
            " --torch-backend cu132 --from ",
            _NO_SOLUTION,
        ),
        ("", "PyTorch from PyPI", " --no-sources --from ", _NO_SOLUTION),
        ("xpu", "the xpu build of PyTorch", " --torch-backend xpu --from ", _UNPINNED),
    ],
    ids=["cuda", "pypi", "intel"],
)
def test_posix_guardian_falls_back_to_the_cpu_build_of_pytorch(
    tmp_path: Path, torch_backend: str, kept: str, first: str, error: str
) -> None:
    """A build that the new uv.lock cannot use, such as a Linux CUDA build whose
    libraries it pins at other versions: local voice goes on, on the CPU.
    """

    state, calls, path, output = _run_posix_guardian(
        tmp_path,
        check=_FAILS_BUT_ON_THE_CPU.format(cpu=0, error=error),
        extras="voice-local",
        torch_backend=torch_backend,
    )

    assert state["stage"] == "done", output
    work = tmp_path / "work"
    _export, check, retry, install = calls
    assert f"{first}free-claude-code[voice-local]@" in check
    cpu = " --no-sources --torch-backend cpu "
    assert f"{cpu}--from free-claude-code[voice-local]@" in retry
    assert f"{cpu}free-claude-code[voice-local]@" in install
    assert (
        f"checking: The new version's startup check failed with {kept};"
        " checking with the CPU build..."
    ) in output
    assert state["message"] == (
        "Installed version 5.23.0 with the CPU build of PyTorch, since its startup"
        f" check failed with {kept} (see {work}/check.err). Relaunching..."
    )
    assert state["note"] == _cpu_fallback_note(kept, f"{work}/check.err")
    assert (work / "check-cpu.out").is_file()
    assert path == str(tmp_path / "system")


@_POSIX_ONLY
def test_posix_guardian_installs_nothing_when_the_cpu_build_fails_too(
    tmp_path: Path,
) -> None:
    state, calls, path, output = _run_posix_guardian(
        tmp_path,
        check=_FAILS_BUT_ON_THE_CPU.format(cpu=4, error=_NO_SOLUTION),
        extras="voice-local",
        torch_backend="cu132",
    )

    assert state["stage"] == "error", output
    work = tmp_path / "work"
    assert state["error"] == (
        "The new version's startup check failed (exit 1) with the cu132 build of"
        " PyTorch, and failed (exit 4) with the CPU build. Nothing was installed;"
        f" see {work}/check.err and {work}/check-cpu.err"
    )
    assert len(calls) == 3, calls
    assert path == str(tmp_path / "system")


def _stuck_check(ready: Path, then: str = "") -> str:
    """Shell code for a startup check that would run for a minute.

    It starts a process that ignores TERM, as one that is slow to clean up does,
    and runs ``then`` once that process has written its PID to ``ready``.
    """

    return (
        f"sh -c 'trap \"\" TERM; echo $$ >\"$0\"; exec sleep 60' '{ready}' &\n"
        f"until [ -s '{ready}' ]; do sleep 0.1; done\n"
        f"{then}exec sleep 60\n"
    )


@_POSIX_ONLY
def test_posix_guardian_stops_a_check_that_takes_too_long(tmp_path: Path) -> None:
    """A stock Mac has no `timeout`; the guardian keeps the time itself.

    All of the check ends, even what ignores TERM: it would go on using the
    update folder. Nor does a check with the CPU build follow: it could take as
    long.
    """

    ready = tmp_path / "ready"
    started = time.monotonic()

    state, calls, path, output = _run_posix_guardian(
        tmp_path,
        check=f'echo "{_NO_SOLUTION}" >&2\n' + _stuck_check(ready),
        check_timeout=2,
        extras="voice-local",
        torch_backend="cu132",
    )

    assert state["stage"] == "error", output
    assert "startup check timed out after 2 seconds" in str(state["error"])
    assert ready.read_text(encoding="utf-8").strip() != ""
    assert len(calls) == 2, calls
    assert path == str(tmp_path / "system")
    # Not after the minute that the check would have taken.
    assert time.monotonic() - started < 30


@_POSIX_ONLY
@pytest.mark.parametrize("stop", ["INT", "TERM", "HUP"])
def test_posix_guardian_ends_its_check_when_it_is_stopped(
    tmp_path: Path, stop: str
) -> None:
    """Ctrl+C in fcc-update, a closed terminal, a shutdown.

    The signal reaches the guardian's process group, not the check's own:
    without the guardian, the check would go on in the update folder.
    """

    # Nor can the guardian catch a signal that it starts with ignored. An FCC
    # that an update relaunched ignores SIGINT and SIGHUP, and so does an older
    # guardian's test gate that runs these tests.
    if signal.getsignal(signal.Signals[f"SIG{stop}"]) is signal.SIG_IGN:
        pytest.skip(f"SIG{stop} is ignored here")
    ready = tmp_path / "ready"
    started = time.monotonic()

    state, calls, path, output = _run_posix_guardian(
        tmp_path,
        # As a terminal does, to the process group that the guardian leads.
        check=_stuck_check(ready, f'kill -s {stop} -- "-$PPID"\n'),
    )

    assert state["stage"] == "error", output
    assert f"stopped by SIG{stop} " in str(state["error"])
    assert ready.read_text(encoding="utf-8").strip() != ""
    assert len(calls) == 2, calls
    assert path == str(tmp_path / "system")
    assert time.monotonic() - started < 30

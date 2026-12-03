import os
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from free_claude_code.application import update_startup_check


def test_startup_check_imports_the_server_without_starting_it(tmp_path: Path) -> None:
    """The guardian runs a copy from the update folder with the new interpreter."""

    check = tmp_path / "update_startup_check.py"
    shutil.copyfile(update_startup_check.__file__, check)
    home = tmp_path / "home"
    places = {
        "HOME": home,
        "USERPROFILE": home,
        "APPDATA": home / "AppData" / "Roaming",
        "LOCALAPPDATA": home / "AppData" / "Local",
        "XDG_CONFIG_HOME": home / ".config",
        "XDG_CACHE_HOME": home / ".cache",
        "XDG_DATA_HOME": home / ".local" / "share",
        "XDG_STATE_HOME": home / ".local" / "state",
    }
    for place in places.values():
        place.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [sys.executable, str(check)],
        env={**os.environ, **{name: str(place) for name, place in places.items()}},
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    for name in update_startup_check.SERVER_MODULES:
        assert f"{name}: imported" in result.stdout
    # It runs before the install: it must not set anything up for the user.
    assert [path for path in home.rglob("*") if path.is_file()] == []


def test_startup_check_covers_what_the_server_command_imports() -> None:
    """What the check leaves out can fail only once the update is installed."""

    from free_claude_code.cli.commands import serve
    from free_claude_code.cli.uvicorn_server import RuntimeServer
    from free_claude_code.runtime.bootstrap import build_asgi_app

    started_by = {serve.__module__, build_asgi_app.__module__, RuntimeServer.__module__}

    assert started_by <= set(update_startup_check.SERVER_MODULES)


def test_startup_check_passes_a_version_that_moved_a_server_module(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The installed guardian checks later versions too, which may move modules."""

    monkeypatch.setattr(
        update_startup_check, "SERVER_MODULES", ("free_claude_code.cli.moved_away",)
    )

    assert update_startup_check.main() == 0
    assert "free_claude_code.cli.moved_away: not in this version" in (
        capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "imports", ["import a_dependency_that_is_missing", "import json.not_there"]
)
def test_startup_check_fails_when_the_server_cannot_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, imports: str
) -> None:
    """Only the module itself may be gone, never something that it needs."""

    (tmp_path / "server_that_needs_more.py").write_text(
        f"{imports}\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        update_startup_check, "SERVER_MODULES", ("server_that_needs_more",)
    )

    with pytest.raises(ModuleNotFoundError):
        update_startup_check.main()


def test_startup_check_fails_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        update_startup_check, "DISTRIBUTION", "free-claude-code-not-installed"
    )

    with pytest.raises(PackageNotFoundError):
        update_startup_check.main()

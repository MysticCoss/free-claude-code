"""An in-app update keeps the installed macOS application working."""

import os
import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

from free_claude_code.cli import macos_app, macos_app_refresh
from free_claude_code.cli.desktop_assets import app_icon_bytes

SETTINGS = {
    "PythonExecutable": "/venv/bin/python",
    "PythonLibrary": "/managed/libpython3.14.dylib",
    "PythonVersion": "3.14.11",
}


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home's 日本語"
    home.mkdir()
    package = tmp_path / "package"
    package.mkdir()

    def package_files(name: str) -> Path:
        return package

    monkeypatch.setattr(macos_app_refresh.Path, "home", lambda: home)
    monkeypatch.setattr(macos_app_refresh, "files", package_files)
    monkeypatch.setattr(macos_app, "runtime_settings", lambda: (SETTINGS, "arm64"))
    return home


def make_app(home: Path, settings: dict[str, str] | None, script: bool = False) -> Path:
    app = home / "Applications/Free Claude Code.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    (app / "Contents/Resources").mkdir()
    (app / "Contents/MacOS/fcc-desktop").write_bytes(
        b"#!/bin/sh\nexec fcc-desktop\n" if script else b"\xcf\xfa\xed\xfe native"
    )
    marker = "Contents" if script else "Contents/Resources"
    (app / marker / macos_app.OWNER_FILE).write_text(macos_app.BUNDLE_ID + "\n")
    if settings is not None:
        with (app / "Contents/Resources/runtime.plist").open("wb") as stream:
            plistlib.dump(settings, stream)
    return app


def contents(app: Path) -> dict[str, bytes]:
    return {
        path.relative_to(app).as_posix(): path.read_bytes()
        for path in app.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("script", [True, False])
def test_an_app_that_runs_this_installation_is_left_alone(
    home: Path, script: bool
) -> None:
    app = make_app(home, None if script else SETTINGS, script)
    before = contents(app)
    macos_app_refresh.refresh()
    assert contents(app) == before
    assert list(app.parent.iterdir()) == [app]


@pytest.mark.parametrize(
    "change", ["version", "missing", "broken", "truncated", "unmanaged"]
)
def test_an_app_bound_to_another_python_becomes_a_script(
    home: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    settings = {**SETTINGS, "PythonVersion": "3.14.10"}
    app = make_app(home, None if change == "missing" else settings)
    if change == "broken":
        (app / "Contents/Resources/runtime.plist").write_bytes(b"not a plist")
    if change == "truncated":
        (app / "Contents/Resources/runtime.plist").write_bytes(
            b'<?xml version="1.0"?><plist version="1.0"><dict>'
        )
    if change == "unmanaged":

        def unmanaged() -> tuple[dict[str, str], str]:
            raise ValueError("The managed Python shared library is unavailable.")

        monkeypatch.setattr(macos_app, "runtime_settings", unmanaged)

    macos_app_refresh.refresh()

    command = Path(sys.executable).absolute().with_name("fcc-desktop")
    files = contents(app)
    assert set(files) == {
        "Contents/Info.plist",
        "Contents/MacOS/fcc-desktop",
        f"Contents/Resources/{macos_app.OWNER_FILE}",
        "Contents/Resources/AppIcon.icns",
    }
    text = files["Contents/MacOS/fcc-desktop"].decode()
    assert text.startswith("#!/bin/sh\nexec ") and text.endswith(' "$@"\n')
    assert str(command) in text
    info: dict[str, object] = plistlib.loads(files["Contents/Info.plist"])
    assert info["CFBundleIdentifier"] == macos_app.BUNDLE_ID
    assert info["LSUIElement"] and info["LSMultipleInstancesProhibited"]
    assert files["Contents/Resources/AppIcon.icns"] == app_icon_bytes(".icns")
    assert macos_app.is_owned(app)
    assert list(app.parent.iterdir()) == [app]
    assert not (home / "Desktop").exists()
    # A second update has nothing left to do.
    macos_app_refresh.refresh()
    assert contents(app) == files


def test_a_packaged_native_launcher_is_preferred(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_app(home, {**SETTINGS, "PythonVersion": "3.14.10"})
    template = tmp_path / "package/assets/macos/fcc-desktop-arm64"
    template.parent.mkdir(parents=True)
    template.write_bytes(b"native")
    installed: list[bool] = []

    def install(*, desktop_link: bool = True) -> None:
        installed.append(desktop_link)

    monkeypatch.setattr(macos_app, "install", install)
    macos_app_refresh.refresh()
    assert installed == [False]


@pytest.mark.parametrize("owned", [None, False])
def test_only_an_app_of_fcc_is_touched(home: Path, owned: bool | None) -> None:
    app = home / "Applications/Free Claude Code.app"
    if owned is False:
        app.mkdir(parents=True)
        (app / "other").write_text("someone else's")
    with pytest.raises(ValueError, match="No app managed"):
        macos_app_refresh.refresh()
    assert owned is None or contents(app) == {"other": b"someone else's"}


@pytest.mark.parametrize("failure", ["icon", "publish"])
def test_a_failed_rebuild_keeps_the_app(
    home: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    app = make_app(home, {**SETTINGS, "PythonVersion": "3.14.10"})
    before = contents(app)
    if failure == "icon":

        def fail(destination: Path) -> None:
            raise OSError("no icon")

        monkeypatch.setattr(macos_app_refresh, "export_app_icon", fail)
    else:
        rename = Path.rename

        def fail_rename(path: Path, destination: Path) -> Path:
            if destination == app and path.name == app.name:
                raise OSError("publication failed")
            return rename(path, destination)

        monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(OSError):
        macos_app_refresh.refresh()
    assert contents(app) == before
    assert list(app.parent.iterdir()) == [app]


def test_a_failed_restore_keeps_the_previous_app(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = make_app(home, {**SETTINGS, "PythonVersion": "3.14.10"})
    before = contents(app)
    rename = Path.rename

    def fail(path: Path, destination: Path) -> Path:
        if destination == app:
            raise OSError("destination unavailable")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError):
        macos_app_refresh.refresh()
    (backup,) = app.parent.glob(".fcc-app-*/previous.app")
    assert contents(backup) == before


@pytest.mark.skipif(sys.platform == "win32", reason="runs the script")
def test_the_script_starts_the_installed_command(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "venv's 日本語 dir/bin"
    binary.mkdir(parents=True)
    command = binary / "fcc-desktop"
    command.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n', encoding="utf-8")
    command.chmod(0o755)
    monkeypatch.setattr(macos_app_refresh.sys, "executable", str(binary / "python"))
    app = make_app(home, {**SETTINGS, "PythonVersion": "3.14.10"})

    macos_app_refresh.refresh()

    result = subprocess.run(
        [str(app / "Contents/MacOS/fcc-desktop"), "--auto-started", "two words"],
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    assert result.stdout.splitlines() == [str(command), "--auto-started", "two words"]
    assert os.access(app / "Contents/MacOS/fcc-desktop", os.X_OK)

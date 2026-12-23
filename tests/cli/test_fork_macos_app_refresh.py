"""An in-app update keeps the installed macOS application working."""

import os
import platform
import plistlib
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from free_claude_code.cli import macos_app, macos_app_refresh
from free_claude_code.cli.desktop_assets import app_icon_bytes

SERIES = f"{sys.version_info.major}.{sys.version_info.minor}"
LIBRARY = "/managed/libpython.dylib"
OTHER_SERIES = {
    "PythonLibrary": "/managed/another series.dylib",
    "PythonVersion": "3.1.1",
}


def settings(**changes: str) -> dict[str, str]:
    return {
        "PythonExecutable": str(Path(sys.executable).absolute()),
        "PythonLibrary": LIBRARY,
        "PythonVersion": f"{SERIES}.1",
        **changes,
    }


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home whose installed Python library is an older patch release."""

    home = tmp_path / "home's 日本語"
    home.mkdir()
    package = tmp_path / "package"
    package.mkdir()

    def package_files(name: str) -> Path:
        return package

    def library_version(library: Path) -> str | None:
        versions = {
            Path(LIBRARY): f"{SERIES}.1",
            Path(OTHER_SERIES["PythonLibrary"]): OTHER_SERIES["PythonVersion"],
        }
        return versions.get(library)

    monkeypatch.setattr(macos_app_refresh.Path, "home", lambda: home)
    monkeypatch.setattr(macos_app_refresh, "files", package_files)
    monkeypatch.setattr(macos_app_refresh, "_library_version", library_version)
    monkeypatch.setattr(macos_app, "runtime_settings", lambda: (settings(), "arm64"))
    return home


def make_app(
    home: Path,
    runtime: dict[str, str] | list[str] | None = None,
    executable: bytes = b"\xcf\xfa\xed\xfe native",
) -> Path:
    app = home / "Applications/Free Claude Code.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    (app / "Contents/Resources").mkdir()
    _ = (app / "Contents/MacOS/fcc-desktop").write_bytes(executable)
    _ = (app / "Contents/Resources" / macos_app.OWNER_FILE).write_text(
        macos_app.BUNDLE_ID
    )
    if runtime is not None:
        with (app / "Contents/Resources/runtime.plist").open("wb") as stream:
            plistlib.dump(runtime, stream)
    return app


def contents(app: Path) -> dict[str, bytes]:
    return {
        path.relative_to(app).as_posix(): path.read_bytes()
        for path in app.rglob("*")
        if path.is_file()
    }


def assert_kept(app: Path) -> None:
    before = contents(app)
    macos_app_refresh.refresh()
    assert contents(app) == before
    assert list(app.parent.iterdir()) == [app]


def test_a_script_is_kept(home: Path) -> None:
    app = make_app(home, executable=b"#!/bin/sh\nexec fcc-desktop\n")
    # Where the installer of the time put it.
    marker = app / "Contents/Resources" / macos_app.OWNER_FILE
    _ = marker.rename(app / "Contents" / macos_app.OWNER_FILE)
    assert_kept(app)


def test_a_native_app_outlives_a_patch_release_of_python(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a native app is sure to show its menu-bar icon.

    It still starts FCC after an update to another patch release, and a source
    build has no launcher to replace it with.
    """

    newer = settings(PythonVersion=f"{SERIES}.2", PythonLibrary="/managed/new.dylib")
    monkeypatch.setattr(macos_app, "runtime_settings", lambda: (newer, "arm64"))
    assert_kept(make_app(home, settings()))


def test_the_app_of_another_installation_is_kept(home: Path, tmp_path: Path) -> None:
    other = tmp_path / "other venv/bin/python"
    other.parent.mkdir(parents=True)
    _ = other.write_bytes(b"python")
    assert_kept(
        make_app(home, settings(PythonExecutable=str(other), PythonVersion="3.1.1"))
    )


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param(settings(PythonLibrary="/removed.dylib"), id="library removed"),
        pytest.param(settings(PythonVersion=f"{SERIES}.2"), id="library replaced"),
        pytest.param(settings(**OTHER_SERIES), id="another Python 3.x"),
        pytest.param(
            settings(PythonExecutable="/no/such/python"), id="installation removed"
        ),
        pytest.param({}, id="no settings"),
        pytest.param([], id="not settings"),
        pytest.param(b"not a plist", id="broken"),
        pytest.param(b'<?xml version="1.0"?><plist><dict>', id="truncated"),
        pytest.param(None, id="missing"),
    ],
)
def test_an_app_that_cannot_start_fcc_becomes_a_script(
    home: Path, runtime: dict[str, str] | list[str] | bytes | None
) -> None:
    app = make_app(home, None if isinstance(runtime, bytes) else runtime)
    if isinstance(runtime, bytes):
        _ = (app / "Contents/Resources/runtime.plist").write_bytes(runtime)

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
    assert info["LSUIElement"] is True
    assert info["LSMultipleInstancesProhibited"] is True
    assert files["Contents/Resources/AppIcon.icns"] == app_icon_bytes(".icns")
    assert macos_app.is_owned(app)
    assert not (home / "Desktop").exists()
    # A second update has nothing left to do.
    assert_kept(app)


@pytest.mark.parametrize("managed", [True, False])
def test_a_packaged_native_launcher_is_preferred(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, managed: bool
) -> None:
    app = make_app(home, settings(**OTHER_SERIES))
    template = tmp_path / "package/assets/macos/fcc-desktop-arm64"
    template.parent.mkdir(parents=True)
    _ = template.write_bytes(b"native")
    installed: list[bool] = []

    def install(*, desktop_link: bool = True) -> None:
        installed.append(desktop_link)

    def unmanaged() -> tuple[dict[str, str], str]:
        raise ValueError("The managed Python shared library is unavailable.")

    monkeypatch.setattr(macos_app, "install", install)
    if not managed:
        monkeypatch.setattr(macos_app, "runtime_settings", unmanaged)
    macos_app_refresh.refresh()
    assert installed == ([False] if managed else [])
    script = (app / "Contents/MacOS/fcc-desktop").read_bytes().startswith(b"#!")
    assert script == (not managed)


@pytest.mark.parametrize("owned", [None, False])
def test_only_an_app_of_fcc_is_touched(home: Path, owned: bool | None) -> None:
    app = home / "Applications/Free Claude Code.app"
    if owned is False:
        app.mkdir(parents=True)
        _ = (app / "other").write_text("someone else's")
    with pytest.raises(ValueError, match="No app managed"):
        macos_app_refresh.refresh()
    assert owned is None or contents(app) == {"other": b"someone else's"}


@pytest.mark.parametrize("failure", ["icon", "publish"])
def test_a_failed_rebuild_keeps_the_app(
    home: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    app = make_app(home, settings(**OTHER_SERIES))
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
    app = make_app(home, settings(**OTHER_SERIES))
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
    _ = command.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n', encoding="utf-8")
    command.chmod(0o755)
    app = make_app(home, settings(**OTHER_SERIES))
    monkeypatch.setattr(macos_app_refresh.sys, "executable", str(binary / "python"))
    (app / "Contents/Resources/runtime.plist").unlink()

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


def test_a_python_library_is_asked_for_its_version(tmp_path: Path) -> None:
    name: object = sysconfig.get_config_var("LDLIBRARY")
    library = (
        Path(sys.base_prefix) / f"python{SERIES.replace('.', '')}.dll"
        if sys.platform == "win32"
        else Path(sys.base_prefix) / "lib" / str(name)
    )
    assert macos_app_refresh._library_version(tmp_path / "missing.dylib") is None
    broken = tmp_path / "broken.dylib"
    _ = broken.write_bytes(b"not a library")
    assert macos_app_refresh._library_version(broken) is None
    if library.suffix == ".a" or not library.is_file():
        pytest.skip("this Python has no shared library")
    assert macos_app_refresh._library_version(library) == platform.python_version()

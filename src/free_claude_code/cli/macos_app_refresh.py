"""Keep an installed macOS application working after an in-app update.

Releases carry a native launcher that is compiled for one exact Python, and the
menu-bar icon may appear only in an application that has one. This fork updates
itself from its source archive, which has no launcher: the installed application
is kept for as long as it can start FCC. One that cannot becomes a script that
starts ``fcc-desktop``, so that FCC runs until the installer is run again.
"""

import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path
from xml.parsers.expat import ExpatError

from free_claude_code.cli import macos_app
from free_claude_code.cli.desktop_assets import export_app_icon
from free_claude_code.core.json_types import is_wire_dict

_ASK_VERSION = """\
import ctypes, sys
version = ctypes.CDLL(sys.argv[1]).Py_GetVersion
version.restype = ctypes.c_char_p
print(version().split()[0].decode())
"""


def refresh() -> None:
    """Replace the application only if it can no longer start FCC."""

    app = Path.home() / "Applications/Free Claude Code.app"
    if not macos_app.is_owned(app):
        raise ValueError(f"No app managed by Free Claude Code exists at {app}.")
    if _starts(app):
        return
    if _native_launcher_packaged():
        # The Desktop stays as it is: nobody may be there to answer when macOS
        # asks whether a background process may write to it.
        _ = macos_app.install(desktop_link=False)
    else:
        _replace_with_script(app)


def _starts(app: Path) -> bool:
    contents = app / "Contents"
    try:
        if (contents / "MacOS/fcc-desktop").read_bytes().startswith(b"#!"):
            # A script starts whatever is installed; it names no Python.
            return True
        with (contents / "Resources/runtime.plist").open("rb") as stream:
            runtime: object = plistlib.load(stream)
    except OSError, ValueError, ExpatError:
        return False
    if not is_wire_dict(runtime):
        return False
    executable = Path(str(runtime.get("PythonExecutable")))
    library = Path(str(runtime.get("PythonLibrary")))
    version = str(runtime.get("PythonVersion"))
    if executable != Path(sys.executable).absolute():
        # The application of another installation, if there is one.
        return executable.is_file()
    # The launcher stays with the patch release it was built for. That release
    # runs the packages of this installation while both are the same Python 3.x.
    series = f"{sys.version_info.major}.{sys.version_info.minor}."
    return version.startswith(series) and _library_version(library) == version


def _library_version(library: Path) -> str | None:
    """Ask the library itself, as the launcher does before it trusts it."""

    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _ASK_VERSION, str(library)],
            capture_output=True,
            encoding="utf-8",
            timeout=30,
            check=True,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout.strip()


def _native_launcher_packaged() -> bool:
    try:
        _settings, architecture = macos_app.runtime_settings()
    except ValueError:
        return False
    template = files("free_claude_code").joinpath(
        "assets", "macos", f"fcc-desktop-{architecture}"
    )
    return template.is_file()


def _replace_with_script(app: Path) -> None:
    # Like the native installer: complete the new bundle beside the old one.
    command = Path(sys.executable).absolute().with_name("fcc-desktop")
    root = Path(tempfile.mkdtemp(prefix=".fcc-app-", dir=app.parent))
    backup = root / "previous.app"
    try:
        staged = root / app.name
        resources = staged / "Contents/Resources"
        resources.mkdir(parents=True)
        executable = staged / "Contents/MacOS/fcc-desktop"
        executable.parent.mkdir()
        _ = executable.write_text(
            f'#!/bin/sh\nexec {shlex.quote(str(command))} "$@"\n',
            encoding="utf-8",
            newline="\n",
        )
        executable.chmod(0o755)
        export_app_icon(resources / "AppIcon.icns")
        _ = (resources / macos_app.OWNER_FILE).write_text(
            macos_app.BUNDLE_ID + "\n", encoding="utf-8"
        )
        with (staged / "Contents/Info.plist").open("wb") as stream:
            plistlib.dump(
                {
                    "CFBundleDisplayName": "Free Claude Code",
                    "CFBundleExecutable": "fcc-desktop",
                    "CFBundleIdentifier": macos_app.BUNDLE_ID,
                    "CFBundleIconFile": "AppIcon",
                    "CFBundleName": "Free Claude Code",
                    "CFBundlePackageType": "APPL",
                    "LSMultipleInstancesProhibited": True,
                    "LSUIElement": True,
                },
                stream,
            )
        _ = app.rename(backup)
        try:
            _ = staged.rename(app)
        except OSError:
            _ = backup.rename(app)
            raise
    finally:
        if app.exists():
            shutil.rmtree(root)
        else:
            print(
                f"The previous application is preserved at {backup}.", file=sys.stderr
            )

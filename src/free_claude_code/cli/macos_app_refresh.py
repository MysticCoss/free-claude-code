"""Keep an installed macOS application working after an in-app update.

Releases carry a native launcher that is compiled for one exact Python. This fork
updates itself from its source archive, which has none, so an application that
the new Python cannot run becomes a script that starts ``fcc-desktop``. It is the
kind of application the installer made before there was a native launcher.
"""

import plistlib
import shlex
import shutil
import sys
import tempfile
from importlib.resources import files
from pathlib import Path
from xml.parsers.expat import ExpatError

from free_claude_code.cli import macos_app
from free_claude_code.cli.desktop_assets import export_app_icon


def refresh() -> None:
    """Rebuild the application only if this installation could not run it."""

    app = Path.home() / "Applications/Free Claude Code.app"
    if not macos_app.is_owned(app):
        raise ValueError(f"No app managed by Free Claude Code exists at {app}.")
    if _runs_this_installation(app):
        return
    if _native_launcher_packaged():
        # The Desktop stays as it is: nobody may be there to answer when macOS
        # asks whether a background process may write to it.
        macos_app.install(desktop_link=False)
    else:
        _replace_with_script(app)


def _runs_this_installation(app: Path) -> bool:
    contents = app / "Contents"
    executable = contents / "MacOS/fcc-desktop"
    try:
        if executable.read_bytes().startswith(b"#!"):
            # A script starts whatever is installed; it names no Python.
            return True
        with (contents / "Resources/runtime.plist").open("rb") as stream:
            installed: object = plistlib.load(stream)
        settings, _architecture = macos_app.runtime_settings()
    except OSError, ValueError, ExpatError:
        return False
    return installed == settings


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
        executable.write_text(
            f'#!/bin/sh\nexec {shlex.quote(str(command))} "$@"\n',
            encoding="utf-8",
            newline="\n",
        )
        executable.chmod(0o755)
        export_app_icon(resources / "AppIcon.icns")
        (resources / macos_app.OWNER_FILE).write_text(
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
        app.rename(backup)
        try:
            staged.rename(app)
        except OSError:
            backup.rename(app)
            raise
    finally:
        if app.exists():
            shutil.rmtree(root)
        else:
            print(
                f"The previous application is preserved at {backup}.", file=sys.stderr
            )

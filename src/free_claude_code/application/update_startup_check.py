"""Startup check that the update guardian runs before it installs a version.

The guardian runs a copy of this file with the new version's interpreter, in a
throwaway environment that uv builds as it builds the installed one. It imports
what ``fcc-server`` needs to start the server, without starting it, so a
version that cannot start on this machine never replaces one that can. The
test suite runs in CI, not here.

The installed guardian checks later versions too. So this file uses only the
standard library, and a server module that a later version moved makes the
check shallower, never a reason to refuse the update.
"""

import importlib
import sys
from importlib.metadata import distribution

DISTRIBUTION = "free-claude-code"
SERVER_COMMAND = "fcc-server"
# What the server command imports to start the server.
SERVER_MODULES = (
    "free_claude_code.cli.commands",
    "free_claude_code.runtime.bootstrap",
    "free_claude_code.cli.uvicorn_server",
)


def main() -> int:
    """Import the server of the installed distribution; raise when it cannot."""

    installed = distribution(DISTRIBUTION)
    for entry_point in installed.entry_points:
        if (
            entry_point.group == "console_scripts"
            and entry_point.name == SERVER_COMMAND
        ):
            entry_point.load()
    for name in SERVER_MODULES:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:
            if not _moved(error.name, name):
                raise
            print(f"{name}: not in this version")
        else:
            print(f"{name}: imported")
    print(f"{DISTRIBUTION} {installed.version} can start its server")
    return 0


def _moved(missing: str | None, name: str) -> bool:
    """Whether ``name`` itself is gone, rather than something that it needs.

    A whole top-level package is never taken for moved.
    """

    if missing is None or "." not in missing:
        return False
    return name == missing or name.startswith(f"{missing}.")


if __name__ == "__main__":
    sys.exit(main())

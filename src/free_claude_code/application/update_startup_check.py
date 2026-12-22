"""Startup check that the update guardian runs before it installs a version.

The guardian runs a copy of this file with the new version's interpreter, in a
throwaway environment that uv builds as it builds the installed one. It imports
what ``fcc-server`` needs to start the server, without starting it, so a
version that cannot start on this machine never replaces one that can. The
test suite runs in CI, not here.

uv builds that environment with the new version's uv.lock as constraints, and
the guardian hands their file to this check. A lock that is out of date lets in
a distribution that it does not pin, which CI never tested: the check refuses
it.

The installed guardian checks later versions too. So this file uses only the
standard library, and a server module that a later version moved makes the
check shallower, never a reason to refuse the update.
"""

import importlib
import re
import sys
from collections.abc import Sequence
from importlib.metadata import distribution, distributions
from pathlib import Path

DISTRIBUTION = "free-claude-code"
SERVER_COMMAND = "fcc-server"
# What the server command imports to start the server.
SERVER_MODULES = (
    "free_claude_code.cli.commands",
    "free_claude_code.runtime.bootstrap",
    "free_claude_code.cli.uvicorn_server",
)
# A pin in the constraints that uv exports: ``name==version``, maybe a marker.
PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==")
# How the check refuses what the pins lack. The guardians look for it: a
# PyTorch build that brings such distributions gives way to the CPU build.
UNPINNED = "Not pinned by the new version's uv.lock"


def main(arguments: Sequence[str] = ()) -> int:
    """Check the installed distribution; fail or raise when it may not start.

    ``arguments`` may hold the path of the constraints that uv built this
    environment with.
    """

    if len(arguments) > 0:
        unpinned = _unpinned(Path(arguments[0]))
        if len(unpinned) > 0:
            print(
                f"{UNPINNED}, which may be out of date: " + ", ".join(unpinned),
                file=sys.stderr,
            )
            return 1
        print("every distribution here is pinned by uv.lock")
    installed = distribution(DISTRIBUTION)
    for entry_point in installed.entry_points:
        if (
            entry_point.group == "console_scripts"
            and entry_point.name == SERVER_COMMAND
        ):
            entry_point.load()
    for name in SERVER_MODULES:
        try:
            _ = importlib.import_module(name)
        except ModuleNotFoundError as error:
            if not _moved(error.name, name):
                raise
            print(f"{name}: not in this version")
        else:
            print(f"{name}: imported")
    print(f"{DISTRIBUTION} {installed.version} can start its server")
    return 0


def _unpinned(constraints: Path) -> list[str]:
    """This environment's distributions that ``constraints`` does not pin.

    The pins' markers are not read: uv applies them.
    """

    pinned = {_normalized(DISTRIBUTION)}
    for line in constraints.read_text(encoding="utf-8").splitlines():
        found = PIN.match(line)
        if found is not None:
            pinned.add(_normalized(found.group(1)))
    # Only what uv installed here: a PYTHONPATH may add more.
    environment = Path(sys.prefix).resolve()
    return sorted(
        f"{found.name} {found.version}"
        for found in distributions()
        if _normalized(found.name) not in pinned
        and Path(str(found.locate_file(""))).resolve().is_relative_to(environment)
    )


def _normalized(name: str) -> str:
    """A distribution name as PEP 503 compares it."""

    return re.sub(r"[-_.]+", "-", name).lower()


def _moved(missing: str | None, name: str) -> bool:
    """Whether ``name`` itself is gone, rather than something that it needs.

    A whole top-level package is never taken for moved.
    """

    if missing is None or "." not in missing:
        return False
    return name == missing or name.startswith(f"{missing}.")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

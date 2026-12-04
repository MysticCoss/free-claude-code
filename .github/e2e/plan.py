"""Plan the fork's release gate for one pull request into main.

The fork releases by merging into main: every installation updates itself from
main's source archive. So a pull request may be merged only when

* the branch already holds main, so that what is tested is what main becomes;
* a change to what gets installed comes with a version that the updater of the
  installations of today (main's) sees as newer, in the fork's form
  ``<upstream>+fX.Y``;
* installations update themselves to the branch on fresh machines and then
  serve real requests (the scenarios this script picks, run by the workflow).

It checks the first two, waits until GitHub serves the branch's commit to
updaters, and writes the scenarios as a job matrix to ``GITHUB_OUTPUT``.
Standard library only; run it from a full clone of the merge commit.
"""

import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

# The oldest fork release whose in-app update works on every platform. Its
# guardian (f1.x) still runs the new version's tests before it installs, so
# an update from it checks what such installations go through.
LEGACY_REF = "c682e34a91368dda08bb93ce748b65a8d41e6270"
# The version given to an installation of the branch itself, so that it updates
# to the branch with the branch's own guardian.
OLD_VERSION = "6.19.60+f1.0"

# What installations get from the source archive. .gitattributes is there
# because it sets the line endings of the archive's scripts.
RELEASE_FILES = {".gitattributes", ".python-version", "pyproject.toml", "uv.lock"}
RELEASE_DIRS = ("assets/", "scripts/", "src/")
# What the test run of an f1.x guardian loads besides those: pytest loads a
# plugin from e2e/, and the tests import smoke/.
TEST_PATHS = ("e2e/", "smoke/", "tests/")
E2E_PATHS = (".github/e2e/", ".github/workflows/release-gate.yml")
# What runs when an installation updates itself: its guardian, the updater that
# schedules it, the startup check, the version rule, fcc-update and the macOS
# app refresh.
UPDATE_PATHS = (
    "src/free_claude_code/application/update_guardian.ps1",
    "src/free_claude_code/application/update_guardian.sh",
    "src/free_claude_code/application/update_startup_check.py",
    "src/free_claude_code/application/updater.py",
    "src/free_claude_code/cli/macos_app_refresh.py",
    "src/free_claude_code/core/updates.py",
    "src/free_claude_code/updater/",
    "scripts/update/",
)
CLI_PATHS = ("scripts/update/", "src/free_claude_code/updater/")

LINUX = "ubuntu-latest"
MACOS = "macos-latest"
WINDOWS = "windows-latest"


class PolicyError(Exception):
    """A rule of the release gate that the pull request breaks."""


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def is_ancestor(older: str, newer: str) -> bool:
    command = ["git", "merge-base", "--is-ancestor", older, newer]
    return subprocess.run(command, check=False).returncode == 0


def project_of(ref: str) -> dict[str, object]:
    data = tomllib.loads(git("show", f"{ref}:pyproject.toml"))
    project = data.get("project")
    if not isinstance(project, dict):
        raise PolicyError(f"pyproject.toml of {ref[:8]} has no [project] table.")
    return {str(key): value for key, value in project.items()}


def version_of(ref: str) -> str:
    version = project_of(ref).get("version")
    if not isinstance(version, str):
        raise PolicyError(f"pyproject.toml of {ref[:8]} has no static version.")
    return version


def python_of(ref: str) -> str:
    pin = project_of(ref).get("requires-python")
    if not isinstance(pin, str) or not pin.startswith("=="):
        raise PolicyError(f"pyproject.toml of {ref[:8]} pins no exact Python.")
    return pin.removeprefix("==").strip()


class VersionRule:
    """The version comparison of the updater in one commit."""

    def __init__(self, module: ModuleType) -> None:
        self._newer = module.is_newer_version
        self._fork = module.fork_revision_tuple

    def is_newer(self, candidate: str, current: str) -> bool:
        return bool(self._newer(candidate, current))

    def has_fork_label(self, version: str) -> bool:
        return bool(self._fork(version))


def version_rule(ref: str, workspace: Path) -> VersionRule:
    """Load ``core/updates.py`` of one commit without the rest of FCC."""

    name = f"fcc_core_{ref[:12]}"
    package = workspace / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    core = "src/free_claude_code/core/"
    for path in git("ls-tree", "--name-only", ref, core).split():
        if path.endswith(".py") and not path.endswith("/__init__.py"):
            target = package / Path(path).name
            target.write_text(git("show", f"{ref}:{path}"), encoding="utf-8")
    sys.path.insert(0, str(workspace))
    try:
        return VersionRule(importlib.import_module(f"{name}.updates"))
    finally:
        sys.path.remove(str(workspace))


def changed_paths(base: str, head: str) -> list[str]:
    return [
        path for path in git("diff", "--name-only", base, head).splitlines() if path
    ]


def touches(paths: list[str], prefixes: tuple[str, ...]) -> bool:
    return any(path.startswith(prefixes) or path in prefixes for path in paths)


def installed(paths: list[str]) -> list[str]:
    """The changed paths that installations get from the source archive."""

    return sorted(
        path for path in paths if path in RELEASE_FILES or path.startswith(RELEASE_DIRS)
    )


class Scenarios(NamedTuple):
    """The groups of end-to-end scenarios that a change can break."""

    # main updates to the branch on Linux, macOS, the macOS app and Windows.
    base: bool
    # The oldest fork release updates to the branch and runs its tests first.
    legacy: bool
    # The branch updates itself with its own guardian.
    own: bool
    # fcc-update updates an installation to the branch.
    cli: bool


def scenarios_for(paths: list[str]) -> Scenarios:
    e2e = touches(paths, E2E_PATHS)
    base = bool(installed(paths)) or e2e
    return Scenarios(
        base=base,
        legacy=base or touches(paths, TEST_PATHS),
        own=e2e or touches(paths, UPDATE_PATHS),
        cli=e2e or touches(paths, CLI_PATHS),
    )


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "fcc-release-gate"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def served_version(repo: str, branch: str) -> str:
    url = f"https://raw.githubusercontent.com/{repo}/{branch}/pyproject.toml"
    try:
        project = tomllib.loads(fetch(url).decode("utf-8")).get("project", {})
    except (OSError, ValueError) as error:
        return f"unreadable ({error})"
    version = project.get("version") if isinstance(project, dict) else None
    return version if isinstance(version, str) else "missing"


def served_commit(repo: str, branch: str) -> str:
    url = f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"
    try:
        archive = zipfile.ZipFile(io.BytesIO(fetch(url)))
    except (OSError, zipfile.BadZipFile) as error:
        return f"unreadable ({error})"
    # git archive stores the commit as the comment of a zip file.
    return archive.comment.decode("ascii", "replace").strip()


def wait_until_served(repo: str, branch: str, version: str, commit: str) -> None:
    """Updaters read the branch from GitHub's caches, which lag behind a push."""

    deadline = time.monotonic() + 10 * 60
    while True:
        seen_version = served_version(repo, branch)
        seen_commit = served_commit(repo, branch) if seen_version == version else ""
        if seen_commit == commit:
            print(f"GitHub serves {branch} at {commit[:8]} as {version}.")
            return
        if time.monotonic() > deadline:
            raise PolicyError(
                f"After 10 minutes GitHub still serves {repo} {branch} as "
                f"{seen_version} at {seen_commit or '?'}, not {version} at "
                f"{commit[:8]}. A newer push replaces this run."
            )
        time.sleep(15)


def job(
    name: str, runner: str, script: str, scenario: str, published: dict[str, str]
) -> dict[str, str]:
    entry = {
        "name": name,
        "runner": runner,
        "script": script,
        "scenario": scenario,
        "published_ref": "",
        "published_version": "",
        "published_as": "",
        "published_python": "",
    }
    entry.update(published)
    return entry


def plan(environ: dict[str, str], write: Callable[[str, str], None]) -> None:
    base = environ["BASE_SHA"]
    head = environ["HEAD_SHA"]
    head_repo = environ["HEAD_REPO"]
    head_ref = environ["HEAD_REF"]

    if not is_ancestor(base, head):
        raise PolicyError(
            f"The branch does not hold main's {base[:8]}. Merge main into it: "
            "the end-to-end test installs exactly the branch, and main must "
            "become exactly what was tested."
        )
    paths = changed_paths(base, head)
    release = installed(paths)
    base_version = version_of(base)
    head_version = version_of(head)
    workspace = Path(tempfile.mkdtemp(prefix="fcc-release-gate-"))
    try:
        rule = version_rule(base, workspace)
        legacy_rule = version_rule(LEGACY_REF, workspace)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    newer = rule.is_newer(head_version, base_version)
    print(
        f"main {base[:8]} is {base_version}; the branch {head[:8]} is {head_version}."
    )
    print(f"{len(paths)} files changed, {len(release)} of them installed.")

    if release:
        if not rule.has_fork_label(head_version):
            raise PolicyError(
                f"{head_version} has no fork revision. Fork versions are "
                "<upstream>+fX.Y: +f1.0 after an upstream merge, otherwise "
                "main's revision raised."
            )
        if not newer:
            raise PolicyError(
                f"The branch changes what gets installed ({release[0]} and "
                f"{len(release) - 1} more) but {head_version} is not newer than "
                f"main's {base_version} for main's updater, so no installation "
                "would be offered it. Raise the fork revision."
            )

    needed = scenarios_for(paths)
    published = {
        "published_ref": base,
        "published_version": base_version if newer else OLD_VERSION,
        "published_as": "" if newer else OLD_VERSION,
        "published_python": python_of(base),
    }
    legacy_version = version_of(LEGACY_REF)
    legacy = {
        "published_ref": LEGACY_REF,
        "published_version": legacy_version,
        "published_as": "",
        "published_python": python_of(LEGACY_REF),
    }
    jobs: list[dict[str, str]] = []
    if needed.base:
        jobs += [
            job("Linux, main updates", LINUX, "posix.sh", "published", published),
            job("macOS, main updates", MACOS, "posix.sh", "published", published),
            job("macOS app, main updates", MACOS, "app.sh", "app-published", published),
            job("Windows, main updates", WINDOWS, "run.ps1", "published", published),
        ]
    if needed.legacy and legacy_rule.is_newer(head_version, legacy_version):
        name = f"Linux, {legacy_version} updates"
        jobs.append(job(name, LINUX, "posix.sh", "published", legacy))
    if needed.own:
        jobs += [
            job("Linux, branch updates itself", LINUX, "posix.sh", "auto", {}),
            job(
                "macOS Desktop, branch updates itself",
                MACOS,
                "posix.sh",
                "desktop-auto",
                {},
            ),
            job("macOS app, branch updates itself", MACOS, "app.sh", "app-self", {}),
            job("Windows, branch updates itself", WINDOWS, "run.ps1", "auto", {}),
        ]
    if needed.cli:
        jobs += [
            job("Linux, fcc-update", LINUX, "posix.sh", "cli", {}),
            job("Windows, fcc-update", WINDOWS, "run.ps1", "cli", {}),
        ]

    if jobs:
        wait_until_served(head_repo, head_ref, head_version, head)
    write("run", "true" if jobs else "false")
    write("matrix", json.dumps(jobs, separators=(",", ":")))
    write("target", head_version)
    write("python", python_of(head))

    summary = [
        "## Release gate",
        "",
        f"- main `{base[:8]}`: `{base_version}`; branch `{head[:8]}`: `{head_version}`",
        f"- files changed: {len(paths)}, installed: {len(release)}",
        f"- end-to-end scenarios: {len(jobs)}",
        *(f"  - {entry['name']}" for entry in jobs),
    ]
    write("summary", "\n".join(summary))


def main() -> int:
    outputs: list[str] = []

    def write(key: str, value: str) -> None:
        if key == "summary":
            print(value)
            path = os.environ.get("GITHUB_STEP_SUMMARY")
            if path:
                with Path(path).open("a", encoding="utf-8") as stream:
                    stream.write(value + "\n")
            return
        outputs.append(f"{key}={value}\n")

    try:
        plan(dict(os.environ), write)
    except PolicyError as error:
        print(f"::error title=Release gate::{error}")
        return 1
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        stream.writelines(outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

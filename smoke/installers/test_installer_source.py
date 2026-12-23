"""Exercise the branch the installers read, over HTTP, without installing anything.

Each installer runs from its real source with GitHub's URLs pointed at a local
server and stops at its host-mutation boundary, right after the toolchain loader.
"""

import contextlib
import http.server
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Protocol, override

import pytest

from free_claude_code.core.updates import (
    validate_update_branch,
    validate_update_repo,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = "https://raw.githubusercontent.com/"
GITHUB = "https://github.com/"
DEFAULT_REPO = "MysticCoss/free-claude-code"
DEFAULT_BRANCH = "main"
DEFAULT_METADATA = f"/raw/{DEFAULT_REPO}/{DEFAULT_BRANCH}/pyproject.toml"
METADATA = (
    '[project]\nname = "free-claude-code"\nversion = "6.19.71+f1.1"\n'
    'requires-python = "==3.15.2"\n[tool.uv]\nrequired-version = ">=0.14.2"\n'
)
SOURCE_VARIABLES = ("FCC_INSTALL_VERSION", "FCC_UPDATE_REPO", "FCC_UPDATE_BRANCH")


@contextlib.contextmanager
def branch_server(
    metadata: str = METADATA, status: int = 200
) -> Generator[tuple[str, list[str]]]:
    requests: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            payload = metadata.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            _ = self.wfile.write(payload)

        @override
        def log_message(self, format: object, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class _RunInstaller(Protocol):
    def __call__(
        self,
        url: str,
        *args: str,
        environment: dict[str, str] | None = None,
        piped: bool = False,
    ) -> subprocess.CompletedProcess[str]: ...


type InstallerEntry = tuple[bool, Path, _RunInstaller]


@pytest.fixture(params=["sh", "powershell", "pwsh"])
def installer_entry(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    powershell_module_paths: dict[str, str],
) -> InstallerEntry:
    shell_name: object = getattr(request, "param", None)
    assert isinstance(shell_name, str)
    windows = shell_name != "sh"
    if windows != (os.name == "nt"):
        pytest.skip("installer_entry is tested on its native platform")
    shell_path = shutil.which(shell_name)
    if shell_path is None:
        pytest.skip(f"{shell_name} is unavailable")
    shell: str = shell_path
    suffix = "ps1" if windows else "sh"
    source = (ROOT / f"scripts/install.{suffix}").read_text(encoding="utf-8")
    # Stop at the host-mutation boundary, after the real toolchain loader.
    if windows:
        boundary = "\nInitialize-InstallLog\n"
        stop = '\nWrite-Output "toolchain:$PythonRequest|$MinUvVersion|$FccBranchVersion|$FccRepo|$FccBranch"\nreturn\n'
    else:
        boundary = "\ninitialize_install_log\n"
        stop = '\nprintf "toolchain:%s|%s|%s|%s|%s\\n" "$PYTHON_VERSION" "$MIN_UV_VERSION" "$fcc_branch_version" "$fcc_repo" "$fcc_branch"\nexit 0\n'
    assert source.count(boundary) == 1
    source = source.replace(boundary, stop)
    script = tmp_path / f"install.{suffix}"
    # The host's own source settings must not leak into a scenario.
    env = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in SOURCE_VARIABLES
    } | {"HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    if windows:
        env["PSModulePath"] = powershell_module_paths[shell]
        env["LOCALAPPDATA"] = str(tmp_path / "local")
        env["APPDATA"] = str(tmp_path / "roaming")

    def run(
        url: str,
        *args: str,
        environment: dict[str, str] | None = None,
        piped: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        text = source.replace(RAW, f"{url}/raw/").replace(GITHUB, f"{url}/repo/")
        _ = script.write_text(text, encoding="utf-8")
        stdin = ""
        if windows and piped:
            # As `& ([scriptblock]::Create((irm ...)))` runs it: no script file.
            command = [
                shell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                "& ([scriptblock]::Create([IO.File]::ReadAllText($env:FCC_TEST_INSTALLER))) "
                + " ".join(args),
            ]
        elif windows:
            command = [
                shell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                *args,
            ]
        elif piped:
            # As `curl ... | sh -s --` runs it.
            command = [shell, "-s", "--", *args]
            stdin = text
        else:
            command = [shell, str(script), *args]
        return subprocess.run(
            command,
            env=env
            | {"FCC_TEST_INSTALLER": str(script)}
            | (environment if environment is not None else {}),
            input=stdin,
            capture_output=True,
            text=True,
            timeout=60,
        )

    return windows, script, run


def _toolchain(windows: bool, repo: str, branch: str) -> str:
    python = "cpython-3.15.2-windows-x86_64-none" if windows else "3.15.2"
    return f"toolchain:{python}|0.14.2|6.19.71+f1.1|{repo}|{branch}\n"


def _retry_line(output: str) -> str:
    assert "Retry: " in output, output
    return output.split("Retry: ", 1)[1].splitlines()[0]


def test_installer_reads_the_toolchain_of_this_fork_by_default(
    installer_entry: InstallerEntry,
) -> None:
    windows, _, run = installer_entry
    with branch_server() as (url, requests):
        result = run(url)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(_toolchain(windows, DEFAULT_REPO, DEFAULT_BRANCH)) == 1
    assert requests == [DEFAULT_METADATA]
    assert "Installation plan:" not in result.stdout
    assert "Installer log:" not in result.stdout


@pytest.mark.parametrize(
    ("repo", "branch"),
    [
        ("someone/fcc-fork", "feature/pinned-install"),
        ("  someone/fcc-fork  ", " release.v2 "),
        ("", ""),
        ("   ", "main"),
    ],
)
def test_installer_reads_the_branch_that_fcc_update_reads(
    installer_entry: InstallerEntry, repo: str, branch: str
) -> None:
    windows, _, run = installer_entry
    # fcc-update's own reading of the same values; empty means its default.
    expected_repo = validate_update_repo(repo) if repo.strip() != "" else DEFAULT_REPO
    expected_branch = (
        validate_update_branch(branch) if branch.strip() != "" else DEFAULT_BRANCH
    )
    with branch_server() as (url, requests):
        result = run(
            url, environment={"FCC_UPDATE_REPO": repo, "FCC_UPDATE_BRANCH": branch}
        )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(_toolchain(windows, expected_repo, expected_branch)) == 1
    assert requests == [f"/raw/{expected_repo}/{expected_branch}/pyproject.toml"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FCC_UPDATE_REPO", "owner"),
        ("FCC_UPDATE_REPO", "owner/repo/extra"),
        ("FCC_UPDATE_REPO", "-owner/repo"),
        ("FCC_UPDATE_REPO", "owner/repo."),
        ("FCC_UPDATE_REPO", "../repo"),
        ("FCC_UPDATE_REPO", "own er/repo"),
        ("FCC_UPDATE_BRANCH", "feature/../main"),
        ("FCC_UPDATE_BRANCH", "/main"),
        ("FCC_UPDATE_BRANCH", "main/"),
        ("FCC_UPDATE_BRANCH", "feature//main"),
        ("FCC_UPDATE_BRANCH", "main?ref=1"),
        ("FCC_UPDATE_BRANCH", "main#top"),
        ("FCC_UPDATE_BRANCH", "ma in"),
        ("FCC_INSTALL_VERSION", "2.0.0"),
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_installer_rejects_a_source_before_any_download(
    installer_entry: InstallerEntry, name: str, value: str, dry_run: bool
) -> None:
    windows, _, run = installer_entry
    # fcc-update refuses the same values.
    if name == "FCC_UPDATE_REPO":
        with pytest.raises(ValueError):
            _ = validate_update_repo(value)
    elif name == "FCC_UPDATE_BRANCH":
        with pytest.raises(ValueError):
            _ = validate_update_branch(value)
    args = (["-DryRun"] if windows else ["--dry-run"]) if dry_run else []
    with branch_server() as (url, requests):
        result = run(url, *args, environment={name: value})
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert requests == []
    assert name in output
    assert "toolchain:" not in result.stdout


def test_dry_run_downloads_nothing(installer_entry: InstallerEntry) -> None:
    windows, _, run = installer_entry
    with branch_server() as (url, requests):
        result = run(url, "-DryRun" if windows else "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        f"toolchain:<branch-python>|<branch-uv-minimum>||{DEFAULT_REPO}|{DEFAULT_BRANCH}\n"
        in result.stdout
    )
    assert requests == []


@pytest.mark.parametrize(
    ("metadata", "status"),
    [
        (METADATA, 503),
        ("", 200),
        ('[project]\nrequires-python = "==3.15"\n', 200),
    ],
)
def test_unreadable_toolchain_names_the_branch_and_its_retry(
    installer_entry: InstallerEntry, metadata: str, status: int
) -> None:
    windows, _, run = installer_entry
    source = {"FCC_UPDATE_REPO": "someone/fcc-fork", "FCC_UPDATE_BRANCH": "dev"}
    option = "-VoiceLocal" if windows else "--voice-local"
    with branch_server(metadata, status) as (url, requests):
        result = run(url, option, environment=source, piped=True)
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert requests == ["/raw/someone/fcc-fork/dev/pyproject.toml"]
    assert "someone/fcc-fork@dev" in output
    assert "toolchain:" not in result.stdout
    if windows:
        expected = (
            "$env:FCC_UPDATE_REPO = 'someone/fcc-fork'; "
            "$env:FCC_UPDATE_BRANCH = 'dev'; & ([scriptblock]::Create((irm "
            f"'{url}/raw/someone/fcc-fork/dev/scripts/install.ps1'))) -VoiceLocal"
        )
    else:
        expected = (
            f"curl -fsSL '{url}/raw/someone/fcc-fork/dev/scripts/install.sh' "
            "| FCC_UPDATE_REPO='someone/fcc-fork' FCC_UPDATE_BRANCH='dev' "
            "sh -s -- --voice-local"
        )
    assert _retry_line(output) == expected


def test_a_saved_installer_retries_itself(installer_entry: InstallerEntry) -> None:
    windows, script, run = installer_entry
    with branch_server(status=503) as (url, requests):
        result = run(url)
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert requests == [DEFAULT_METADATA]
    assert f"{DEFAULT_REPO}@{DEFAULT_BRANCH}" in output
    path = str(script)
    if windows:
        # Format-Argument quotes only what needs quoting.
        if re.fullmatch(r"[A-Za-z0-9_./:@%+=,\[\]\\-]+", path) is None:
            path = "'" + path.replace("'", "''") + "'"
        expected = f"& {path}"
    else:
        expected = "sh '" + path.replace("'", "'\\''") + "'"
    assert _retry_line(output).rstrip() == expected

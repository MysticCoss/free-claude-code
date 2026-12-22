"""Pure helpers for the in-app update flow (versions, GitHub URLs, uv receipts).

Kept SDK-free and I/O-free per architecture rules: providers alone talk to
the network; this module only computes values and validates config strings.
"""

import re
import tomllib

from .json_types import is_wire_dict, is_wire_list
from .version import UNKNOWN_VERSION

# GitHub repository slugs allow alphanumerics plus . _ - and may not start
# or end with a separator, so reject ".." traversal implicitly.
_REPO_SEGMENT_PATTERN = re.compile(r"^(?![-.])[A-Za-z0-9._-]+(?<![-.])$")
# Git branch names allow alphanumerics plus . _ - / and may not contain "..".
_BRANCH_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
# Fork revision local label: ``+f1.0`` in ``6.16.3+f1.0``.
_FORK_LABEL_PATTERN = re.compile(r"f(\d+(?:\.\d+)*)")
# Exact interpreter pin: ``requires-python = "==3.14.7"``.
_EXACT_PYTHON_PATTERN = re.compile(r"==\s*(\d+\.\d+\.\d+)")
# An extra's name in a uv tool receipt (``voice-local``), safe in a package spec.
_EXTRA_NAME_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
# The local label of a PyTorch build from a PyTorch index, which names uv's
# ``--torch-backend`` for it: ``+cpu``, ``+cu130``, ``+rocm6.3``, ``+xpu``.
_TORCH_BACKEND_PATTERN = re.compile(r"cpu|cu\d+|rocm\d+(?:\.\d+)*|xpu")


def update_capable(version: str) -> bool:
    """Return whether in-app updates can run for an installed version.

    Source checkouts report ``0+unknown``; installing over them in-place
    would fight the editable tree, so in-app updates are disabled there.
    """

    return version != UNKNOWN_VERSION


def version_tuple(version: str) -> tuple[int, ...] | None:
    """Return the numeric release segments of a version, or None if invalid.

    Local labels (``+cu130``, ``+f1.0``) and prerelease suffixes are ignored;
    a plain ``5.22.4`` and a ``5.22.4`` with build metadata compare equal.
    """

    stripped = version.strip().split("+", 1)[0]
    match = re.match(r"^(\d+(?:\.\d+)*)", stripped)
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def fork_revision_tuple(version: str) -> tuple[int, ...]:
    """Return the fork revision from a ``<upstream>+f<major>.<minor>`` version.

    Versions without a fork label (plain upstream releases, other local
    labels) return ``()``, which sorts below every fork revision.
    """

    _, separator, local = version.strip().partition("+")
    if separator == "":
        return ()
    match = _FORK_LABEL_PATTERN.fullmatch(local)
    if match is None:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def _padded(parts: tuple[int, ...], width: int) -> tuple[int, ...]:
    return parts + (0,) * (width - len(parts))


def is_newer_version(candidate: str, current: str) -> bool:
    """Return True when ``candidate`` is a strictly newer release of ``current``.

    The upstream release segments decide first; on a tie the fork revision
    (``+f<major>.<minor>``) decides.
    """

    candidate_parts = version_tuple(candidate)
    current_parts = version_tuple(current)
    if candidate_parts is None or current_parts is None:
        return False
    width = max(len(candidate_parts), len(current_parts))
    padded_candidate = _padded(candidate_parts, width)
    padded_current = _padded(current_parts, width)
    if padded_candidate != padded_current:
        return padded_candidate > padded_current
    candidate_fork = fork_revision_tuple(candidate)
    current_fork = fork_revision_tuple(current)
    if len(candidate_fork) == 0 or len(current_fork) == 0:
        return len(candidate_fork) > 0 and len(current_fork) == 0
    fork_width = max(len(candidate_fork), len(current_fork))
    return _padded(candidate_fork, fork_width) > _padded(current_fork, fork_width)


def parse_pyproject_version(text: str) -> str | None:
    """Return ``[project].version`` from pyproject.toml text, if parseable."""

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    project: object = data.get("project")
    if not is_wire_dict(project):
        return None
    version = project.get("version")
    return version if isinstance(version, str) else None


def parse_pyproject_python(text: str) -> str | None:
    """Return the exact ``X.Y.Z`` from a ``requires-python = "==X.Y.Z"`` pin."""

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    project: object = data.get("project")
    if not is_wire_dict(project):
        return None
    requirement = project.get("requires-python")
    if not isinstance(requirement, str):
        return None
    match = _EXACT_PYTHON_PATTERN.fullmatch(requirement.strip())
    return match.group(1) if match is not None else None


def parse_receipt_extras(text: str, package: str) -> tuple[str, ...]:
    """Return the extras that a uv tool receipt installed ``package`` with.

    uv reinstalls a tool with only the extras that its command names, so an
    update names these again. Names unsafe in a package spec are left out.
    """

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return ()
    tool: object = data.get("tool")
    if not is_wire_dict(tool):
        return ()
    requirements = tool.get("requirements")
    if not is_wire_list(requirements):
        return ()
    wanted = _distribution_name(package)
    for requirement in requirements:
        if not is_wire_dict(requirement):
            continue
        name = requirement.get("name")
        if not isinstance(name, str) or _distribution_name(name) != wanted:
            continue
        extras = requirement.get("extras")
        if not is_wire_list(extras):
            return ()
        return tuple(
            sorted(
                {
                    extra
                    for extra in extras
                    if isinstance(extra, str)
                    and _EXTRA_NAME_PATTERN.fullmatch(extra) is not None
                }
            )
        )
    return ()


def torch_backend(version: str) -> str | None:
    """Return uv's ``--torch-backend`` for an installed PyTorch version.

    A build from a PyTorch index carries its backend as its local label
    (``2.14.1+cu130``); one from PyPI carries none.
    """

    _, separator, label = version.strip().partition("+")
    if separator != "" and _TORCH_BACKEND_PATTERN.fullmatch(label) is not None:
        return label
    return None


def _distribution_name(name: str) -> str:
    """Return a distribution name in its PEP 503 form, for comparison."""

    return re.sub(r"[-_.]+", "-", name).lower()


def validate_update_repo(value: str) -> str:
    """Return a normalized ``owner/repo`` value or raise ValueError."""

    owner, separator, repository = value.strip().partition("/")
    if (
        separator == ""
        or _REPO_SEGMENT_PATTERN.fullmatch(owner) is None
        or _REPO_SEGMENT_PATTERN.fullmatch(repository) is None
    ):
        raise ValueError(
            "FCC_UPDATE_REPO must be a GitHub 'owner/repo' slug "
            f"(letters, digits, '.', '_', '-'), got {value!r}"
        )
    return f"{owner}/{repository}"


def validate_update_branch(value: str) -> str:
    """Return a normalized branch name or raise ValueError."""

    branch = value.strip()
    segments = branch.split("/")
    if (
        branch == ""
        or ".." in branch
        or not all(_BRANCH_SEGMENT_PATTERN.fullmatch(segment) for segment in segments)
    ):
        raise ValueError(
            "FCC_UPDATE_BRANCH must be a git branch name made of "
            f"letters, digits, '.', '_', '-' or '/', got {value!r}"
        )
    return branch


def build_archive_url(repo: str, branch: str) -> str:
    """Return the GitHub codeload-style zip URL for one branch."""

    return f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"


def raw_pyproject_url(repo: str, branch: str) -> str:
    """Return the raw.githubusercontent URL for one branch's pyproject.toml."""

    return f"https://raw.githubusercontent.com/{repo}/{branch}/pyproject.toml"

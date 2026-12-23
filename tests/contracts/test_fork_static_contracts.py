"""Fork contracts that live in files upstream also edits.

Each test pins one fork change inside an upstream-owned file (pyproject,
installers, workflows, the Admin manifest and assets, the provider catalog),
where taking upstream's side of a merge would drop it without a conflict
marker or a failing behaviour test. Reads files only: no Git, no network, so
it also runs from a source archive.
"""

import tomllib
from collections.abc import Mapping
from pathlib import Path

import pytest

from free_claude_code.cli.launchers.muse import SPEC as MUSE_SPEC
from free_claude_code.config.admin.manifest import FIELD_BY_KEY, SECTIONS
from free_claude_code.config.provider_catalog import (
    OPENCODE_GO_DEFAULT_BASE,
    OPENCODE_ZEN_DEFAULT_BASE,
)
from free_claude_code.core.json_types import is_wire_dict, is_wire_list, json_text
from free_claude_code.core.updates import fork_revision_tuple

ROOT = Path(__file__).resolve().parents[2]
FORK_REPO = "MysticCoss/free-claude-code"


def _text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _table(value: object) -> Mapping[object, object]:
    assert is_wire_dict(value)
    return value


def _pyproject() -> Mapping[object, object]:
    return _table(tomllib.loads(_text("pyproject.toml")))


def test_version_is_a_static_fork_label() -> None:
    # The in-app updater reads [project].version from the branch archive,
    # which has no .git: upstream's dynamic hatch-vcs version cannot work.
    data = _pyproject()
    project = _table(data["project"])
    dynamic = project.get("dynamic", [])
    assert is_wire_list(dynamic)
    assert "version" not in dynamic
    assert fork_revision_tuple(json_text(project["version"])) != ()
    requires = _table(data["build-system"])["requires"]
    assert is_wire_list(requires)
    assert not any("hatch-vcs" in str(requirement) for requirement in requires)
    hatch = _table(_table(data.get("tool", {})).get("hatch", {}))
    assert "version" not in hatch


def test_update_check_entry_point_is_registered() -> None:
    scripts = _table(_table(_pyproject()["project"])["scripts"])
    assert scripts["_fcc-update-check"] == "free_claude_code.updater.check:main"


@pytest.mark.parametrize(
    ("path", "default_repo"),
    [
        ("scripts/install.sh", f'FCC_DEFAULT_REPO="{FORK_REPO}"'),
        ("scripts/install.ps1", f'$FccDefaultRepo = "{FORK_REPO}"'),
    ],
)
def test_installers_install_from_the_fork(path: str, default_repo: str) -> None:
    text = _text(path)
    assert default_repo in text
    assert "raw.githubusercontent.com/Alishahryar1" not in text
    assert "FCC_INSTALL_VERSION is not supported" in text


@pytest.mark.parametrize(
    ("path", "condition"),
    [
        (
            ".github/workflows/version-policy.yml",
            "if: github.repository == 'Alishahryar1/free-claude-code'",
        ),
        (
            ".github/workflows/post-merge.yml",
            "github.repository == 'Alishahryar1/free-claude-code'",
        ),
    ],
)
def test_upstream_only_jobs_stay_off_in_the_fork(path: str, condition: str) -> None:
    # Upstream's PyPI publish and its version policy must never run here;
    # the fork releases through main and its own Release gate.
    assert condition in _text(path)


def test_admin_has_the_update_section_and_fields() -> None:
    assert "updates" in {section.section_id for section in SECTIONS}
    for key in (
        "FCC_UPDATE_REPO",
        "FCC_UPDATE_BRANCH",
        "FCC_UPDATE_AUTO",
        "FCC_UPDATE_POLL_HOURS",
    ):
        assert FIELD_BY_KEY[key].section_id == "updates", key


def test_admin_has_the_compaction_and_1m_model_fields() -> None:
    compact = FIELD_BY_KEY["MODEL_COMPACT"]
    assert (compact.section_id, compact.field_type) == ("models", "optional_model")
    assert FIELD_BY_KEY["FCC_1M_MODELS"].section_id == "models"


def test_admin_assets_keep_the_update_panel_and_key_failover_text() -> None:
    html = _text("src/free_claude_code/api/admin_static/index.html")
    script = _text("src/free_claude_code/api/admin_static/admin.js")
    assert 'id="view-updates"' in html
    assert "updateApplyButton" in html
    assert "/admin/api/update/apply" in script
    assert "passes the request to the next key" in script


def test_opencode_uses_the_console_inference_gateways() -> None:
    assert OPENCODE_ZEN_DEFAULT_BASE == "https://opencode.ai/inference/openai/v1"
    assert OPENCODE_GO_DEFAULT_BASE == "https://opencode.ai/inference/go/openai/v1"


def test_muse_install_hint_points_at_the_fork() -> None:
    assert FORK_REPO in MUSE_SPEC.install_hint


@pytest.mark.parametrize(
    "path",
    [
        "src/free_claude_code/providers/custom.py",
        "src/free_claude_code/providers/github_copilot/provider.py",
        "src/free_claude_code/providers/openai_api/provider.py",
        "src/free_claude_code/providers/openai_codex/provider.py",
    ],
)
def test_providers_pass_the_verbose_forensics_flag_to_their_transport(
    path: str,
) -> None:
    # One line per upstream provider file; the transports' own tests cover
    # what the flag does (tests/providers/test_openai_responses_transport.py).
    assert "log_api_error_tracebacks=config.log_api_error_tracebacks" in _text(path)

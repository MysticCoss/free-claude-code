"""The fork's release gate: the end-to-end updates a pull request must pass.

The fork releases by merging into main, so its Release gate check stands for
"installations update to this branch and keep working". These tests pin which
scenarios each kind of change runs, and that the check needs all of them.
"""

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, cast

import pytest
import yaml

from free_claude_code.core.json_types import is_wire_dict, is_wire_list, json_text

ROOT = Path(__file__).resolve().parents[2]


class Plan(Protocol):
    """The parts of .github/e2e/plan.py that decide what the gate runs."""

    def installed(self, paths: list[str]) -> list[str]: ...

    def scenarios_for(self, paths: list[str]) -> tuple[bool, bool, bool, bool]: ...


def load_plan() -> Plan:
    # .github/e2e is no package: the workflow runs plan.py as a script.
    path = ROOT / ".github/e2e/plan.py"
    spec = importlib.util.spec_from_file_location("release_gate_plan", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(Plan, module)


PLAN = load_plan()


@pytest.mark.parametrize(
    ("paths", "base", "legacy", "own", "cli"),
    [
        pytest.param(
            ["src/free_claude_code/api/app.py", "pyproject.toml", "uv.lock"],
            True,
            True,
            False,
            False,
            id="upstream-merge",
        ),
        pytest.param(["assets/icon.png"], True, True, False, False, id="assets"),
        pytest.param(
            [".gitattributes"], True, True, False, False, id="archive-line-endings"
        ),
        pytest.param(
            ["src/free_claude_code/application/update_guardian.ps1"],
            True,
            True,
            True,
            False,
            id="guardian",
        ),
        pytest.param(
            ["src/free_claude_code/core/updates.py"],
            True,
            True,
            True,
            False,
            id="version-rule",
        ),
        pytest.param(
            ["scripts/update/fcc-update.cmd"], True, True, True, True, id="fcc-update"
        ),
        pytest.param(
            ["src/free_claude_code/updater/__init__.py"],
            True,
            True,
            True,
            True,
            id="updater-package",
        ),
        pytest.param(
            ["tests/scripts/test_release_workflow.py"],
            False,
            True,
            False,
            False,
            id="tests",
        ),
        pytest.param(
            ["e2e/thread_diagnostics.py"], False, True, False, False, id="pytest-plugin"
        ),
        pytest.param(
            ["smoke/lib/config.py"], False, True, False, False, id="smoke-imports"
        ),
        pytest.param([".github/e2e/run.ps1"], True, True, True, True, id="gate-script"),
        pytest.param(
            [".github/workflows/release-gate.yml"],
            True,
            True,
            True,
            True,
            id="gate-workflow",
        ),
        pytest.param(
            ["README.md", "CONTRIBUTING.md", ".github/workflows/tests.yml"],
            False,
            False,
            False,
            False,
            id="docs-and-ci",
        ),
    ],
)
def test_a_change_runs_every_update_it_can_break(
    paths: list[str], base: bool, legacy: bool, own: bool, cli: bool
) -> None:
    assert PLAN.scenarios_for(paths) == (base, legacy, own, cli)


def test_only_what_installations_get_needs_a_new_version() -> None:
    paths = [
        "README.md",
        ".github/e2e/plan.py",
        "tests/scripts/test_release_gate.py",
        "e2e/conftest.py",
        "uv.lock",
        "src/free_claude_code/__init__.py",
        ".gitattributes",
        "scripts/install.sh",
    ]
    assert PLAN.installed(paths) == [
        ".gitattributes",
        "scripts/install.sh",
        "src/free_claude_code/__init__.py",
        "uv.lock",
    ]


def _table(value: object) -> Mapping[object, object]:
    assert is_wire_dict(value)
    return value


def test_the_release_gate_check_needs_the_policy_and_every_scenario() -> None:
    path = ROOT / ".github/workflows/release-gate.yml"
    document: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    workflow = _table(document)
    # PyYAML reads the YAML 1.1 spelling "on" as a boolean key.
    assert workflow[True] == {"pull_request": {"branches": ["main"]}}
    jobs = _table(workflow["jobs"])
    assert _table(jobs["plan"])["name"] == "Fork version policy"
    e2e = _table(jobs["e2e"])
    assert e2e["needs"] == "plan"
    assert e2e["if"] == "needs.plan.outputs.run == 'true'"
    assert _table(e2e["strategy"])["fail-fast"] is False
    gate = _table(jobs["gate"])
    assert gate["name"] == "Release gate"
    assert gate["needs"] == ["plan", "e2e"]
    assert gate["if"] == "always()"
    assert gate["permissions"] == {"contents": "read", "actions": "read"}
    steps = gate["steps"]
    assert is_wire_list(steps)
    policy, checkout, scenarios = map(_table, steps)
    check = json_text(policy["run"])
    assert 'test "$PLAN" = success' in check
    assert 'if [ "$RUN" != true ]; then test "$E2E" = skipped; fi' in check
    # Every scenario is judged by scripts/ci_require_jobs.py, which does not
    # count a macOS job GitHub never gave a runner.
    for step in (checkout, scenarios):
        assert step["if"] == "needs.plan.outputs.run == 'true'"
    sparse = json_text(_table(checkout["with"])["sparse-checkout"])
    assert set(sparse.split()) == {
        ".github/actions",
        "scripts",
    }
    assert scenarios["uses"] == "./.github/actions/require-jobs"
    assert scenarios["with"] == {"prefix": "e2e ("}

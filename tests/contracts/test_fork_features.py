"""The fork feature registry (tests/fork_features.toml) stays true.

An upstream merge that takes upstream's side of a file can delete fork code
and the fork's tests together, leaving CI green. The registry names, for each
fork feature, its source files and the sentinel tests that fail when it is
reverted; this test fails when any of them disappears, so the loss shows.
Reads files only (no Git), so it also runs from a source archive.
"""

import ast
import tomllib
from functools import cache
from pathlib import Path

import pytest

from free_claude_code.core.json_types import is_wire_dict, is_wire_list, json_text

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "tests" / "fork_features.toml"


@cache
def _features() -> list[dict[str, object]]:
    features: object = tomllib.loads(REGISTRY.read_text(encoding="utf-8"))["feature"]
    assert is_wire_list(features) and len(features) > 0
    result: list[dict[str, object]] = []
    for feature in features:
        assert is_wire_dict(feature)
        result.append({str(key): value for key, value in feature.items()})
    return result


def _strings(feature: dict[str, object], key: str) -> list[str]:
    values = feature[key]
    assert is_wire_list(values) and len(values) > 0, f"{feature['id']}: empty {key}"
    return [json_text(value) for value in values]


@cache
def _test_names(path: Path) -> frozenset[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return frozenset(
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith("test_")
    )


def _ids() -> list[str]:
    return [str(feature["id"]) for feature in _features()]


def test_feature_ids_are_unique() -> None:
    ids = _ids()
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("feature", _features(), ids=_ids())
def test_feature_sources_exist(feature: dict[str, object]) -> None:
    missing = [
        path for path in _strings(feature, "sources") if not (ROOT / path).is_file()
    ]
    assert len(missing) == 0, f"{feature['id']}: source files gone: {missing}"


@pytest.mark.parametrize("feature", _features(), ids=_ids())
def test_feature_sentinel_tests_exist(feature: dict[str, object]) -> None:
    missing: list[str] = []
    for sentinel in _strings(feature, "sentinels"):
        path, separator, name = sentinel.partition("::")
        assert separator != "" and name.startswith("test_"), sentinel
        file = ROOT / path
        if not file.is_file() or name not in _test_names(file):
            missing.append(sentinel)
    assert len(missing) == 0, (
        f"{feature['id']}: sentinel tests gone: {missing}. Port them to the new "
        "code; never drop them to make a merge pass (see tests/fork_features.toml)."
    )


def test_every_fork_test_file_belongs_to_a_feature() -> None:
    registered = {
        sentinel.partition("::")[0]
        for feature in _features()
        for sentinel in _strings(feature, "sentinels")
    }
    fork_files = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("test_fork_*.py")
    }
    assert fork_files <= registered, (
        f"register these in tests/fork_features.toml: {sorted(fork_files - registered)}"
    )

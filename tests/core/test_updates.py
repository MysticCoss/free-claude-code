import pytest

from free_claude_code.core.updates import (
    fork_revision_tuple,
    is_newer_version,
    parse_pyproject_python,
    parse_receipt_extras,
    torch_backend,
    version_tuple,
)


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("6.16.3+f1.0", (1, 0)),
        ("6.16.3+f12.4", (12, 4)),
        ("6.16.3+f2", (2,)),
        ("6.16.3", ()),
        ("6.16.3+cu130", ()),
        ("6.16.3+f1.x", ()),
        (" 6.16.3+f1.0 ", (1, 0)),
    ],
)
def test_fork_revision_tuple(version: str, expected: tuple[int, ...]) -> None:
    assert fork_revision_tuple(version) == expected


def test_version_tuple_ignores_fork_label() -> None:
    assert version_tuple("6.16.3+f1.0") == (6, 16, 3)


@pytest.mark.parametrize(
    ("candidate", "current", "expected"),
    [
        # Fork revision decides when the upstream part ties.
        ("6.16.3+f1.1", "6.16.3+f1.0", True),
        ("6.16.3+f2.0", "6.16.3+f1.9", True),
        ("6.16.3+f1.10", "6.16.3+f1.9", True),
        ("6.16.3+f1.0", "6.16.3+f1.1", False),
        ("6.16.3+f1.0", "6.16.3+f1.0", False),
        ("6.16.3+f1", "6.16.3+f1.0", False),
        # Upstream part decides first, whatever the fork revision.
        ("6.16.4+f1.0", "6.16.3+f9.9", True),
        ("6.16.3+f9.9", "6.16.4+f1.0", False),
        # Pre-convention fork installs carried plain semver.
        ("6.16.3+f1.0", "6.4.5", True),
        ("6.16.3+f1.0", "6.16.3", True),
        ("6.16.3", "6.16.3+f1.0", False),
        ("6.16.3", "6.16.3", False),
        ("garbage", "6.16.3+f1.0", False),
    ],
)
def test_is_newer_version_with_fork_revision(
    candidate: str, current: str, expected: bool
) -> None:
    assert is_newer_version(candidate, current) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('[project]\nrequires-python = "==3.14.7"\n', "3.14.7"),
        ('[project]\nrequires-python = "== 3.14.7"\n', "3.14.7"),
        ('[project]\nrequires-python = ">=3.14.0"\n', None),
        ('[project]\nrequires-python = "==3.14"\n', None),
        ("[project]\n", None),
        ("not toml [", None),
    ],
)
def test_parse_pyproject_python(text: str, expected: str | None) -> None:
    assert parse_pyproject_python(text) == expected


def _receipt(*requirements: str) -> str:
    return f"[tool]\nrequirements = [{', '.join(requirements)}]\n"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # As uv writes it, with the names normalised.
        (
            _receipt(
                '{ name = "free-claude-code", extras = ["voice-local"],'
                ' directory = "C:/fcc/work/source/free-claude-code-main" }'
            ),
            ("voice-local",),
        ),
        # Each once, in order, however the distribution's name is spelled.
        (
            _receipt('{ name = "Free_Claude.Code", extras = ["b", "a", "b"] }'),
            ("a", "b"),
        ),
        # Another tool's extras.
        (
            _receipt(
                '{ name = "other", extras = ["x"] }', '{ name = "free-claude-code" }'
            ),
            (),
        ),
        (_receipt('{ name = "free-claude-code", extras = "voice-local" }'), ()),
        # Names that would break the package spec that the guardians build.
        (
            _receipt(
                '{ name = "free-claude-code",'
                ' extras = ["ok", "a]b", "c,d", "-e", " ", "", 1] }'
            ),
            ("ok",),
        ),
        ("[tool]\nrequirements = 3\n", ()),
        ('tool = "x"\n', ()),
        ("not toml [", ()),
    ],
)
def test_parse_receipt_extras(text: str, expected: tuple[str, ...]) -> None:
    assert parse_receipt_extras(text, "free-claude-code") == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2.14.1+cu130", "cu130"),
        ("2.14.1+cpu", "cpu"),
        ("2.7.0+rocm6.3", "rocm6.3"),
        ("2.7.0+xpu", "xpu"),
        # From PyPI.
        ("2.14.1", None),
        # Labels that name no backend.
        ("2.14.1+f1.0", None),
        ("2.14.1+cu130.post1", None),
        ("2.14.1+", None),
        ("2.14.1+cpu+cu130", None),
    ],
)
def test_torch_backend(version: str, expected: str | None) -> None:
    assert torch_backend(version) == expected

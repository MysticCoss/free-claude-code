"""The CI gates do not count a macOS job that GitHub never gave a runner."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci_require_jobs import judge, parse_jobs

ROOT = Path(__file__).resolve().parents[2]


def _job(
    name: str,
    conclusion: str | None,
    *,
    label: str = "ubuntu-latest",
    runner_id: int = 7,
    steps: int = 5,
) -> dict[str, object]:
    return {
        "name": name,
        "conclusion": conclusion,
        "labels": [label],
        "runner_id": runner_id,
        "steps": [{"name": f"step {n}"} for n in range(steps)],
    }


def _unacquired(name: str, conclusion: str = "cancelled") -> dict[str, object]:
    """What GitHub reports for "not acquired by Runner of type hosted"."""
    return _job(name, conclusion, label="macos-latest", runner_id=0, steps=0)


def _pages(*jobs: dict[str, object], per_page: int = 2) -> str:
    return "\n".join(
        json.dumps({"total_count": len(jobs), "jobs": list(jobs[i : i + per_page])})
        for i in range(0, len(jobs), per_page)
    )


def _passes(*jobs: dict[str, object], prefix: str = "pytest (") -> bool:
    return judge(parse_jobs(_pages(*jobs)), prefix)[0]


def test_every_prefixed_job_succeeding_passes_and_others_are_ignored() -> None:
    assert _passes(
        _job("pytest (Linux, shard 1/2)", "success"),
        _job("pytest (Windows, shard 1/1)", "success"),
        _job("playwright (Linux, shard 1/3)", "failure"),
        _job("pytest", "failure"),
    )


def test_a_macos_job_github_never_ran_is_not_counted() -> None:
    passed, lines = judge(
        parse_jobs(
            _pages(
                _job("e2e (Linux, main updates)", "success"),
                _unacquired("e2e (macOS app, main updates)"),
                _unacquired("e2e (macOS, main updates)", "failure"),
            )
        ),
        "e2e (",
    )
    assert passed
    assert sum("got no macOS runner" in line for line in lines) == 2


@pytest.mark.parametrize(
    "job",
    [
        # A macOS job that ran and failed or timed out still blocks.
        _job("pytest (macOS, shard 1/2)", "failure", label="macos-latest"),
        _job("pytest (macOS, shard 1/2)", "cancelled", label="macos-latest"),
        # A runner but no step yet is not the capacity cancellation.
        _job("pytest (macOS, shard 1/2)", "cancelled", label="macos-latest", steps=0),
        # Other platforms never get the exemption.
        _job("pytest (Linux, shard 1/2)", "cancelled", runner_id=0, steps=0),
        _job("pytest (Linux, shard 1/2)", "failure"),
        _job("pytest (Linux, shard 1/2)", "timed_out"),
        # A job still queued or running has no conclusion yet.
        _job("pytest (Linux, shard 1/2)", None),
    ],
)
def test_any_other_unsuccessful_job_fails(job: dict[str, object]) -> None:
    assert not _passes(_job("pytest (Windows, shard 1/1)", "success"), job)


def test_nothing_actually_tested_fails() -> None:
    assert not _passes(_unacquired("pytest (macOS, shard 1/2)"))
    assert not _passes(_job("pytest (Linux, shard 1/1)", "skipped"))
    assert not _passes(_job("playwright (Linux, shard 1/1)", "success"))


def test_the_script_reads_paginated_gh_output_from_stdin() -> None:
    script = ROOT / "scripts" / "ci_require_jobs.py"
    run = [sys.executable, "-I", str(script), "e2e ("]
    ok = _pages(
        _job("e2e (Linux, main updates)", "success"),
        _unacquired("e2e (macOS, main updates)"),
        _job("e2e (Windows, main updates)", "success"),
        per_page=1,
    )
    passed = subprocess.run(run, input=ok, capture_output=True, text=True, timeout=30)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert "::warning::e2e (macOS, main updates)" in passed.stdout
    bad = _pages(_job("e2e (Linux, main updates)", "failure"))
    failed = subprocess.run(run, input=bad, capture_output=True, text=True, timeout=30)
    assert failed.returncode == 1
    assert "::error::e2e (Linux, main updates): failure" in failed.stdout

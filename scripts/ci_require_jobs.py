"""Decide whether every job of a workflow run with a name prefix passed.

Reads the GitHub "list jobs for a workflow run" pages (``gh api --paginate``
output, one JSON document per page) from stdin and exits 0 only when every
job whose name starts with the prefix succeeded or was skipped, and at least
one succeeded.

A macOS job that GitHub never gave a runner does not count: hosted macOS arm64
capacity regularly cancels queued jobs with "The job was not acquired by
Runner of type hosted", which says nothing about the code. Such a job has no
runner and ran no step. A macOS job that ran and failed still fails the check.
"""

import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeGuard

_UNACQUIRED_CONCLUSIONS = frozenset({"cancelled", "failure"})
_PASSING_CONCLUSIONS = frozenset({"success", "skipped"})


@dataclass(frozen=True, slots=True)
class Job:
    name: str
    conclusion: str | None
    labels: tuple[str, ...]
    runner_id: int
    steps: int

    @property
    def unacquired_macos(self) -> bool:
        """True for a macOS job GitHub cancelled before any runner took it."""
        return (
            any(label.lower().startswith("macos") for label in self.labels)
            and self.runner_id == 0
            and self.steps == 0
            and self.conclusion in _UNACQUIRED_CONCLUSIONS
        )


def _is_object(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, dict)


def _is_array(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, list)


def _documents(text: str) -> Iterator[object]:
    decoder = json.JSONDecoder()
    index = 0
    while True:
        while index < len(text) and text[index].isspace():
            index += 1
        if index == len(text):
            return
        value: object
        value, index = decoder.raw_decode(text, index)
        yield value


def parse_jobs(text: str) -> list[Job]:
    """Read every job from concatenated "list jobs" response pages."""
    jobs: list[Job] = []
    for page in _documents(text):
        if not _is_object(page) or not _is_array(listed := page.get("jobs")):
            raise ValueError("expected a GitHub list-jobs response")
        for raw in listed:
            if not _is_object(raw) or not isinstance(name := raw.get("name"), str):
                raise ValueError("expected a job object with a name")
            labels = raw.get("labels")
            steps = raw.get("steps")
            conclusion = raw.get("conclusion")
            runner_id = raw.get("runner_id")
            jobs.append(
                Job(
                    name=name,
                    conclusion=conclusion if isinstance(conclusion, str) else None,
                    labels=tuple(
                        label
                        for label in (labels if _is_array(labels) else ())
                        if isinstance(label, str)
                    ),
                    runner_id=runner_id if isinstance(runner_id, int) else 0,
                    steps=len(steps) if _is_array(steps) else 0,
                )
            )
    return jobs


def judge(jobs: list[Job], prefix: str) -> tuple[bool, list[str]]:
    """Return whether the prefixed jobs pass, with one report line per job."""
    selected = [job for job in jobs if job.name.startswith(prefix)]
    if len(selected) == 0:
        return False, [f"::error::No job name starts with {prefix!r}"]
    lines: list[str] = []
    failed = 0
    for job in selected:
        if job.unacquired_macos:
            lines.append(
                f"::warning::{job.name} got no macOS runner from GitHub; not counted"
            )
        elif job.conclusion in _PASSING_CONCLUSIONS:
            lines.append(f"{job.conclusion}: {job.name}")
        else:
            failed += 1
            outcome = job.conclusion if job.conclusion is not None else "not finished"
            lines.append(f"::error::{job.name}: {outcome}")
    if failed != 0:
        return False, lines
    if not any(job.conclusion == "success" for job in selected):
        return False, [*lines, f"::error::No job starting with {prefix!r} succeeded"]
    return True, lines


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: ci_require_jobs.py <job-name-prefix>", file=sys.stderr)
        return 2
    passed, lines = judge(parse_jobs(sys.stdin.read()), argv[1])
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

from collections.abc import Mapping

import pytest
from fastapi import FastAPI

import free_claude_code.api.app as app_module
from tests.api.support import create_test_app


class _FastAPIWithTelemetry(FastAPI):
    """A FastAPI release with native OpenTelemetry instrumentation (0.142 and later)."""

    def __init__(
        self,
        *,
        title: str,
        version: str,
        telemetry: Mapping[str, bool] | None = None,
    ) -> None:
        super().__init__(title=title, version=version)
        self.telemetry_options = telemetry


class _FastAPIWithoutTelemetry(FastAPI):
    """A FastAPI release from before native telemetry, such as the one in uv.lock."""

    def __init__(self, *, title: str, version: str) -> None:
        super().__init__(title=title, version=version)


def test_app_turns_off_fastapi_native_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unpinned installations can get a FastAPI whose telemetry fails every request
    # with the OpenTelemetry release next to it; FCC exports no telemetry anyway.
    monkeypatch.setattr(app_module, "FastAPI", _FastAPIWithTelemetry)

    app = create_test_app()

    assert isinstance(app, _FastAPIWithTelemetry)
    assert app.telemetry_options == {
        "tracing": False,
        "metrics": False,
        "logs": False,
        "auto_configure": False,
    }


def test_app_passes_no_telemetry_option_to_fastapi_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "FastAPI", _FastAPIWithoutTelemetry)

    app = create_test_app()

    assert isinstance(app, _FastAPIWithoutTelemetry)

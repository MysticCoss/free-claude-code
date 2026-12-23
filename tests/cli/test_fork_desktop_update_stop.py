"""Fork regression coverage: the desktop app can be stopped for an update.

Kept in its own file so upstream rewrites of ``test_desktop.py`` cannot drop
it. An in-app update ends the process so the guardian can replace it; in the
desktop app that stop has to go through the tray controller's quit.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from free_claude_code.cli import desktop
from free_claude_code.config.settings import Settings


def test_desktop_hands_the_controllers_quit_to_the_runtime() -> None:
    settings = Settings.model_construct(host="0.0.0.0", port=8082)
    instance_lock = SimpleNamespace(
        acquire=MagicMock(return_value=True), release=MagicMock()
    )
    supervisor = SimpleNamespace(
        process_stop_callback=None, request_open_admin=MagicMock()
    )
    controller = SimpleNamespace(
        quit=(quit_app := MagicMock()), run=(run := MagicMock())
    )

    with (
        patch.object(desktop, "load_server_settings", return_value=settings),
        patch.object(desktop, "InterprocessFileLock", return_value=instance_lock),
        patch.object(desktop, "ServerSupervisor", return_value=supervisor),
        patch.object(desktop, "DesktopController", return_value=controller),
    ):
        desktop.launch_desktop(MagicMock())

    assert vars(supervisor)["process_stop_callback"] is quit_app
    run.assert_called_once_with()

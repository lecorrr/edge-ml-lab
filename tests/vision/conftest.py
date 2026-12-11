"""Shared set-up for the vision tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from edgeml.vision import quiet


@pytest.fixture(autouse=True, scope="session")
def no_waiting_for_a_quiet_machine() -> Iterator[None]:
    """The tests time nothing that matters, and a busy test machine must not make them wait.

    One short reading still goes through /proc/stat, so the path the study takes is exercised.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(quiet, "WINDOW_S", 0.01)
        patch.setattr(quiet, "TIMEOUT_S", 0.0)
        yield

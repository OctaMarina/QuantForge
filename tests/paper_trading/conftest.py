"""The scripted test strategy exists only while a module of this package runs (see ``helpers.install_scripted``)."""

import pytest

from . import helpers


@pytest.fixture(autouse=True, scope="module")
def _scripted_strategy():
    helpers.install_scripted()
    yield
    helpers.uninstall_scripted()

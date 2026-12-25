"""The shared hot_reload helper is wired in: the action exists and a reload leaves the entry loaded."""

import sys

import pytest
from homeassistant.config_entries import ConfigEntryState

from custom_components.litellm_router.const import DOMAIN

from .conftest import LOCAL, metrics_text, mock_proxy, req


PACKAGE = "custom_components.litellm_router"


@pytest.fixture(autouse=True)
def keep_original_modules():
    """Later tests use the package by name: put the original modules back after a reload."""
    saved = {n: m for n, m in sys.modules.items() if n.startswith(PACKAGE)}
    yield
    for name in [n for n in sys.modules if n.startswith(PACKAGE)]:
        del sys.modules[name]
    sys.modules.update(saved)


async def test_reload_code_leaves_the_entry_loaded(hass, aioclient_mock, entry) -> None:
    mock_proxy(aioclient_mock, metrics_text(req(LOCAL, "qwen-local", 4)))
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass.services.has_service(DOMAIN, "reload_code")

    await hass.services.async_call(DOMAIN, "reload_code", {}, blocking=True)
    await hass.async_block_till_done(wait_background_tasks=True)

    assert entry.state is ConfigEntryState.LOADED

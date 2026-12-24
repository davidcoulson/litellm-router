"""litellm_router.reload_code: unload, re-import the modules from disk, set up again."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import issue_registry as ir
from homeassistant.loader import DATA_INTEGRATIONS

from custom_components import litellm_router
from custom_components.litellm_router.const import DOMAIN

from .conftest import LOCAL, metrics_text, mock_proxy, req

PACKAGE = "custom_components.litellm_router"


@pytest.fixture(autouse=True)
def keep_original_modules():
    """Later tests import (and patch) the package by name: put the original modules back."""
    saved = {n: m for n, m in sys.modules.items() if n.startswith(PACKAGE)}
    yield
    for name in [n for n in sys.modules if n.startswith(PACKAGE)]:
        del sys.modules[name]
    sys.modules.update(saved)


async def test_reload_code_replaces_the_modules(hass, aioclient_mock, entry) -> None:
    mock_proxy(aioclient_mock, metrics_text(req(LOCAL, "qwen-local", 4)))
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert entry.state is ConfigEntryState.LOADED
    old = {n: m for n, m in sys.modules.items() if n.startswith(PACKAGE)}

    await hass.services.async_call(DOMAIN, "reload_code", {}, blocking=True)
    await hass.async_block_till_done(wait_background_tasks=True)

    assert entry.state is ConfigEntryState.LOADED
    assert sys.modules[PACKAGE] is not old[PACKAGE]
    assert hass.services.has_service(DOMAIN, "reload_code")
    assert type(entry.runtime_data) is sys.modules[PACKAGE].LiteLLMRuntimeData
    assert type(entry.runtime_data) is not old[PACKAGE].LiteLLMRuntimeData


async def test_reload_code_refreshes_the_integration_record(hass, aioclient_mock, entry) -> None:
    mock_proxy(aioclient_mock, metrics_text(req(LOCAL, "qwen-local", 4)))
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    old = hass.data[DATA_INTEGRATIONS][DOMAIN]

    with patch(
        "custom_components.litellm_router.async_invalidate_translations"
    ) as invalidate:
        await hass.services.async_call(DOMAIN, "reload_code", {}, blocking=True)
    await hass.async_block_till_done(wait_background_tasks=True)

    assert hass.data[DATA_INTEGRATIONS][DOMAIN] is not old
    invalidate.assert_called_once_with(hass, {DOMAIN})


async def test_reload_code_refuses_when_the_files_are_not_accepted(
    hass, aioclient_mock, entry
) -> None:
    mock_proxy(aioclient_mock, metrics_text(req(LOCAL, "qwen-local", 4)))
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    with patch(
        "custom_components.litellm_router.async_get_custom_components",
        return_value={},
    ), pytest.raises(HomeAssistantError, match="does not accept the files"):
        await hass.services.async_call(DOMAIN, "reload_code", {}, blocking=True)


async def test_reload_clears_only_marketplaces_running_version_repairs(hass, monkeypatch):
    mod = litellm_router
    monkeypatch.setattr(mod, "_CODE_VERSION", "1.2.3")
    for domain, issue_id, issue_domain in (
        ("marketplace", "restart_required_1_tags/1.2.3", "litellm_router"),
        ("marketplace", "restart_required_2_tags/v1.2.3", "litellm_router"),
        ("marketplace", "restart_required_3_tags/1.2.4", "litellm_router"),
        ("marketplace", "restart_required_4_tags/1.2.3", "ssh"),
        ("marketplace", "critical_x/1.2.3", "litellm_router"),
        ("litellm_router", "restart_required_x/1.2.3", "litellm_router"),
    ):
        ir.async_create_issue(
            hass, domain, issue_id, is_fixable=False, issue_domain=issue_domain,
            severity=ir.IssueSeverity.WARNING, translation_key="x",
        )
    mod._clear_marketplace_restart(hass)
    assert set(ir.async_get(hass).issues) == {
        ("marketplace", "restart_required_3_tags/1.2.4"),
        ("marketplace", "restart_required_4_tags/1.2.3"),
        ("marketplace", "critical_x/1.2.3"),
        ("litellm_router", "restart_required_x/1.2.3"),
    }


def test_code_version_is_the_manifest_version():
    mod = litellm_router
    manifest = json.loads((Path(mod.__file__).parent / "manifest.json").read_text())
    assert mod._CODE_VERSION == manifest["version"]

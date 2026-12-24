"""Excluded consumption configuration, learning, and forecasts."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant import config_entries
from homeassistant.const import ATTR_UNIT_OF_MEASUREMENT
from homeassistant.data_entry_flow import FlowResultType

from custom_components.battery_runtime.config_flow import _normalize_input
from custom_components.battery_runtime.const import (
    CONF_EXCLUDED_LOADS,
    CONF_POWER_ENTITY,
    CONF_SURPLUS_ENTITY,
    DOMAIN,
)
from custom_components.battery_runtime.coordinator import BatteryRuntimeCoordinator
from custom_components.battery_runtime.diagnostics import (
    async_get_config_entry_diagnostics,
)

pytestmark = pytest.mark.usefixtures("enable_custom_integrations")
NOW = datetime(2026, 8, 17, 12, tzinfo=UTC)
LOADS = [
    {CONF_POWER_ENTITY: "sensor.heater"},
    {
        CONF_POWER_ENTITY: "sensor.ev",
        CONF_SURPLUS_ENTITY: "input_boolean.surplus",
    },
]


def sources(hass):
    """Set independent household, battery, and excluded power readings."""
    for entity, value, unit in (
        ("sensor.home_battery_soc", "60", "%"),
        ("sensor.home_consumption", "3000", "W"),
        ("sensor.home_battery_power", "1000", "W"),
        ("sensor.heater", "500", "W"),
        ("sensor.ev", "1.5", "kW"),
    ):
        hass.states.async_set(entity, value, {ATTR_UNIT_OF_MEASUREMENT: unit})
    hass.states.async_set("input_boolean.surplus", "on")


def coordinator(hass, entry):
    """Configure two independently excluded loads."""
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_EXCLUDED_LOADS: LOADS}
    )
    return BatteryRuntimeCoordinator(hass, entry)


async def test_multiple_loads_config_flow(hass, battery_config_data):
    """The repeatable selector accepts power sensors and optional signals."""
    sources(hass)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.battery_runtime.async_setup_entry", return_value=True
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {**battery_config_data, CONF_EXCLUDED_LOADS: LOADS}
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert len(result["data"][CONF_EXCLUDED_LOADS]) == 2


@pytest.mark.parametrize(
    ("entity", "value", "unit", "error"),
    [
        ("sensor.heater", "unavailable", "W", "entity_not_numeric"),
        ("sensor.heater", "-1", "W", "negative_home_consumption"),
        ("sensor.heater", "1", "kWh", "invalid_power_unit"),
        ("input_boolean.surplus", "unavailable", None, "invalid_surplus_state"),
    ],
)
async def test_invalid_load_states(
    hass, battery_config_data, entity, value, unit, error
):
    """Setup explains invalid power readings and unusable surplus signals."""
    sources(hass)
    hass.states.async_set(entity, value, {ATTR_UNIT_OF_MEASUREMENT: unit})
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {**battery_config_data, CONF_EXCLUDED_LOADS: LOADS}
    )
    assert result["errors"][CONF_EXCLUDED_LOADS] == error


@pytest.mark.parametrize(
    "loads",
    [
        "sensor.heater",
        [None],
        [{CONF_POWER_ENTITY: "sensor.home_consumption"}],
        [{CONF_POWER_ENTITY: "sensor.heater"}] * 2,
        [{CONF_POWER_ENTITY: "switch.heater"}],
        [{CONF_POWER_ENTITY: "sensor.heater", CONF_SURPLUS_ENTITY: "sensor.foo"}],
    ],
)
def test_invalid_exclusions(battery_config_data, loads):
    """Reject duplicate, main-source, and malformed exclusions."""
    _, errors = _normalize_input({**battery_config_data, CONF_EXCLUDED_LOADS: loads})
    assert errors[CONF_EXCLUDED_LOADS] == "invalid_excluded_load"


async def test_subtraction_and_gate(hass, battery_entry):
    """Mixed units sum, signals gate per load, and results clamp to zero."""
    sources(hass)
    runtime = coordinator(hass, battery_entry)
    assert runtime._read_sources() == (60, 1000, 1000)
    assert "input_boolean.surplus" in runtime.source_entity_ids
    hass.states.async_set("input_boolean.surplus", "off")
    assert runtime._read_sources() == (60, 2500, 1000)
    hass.states.async_set("sensor.ev", "unavailable")
    assert runtime._read_sources()[1] == 2500
    hass.states.async_set("input_boolean.surplus", "on")
    assert runtime._read_sources()[1] is None
    hass.states.async_set("sensor.ev", "5", {ATTR_UNIT_OF_MEASUREMENT: "kW"})
    assert runtime._read_sources()[1] == 0
    hass.states.async_set("input_boolean.surplus", "unavailable")
    assert runtime._read_sources()[1] is None


async def test_learning_forecasts_and_identity(hass, battery_entry):
    """Learning and both energy forecasts use adjusted demand, not raw power."""
    await hass.config.async_set_time_zone("UTC")
    sources(hass)
    original = BatteryRuntimeCoordinator(hass, battery_entry)
    runtime = coordinator(hass, battery_entry)
    assert original._storage_identity() != runtime._storage_identity()
    runtime.async_request_refresh = AsyncMock()
    for i in range(4):
        await runtime._async_live_sample(NOW + timedelta(minutes=15 * i))
    assert runtime.model.battery_share.statistics.sample_count == 0
    with (
        patch(
            "custom_components.battery_runtime.coordinator.dt_util.utcnow",
            return_value=NOW,
        ),
        patch(
            "custom_components.battery_runtime.coordinator.get_astral_event_date",
            return_value=NOW + timedelta(hours=6),
        ),
    ):
        result = await runtime._async_update_data()
    assert result.home_load_w == pytest.approx(1000)
    assert result.home_load_forecast.intervals[0].power_w == pytest.approx(1000)
    assert result.remaining_home_energy_until_sunset_kwh == pytest.approx(6)
    assert result.remaining_home_energy_today_kwh == pytest.approx(12)
    assert result.runtime_hours == pytest.approx(5)
    await runtime.async_shutdown()


async def test_conditional_history_not_bootstrapped(hass, battery_entry):
    """Never use the present surplus signal to adjust past statistics."""
    runtime = coordinator(hass, battery_entry)
    with patch(
        "custom_components.battery_runtime.coordinator.get_instance"
    ) as recorder:
        assert await runtime._async_bootstrap_recorder() == 0
        recorder.assert_not_called()


async def test_actual_discharge_fallback_unchanged(hass, battery_entry):
    """Excluding household demand must not hide measured battery discharge."""
    sources(hass)
    hass.states.async_set(
        "sensor.home_battery_power", "2000", {ATTR_UNIT_OF_MEASUREMENT: "W"}
    )
    runtime = coordinator(hass, battery_entry)
    result = await runtime._async_update_data()
    assert result.used_fallback
    assert result.runtime_hours == pytest.approx(2.5)


async def test_unconditional_history_alignment(hass, battery_entry):
    """Only historical buckets with all excluded power readings are learned."""
    hass.config_entries.async_update_entry(
        battery_entry,
        data={**battery_entry.data, CONF_EXCLUDED_LOADS: [LOADS[0]]},
    )
    runtime = BatteryRuntimeCoordinator(hass, battery_entry)
    rows = {
        "sensor.home_consumption": [
            {"start": NOW, "mean": 3000},
            {"start": NOW + timedelta(minutes=5), "mean": 3000},
        ],
        "sensor.heater": [{"start": NOW, "mean": 2000}],
    }
    with patch(
        "custom_components.battery_runtime.coordinator.get_instance"
    ) as recorder:
        recorder.return_value.async_add_executor_job = AsyncMock(return_value=rows)
        assert await runtime._async_bootstrap_recorder() == 1
        args = recorder.return_value.async_add_executor_job.call_args.args
        assert "sensor.heater" in args[4]
    assert runtime.model.estimate_energy_kwh(
        NOW, NOW + timedelta(hours=1)
    ) == pytest.approx(1)


async def test_exclusion_diagnostics_redacted(hass, battery_entry):
    """Nested power and signal identifiers never leak into diagnostics."""
    runtime = coordinator(hass, battery_entry)
    battery_entry.runtime_data = runtime
    diagnostics = await async_get_config_entry_diagnostics(hass, battery_entry)
    assert "sensor.heater" not in str(diagnostics)
    assert "input_boolean.surplus" not in str(diagnostics)

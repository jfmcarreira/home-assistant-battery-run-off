"""Tests for Home Battery Runtime sensor entities."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock, patch

import pytest
from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorStateClass,
)
from homeassistant.const import (
    PERCENTAGE,
    STATE_UNAVAILABLE,
    EntityCategory,
    UnitOfEnergy,
    UnitOfPower,
    UnitOfTime,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.battery_runtime.const import DOMAIN
from custom_components.battery_runtime.model import (
    BatteryRuntimeModel,
    ModelConfig,
    PredictionConfidence,
    PredictionInput,
    PredictionResult,
    PredictionStatus,
)
from custom_components.battery_runtime.sensor import (
    SENSOR_DESCRIPTIONS,
    BatteryRuntimeSensor,
    async_setup_entry,
)

pytestmark = pytest.mark.usefixtures("enable_custom_integrations")

NOW = datetime(2026, 8, 18, 12, tzinfo=UTC)


def _result(
    status: PredictionStatus = PredictionStatus.DISCHARGING,
    *,
    confidence: PredictionConfidence = PredictionConfidence.MEDIUM,
    depletion_time: datetime | None = NOW,
    runtime_hours: float | None = 4.5,
    coverage_percent: float = 75.0,
    average_discharge_w: float | None = 900.0,
) -> PredictionResult:
    """Build one coordinator sensor snapshot."""
    return PredictionResult(
        status=status,
        confidence=confidence,
        depletion_time=depletion_time,
        runtime_hours=runtime_hours,
        coverage_percent=coverage_percent,
        average_discharge_w=average_discharge_w,
        used_fallback=status is PredictionStatus.LEARNING,
    )


def _entities(
    entry: MockConfigEntry, result: PredictionResult
) -> tuple[Mock, dict[str, BatteryRuntimeSensor]]:
    """Create all entities against one lightweight coordinator snapshot."""
    coordinator = Mock()
    coordinator.data = result
    coordinator.last_update_success = True
    entry.runtime_data = coordinator
    entities = {
        description.key: BatteryRuntimeSensor(entry, description)
        for description in SENSOR_DESCRIPTIONS
    }
    return coordinator, entities


async def test_platform_adds_all_entities_with_virtual_device(
    hass: HomeAssistant, battery_entry: MockConfigEntry
) -> None:
    """All entities share stable IDs and one virtual battery device."""
    coordinator = Mock()
    coordinator.data = _result()
    coordinator.last_update_success = True
    battery_entry.runtime_data = coordinator
    add_entities = Mock()

    await async_setup_entry(hass, battery_entry, add_entities)
    entities = list(add_entities.call_args.args[0])

    assert len(entities) == 10
    assert {entity.unique_id for entity in entities} == {
        f"{battery_entry.entry_id}_{description.key}"
        for description in SENSOR_DESCRIPTIONS
    }
    assert all(
        entity.device_info["identifiers"] == {(DOMAIN, battery_entry.entry_id)}
        for entity in entities
    )
    assert all(entity.device_info["name"] == battery_entry.title for entity in entities)


def test_sensor_descriptions_match_home_assistant_semantics(
    battery_entry: MockConfigEntry,
) -> None:
    """Primary forecasts and disabled diagnostic sensors use native metadata."""
    _, entities = _entities(battery_entry, _result())

    depletion = entities["estimated_depletion_time"].entity_description
    runtime = entities["estimated_runtime"].entity_description
    status = entities["prediction_status"].entity_description
    confidence = entities["prediction_confidence"].entity_description
    coverage = entities["history_coverage"].entity_description
    average = entities["forecast_average_discharge"].entity_description

    assert depletion.device_class is SensorDeviceClass.TIMESTAMP
    assert depletion.state_class is None
    assert runtime.device_class is SensorDeviceClass.DURATION
    assert runtime.native_unit_of_measurement == UnitOfTime.HOURS
    assert runtime.state_class is None

    for description in (status, confidence, coverage, average):
        assert description.entity_category is EntityCategory.DIAGNOSTIC
        assert not description.entity_registry_enabled_default
    assert status.device_class is SensorDeviceClass.ENUM
    assert status.options == [value.value for value in PredictionStatus]
    assert confidence.device_class is SensorDeviceClass.ENUM
    assert confidence.options == [value.value for value in PredictionConfidence]
    assert coverage.native_unit_of_measurement == PERCENTAGE
    assert coverage.state_class is SensorStateClass.MEASUREMENT
    assert average.device_class is SensorDeviceClass.POWER
    assert average.native_unit_of_measurement == UnitOfPower.WATT
    assert average.state_class is SensorStateClass.MEASUREMENT


def test_unavailable_source_never_exposes_stale_forecasts(
    battery_entry: MockConfigEntry,
) -> None:
    """Only the reason sensor remains known when no forecast is meaningful."""
    coordinator, entities = _entities(battery_entry, _result())
    coordinator.data = _result(PredictionStatus.SOURCE_UNAVAILABLE)

    assert entities["estimated_depletion_time"].native_value is None
    assert entities["estimated_runtime"].native_value is None
    assert entities["prediction_status"].native_value == "source_unavailable"
    assert entities["prediction_confidence"].native_value is None
    assert entities["history_coverage"].native_value is None
    assert entities["forecast_average_discharge"].native_value is None


@pytest.mark.parametrize(
    "status",
    [
        PredictionStatus.DISCHARGING,
        PredictionStatus.IDLE,
        PredictionStatus.CHARGING,
        PredictionStatus.LEARNING,
    ],
)
def test_actionable_forecast_values_are_exposed(
    battery_entry: MockConfigEntry, status: PredictionStatus
) -> None:
    """Actual and hypothetical forecasts expose both primary native values."""
    _, entities = _entities(battery_entry, _result(status))

    assert entities["estimated_depletion_time"].native_value == NOW
    assert entities["estimated_runtime"].native_value == 4.5
    assert entities["prediction_confidence"].native_value == "medium"
    assert entities["history_coverage"].native_value == 75.0
    assert entities["forecast_average_discharge"].native_value == 900.0


def test_beyond_horizon_keeps_only_meaningful_diagnostics(
    battery_entry: MockConfigEntry,
) -> None:
    """A beyond-horizon result has no timestamp but still describes the model."""
    result = _result(
        PredictionStatus.BEYOND_HORIZON,
        depletion_time=None,
        runtime_hours=None,
    )
    _, entities = _entities(battery_entry, result)

    assert entities["estimated_depletion_time"].native_value is None
    assert entities["estimated_runtime"].native_value is None
    assert entities["prediction_status"].native_value == "beyond_horizon"
    assert entities["prediction_confidence"].native_value == "medium"
    assert entities["history_coverage"].native_value == 75.0
    assert entities["forecast_average_discharge"].native_value == 900.0


@pytest.mark.parametrize("battery_power_w", [0, -1000, 1000])
def test_reserve_hides_discharge_diagnostic_and_recovers(
    battery_entry: MockConfigEntry, battery_power_w: float
) -> None:
    """Entities expose unknown, not current watts, until a forecast resumes."""
    model = BatteryRuntimeModel(ModelConfig(10, 20, "UTC"))
    active = model.predict(PredictionInput(NOW, 60, 1000, battery_power_w))
    coordinator, entities = _entities(battery_entry, active)
    assert entities["forecast_average_discharge"].native_value == 1000

    coordinator.data = model.predict(PredictionInput(NOW, 20, 3000, battery_power_w))
    assert entities["estimated_runtime"].native_value == 0
    assert entities["estimated_depletion_time"].native_value == NOW
    assert entities["forecast_average_discharge"].native_value is None

    coordinator.data = active
    assert entities["forecast_average_discharge"].native_value == 1000


@pytest.mark.parametrize("status", list(PredictionStatus))
def test_household_sensor_availability_and_metadata(
    battery_entry: MockConfigEntry, status: PredictionStatus
) -> None:
    result = replace(
        _result(status),
        remaining_home_energy_today_kwh=6,
        remaining_home_energy_until_sunset_kwh=0,
    )
    coordinator, entities = _entities(battery_entry, result)
    today = entities["remaining_home_energy_today"]
    sunset = entities["remaining_home_energy_until_sunset"]
    for entity, expected in [(today, 6), (sunset, 0)]:
        description = entity.entity_description
        assert description.device_class is SensorDeviceClass.ENERGY
        assert description.state_class is None
        assert description.native_unit_of_measurement == UnitOfEnergy.KILO_WATT_HOUR
        assert description.suggested_display_precision == 2
        assert description.entity_registry_enabled_default
        assert description.entity_category is None
        assert description.translation_key == description.key
        assert entity.available
        assert entity.native_value == expected
    coordinator.data = replace(result, remaining_home_energy_today_kwh=None)
    assert not today.available
    assert sunset.available
    coordinator.last_update_success = False
    assert not sunset.available


async def test_household_entities_publish_real_ha_states(
    hass: HomeAssistant, battery_entry: MockConfigEntry
) -> None:
    """Actual platform setup preserves metadata and independent availability."""
    result = replace(
        _result(PredictionStatus.SOURCE_UNAVAILABLE),
        remaining_home_energy_today_kwh=6,
        remaining_home_energy_until_sunset_kwh=0,
    )
    with (
        patch(
            "custom_components.battery_runtime.coordinator.BatteryRuntimeCoordinator._async_setup",
            AsyncMock(),
        ),
        patch(
            "custom_components.battery_runtime.coordinator.BatteryRuntimeCoordinator._async_update_data",
            AsyncMock(return_value=result),
        ),
    ):
        assert await hass.config_entries.async_setup(battery_entry.entry_id)
        await hass.async_block_till_done()

    registry = er.async_get(hass)
    entities = er.async_entries_for_config_entry(registry, battery_entry.entry_id)
    assert len(entities) == 10
    for key, expected in [
        ("remaining_home_energy_today", "6"),
        ("remaining_home_energy_until_sunset", "0"),
    ]:
        entity_id = registry.async_get_entity_id(
            "sensor", DOMAIN, f"{battery_entry.entry_id}_{key}"
        )
        assert entity_id is not None
        assert registry.async_get(entity_id).disabled_by is None
        state = hass.states.get(entity_id)
        assert state.state == expected
        assert state.attributes["device_class"] == "energy"
        assert state.attributes["unit_of_measurement"] == "kWh"
        assert "state_class" not in state.attributes

    coordinator = battery_entry.runtime_data
    coordinator.async_set_updated_data(
        replace(result, remaining_home_energy_until_sunset_kwh=None)
    )
    await hass.async_block_till_done()
    sunset_id = registry.async_get_entity_id(
        "sensor", DOMAIN, f"{battery_entry.entry_id}_remaining_home_energy_until_sunset"
    )
    assert hass.states.get(sunset_id).state == STATE_UNAVAILABLE
    coordinator.async_set_updated_data(result)
    await hass.async_block_till_done()
    assert hass.states.get(sunset_id).state == "0"
    assert await hass.config_entries.async_unload(battery_entry.entry_id)


def test_chart_sensors_publish_only_the_latest_series(battery_entry: MockConfigEntry):
    """Keep live demand, future demand and projected SoC independently available."""
    model = BatteryRuntimeModel(ModelConfig(10, 20, "UTC"))
    for slot in range(4):
        model.observe(NOW + timedelta(minutes=15 * slot), 1000, None)
    result = model.predict(PredictionInput(NOW, 40, 1000, 1000))
    coordinator, entities = _entities(
        battery_entry, replace(result, home_load_forecast=model.forecast_home_load(NOW))
    )
    measured = entities["measured_home_load"]
    forecast = entities["home_load_forecast"]
    runtime = entities["estimated_runtime"]
    assert not measured.available
    assert forecast.available
    assert forecast.native_value == 1000
    points = forecast.extra_state_attributes["forecast"]
    assert points[0] == [int(NOW.timestamp() * 1000), 1000]
    assert points[-1] == [int((NOW + timedelta(hours=24)).timestamp() * 1000), 1000]
    assert runtime.extra_state_attributes["soc_forecast"][-1] == [
        int(result.depletion_time.timestamp() * 1000),
        20,
    ]
    assert "forecast" in forecast._unrecorded_attributes
    assert "soc_forecast" in runtime._unrecorded_attributes

    coordinator.data = replace(
        _result(PredictionStatus.SOURCE_UNAVAILABLE), home_load_w=0
    )
    assert measured.available
    assert measured.native_value == 0
    assert not forecast.available
    assert forecast.extra_state_attributes is None
    assert runtime.extra_state_attributes is None

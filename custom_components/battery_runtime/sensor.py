"""Sensor platform for Home Battery Runtime."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import (
    PERCENTAGE,
    EntityCategory,
    UnitOfEnergy,
    UnitOfPower,
    UnitOfTime,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity import DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import BatteryRuntimeConfigEntry
from .const import DOMAIN, INTEGRATION_NAME
from .coordinator import BatteryRuntimeCoordinator
from .model import (
    PredictionConfidence,
    PredictionResult,
    PredictionStatus,
)

type NativeSensorValue = str | int | float | datetime | None

ATTR_FORECAST = "forecast"
ATTR_SOC_FORECAST = "soc_forecast"
LOAD_CHART_HORIZON = timedelta(hours=24)

_FORECAST_STATUSES = frozenset(
    (
        PredictionStatus.DISCHARGING,
        PredictionStatus.IDLE,
        PredictionStatus.CHARGING,
        PredictionStatus.LEARNING,
    )
)
_DIAGNOSTIC_STATUSES = _FORECAST_STATUSES | {PredictionStatus.BEYOND_HORIZON}


def _forecast_value(
    result: PredictionResult, value: NativeSensorValue
) -> NativeSensorValue:
    """Return a forecast value only while a prediction is actionable."""
    return value if result.status in _FORECAST_STATUSES else None


def _diagnostic_value(
    result: PredictionResult, value: NativeSensorValue
) -> NativeSensorValue:
    """Return forecast diagnostics only when they describe an active forecast."""
    return value if result.status in _DIAGNOSTIC_STATUSES else None


def _forecast_home_power(result: PredictionResult) -> float | None:
    """Return mean forecast power in the first interval, if one is available."""
    forecast = result.home_load_forecast
    return forecast.intervals[0].power_w if forecast and forecast.intervals else None


@dataclass(frozen=True, kw_only=True)
class BatteryRuntimeSensorEntityDescription(SensorEntityDescription):
    """Describe a Home Battery Runtime sensor."""

    value_fn: Callable[[PredictionResult], NativeSensorValue]
    requires_value: bool = False


SENSOR_DESCRIPTIONS: tuple[BatteryRuntimeSensorEntityDescription, ...] = (
    BatteryRuntimeSensorEntityDescription(
        key="measured_home_load",
        translation_key="measured_home_load",
        device_class=SensorDeviceClass.POWER,
        native_unit_of_measurement=UnitOfPower.WATT,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=0,
        requires_value=True,
        value_fn=lambda result: result.home_load_w,
    ),
    BatteryRuntimeSensorEntityDescription(
        key="home_load_forecast",
        translation_key="home_load_forecast",
        device_class=SensorDeviceClass.POWER,
        native_unit_of_measurement=UnitOfPower.WATT,
        suggested_display_precision=0,
        requires_value=True,
        value_fn=_forecast_home_power,
    ),
    BatteryRuntimeSensorEntityDescription(
        key="estimated_depletion_time",
        translation_key="estimated_depletion_time",
        device_class=SensorDeviceClass.TIMESTAMP,
        value_fn=lambda result: _forecast_value(result, result.depletion_time),
    ),
    BatteryRuntimeSensorEntityDescription(
        key="estimated_runtime",
        translation_key="estimated_runtime",
        device_class=SensorDeviceClass.DURATION,
        native_unit_of_measurement=UnitOfTime.HOURS,
        suggested_display_precision=2,
        value_fn=lambda result: _forecast_value(result, result.runtime_hours),
    ),
    BatteryRuntimeSensorEntityDescription(
        key="remaining_home_energy_today",
        translation_key="remaining_home_energy_today",
        device_class=SensorDeviceClass.ENERGY,
        native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        suggested_display_precision=2,
        requires_value=True,
        value_fn=lambda result: result.remaining_home_energy_today_kwh,
    ),
    BatteryRuntimeSensorEntityDescription(
        key="remaining_home_energy_until_sunset",
        translation_key="remaining_home_energy_until_sunset",
        device_class=SensorDeviceClass.ENERGY,
        native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        suggested_display_precision=2,
        requires_value=True,
        value_fn=lambda result: result.remaining_home_energy_until_sunset_kwh,
    ),
    BatteryRuntimeSensorEntityDescription(
        key="prediction_status",
        translation_key="prediction_status",
        device_class=SensorDeviceClass.ENUM,
        options=[status.value for status in PredictionStatus],
        entity_category=EntityCategory.DIAGNOSTIC,
        entity_registry_enabled_default=False,
        value_fn=lambda result: result.status.value,
    ),
    BatteryRuntimeSensorEntityDescription(
        key="prediction_confidence",
        translation_key="prediction_confidence",
        device_class=SensorDeviceClass.ENUM,
        options=[confidence.value for confidence in PredictionConfidence],
        entity_category=EntityCategory.DIAGNOSTIC,
        entity_registry_enabled_default=False,
        value_fn=lambda result: _diagnostic_value(result, result.confidence.value),
    ),
    BatteryRuntimeSensorEntityDescription(
        key="history_coverage",
        translation_key="history_coverage",
        native_unit_of_measurement=PERCENTAGE,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=1,
        entity_category=EntityCategory.DIAGNOSTIC,
        entity_registry_enabled_default=False,
        value_fn=lambda result: _diagnostic_value(result, result.coverage_percent),
    ),
    BatteryRuntimeSensorEntityDescription(
        key="forecast_average_discharge",
        translation_key="forecast_average_discharge",
        device_class=SensorDeviceClass.POWER,
        native_unit_of_measurement=UnitOfPower.WATT,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=0,
        entity_category=EntityCategory.DIAGNOSTIC,
        entity_registry_enabled_default=False,
        value_fn=lambda result: _diagnostic_value(result, result.average_discharge_w),
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BatteryRuntimeConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Home Battery Runtime sensors from a config entry."""
    async_add_entities(
        BatteryRuntimeSensor(entry, description) for description in SENSOR_DESCRIPTIONS
    )


class BatteryRuntimeSensor(CoordinatorEntity[BatteryRuntimeCoordinator], SensorEntity):
    """Expose one value from the shared prediction coordinator."""

    entity_description: BatteryRuntimeSensorEntityDescription
    _attr_has_entity_name = True
    _unrecorded_attributes = frozenset({ATTR_FORECAST, ATTR_SOC_FORECAST})

    def __init__(
        self,
        entry: BatteryRuntimeConfigEntry,
        description: BatteryRuntimeSensorEntityDescription,
    ) -> None:
        """Initialize a Home Battery Runtime sensor."""
        super().__init__(entry.runtime_data)
        self.entity_description = description
        self._attr_unique_id = f"{entry.entry_id}_{description.key}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer=INTEGRATION_NAME,
            model="Battery runtime estimator",
        )

    @property
    def available(self) -> bool:
        """Keep missing household forecasts unavailable, but retain valid zero."""
        return super().available and (
            not self.entity_description.requires_value or self.native_value is not None
        )

    @property
    def native_value(self) -> NativeSensorValue:
        """Return the latest coordinator value without performing I/O."""
        return self.entity_description.value_fn(self.coordinator.data)

    @property
    def extra_state_attributes(self) -> dict[str, list[list[float]]] | None:
        """Publish the latest chart data without adding the series to Recorder."""
        result = self.coordinator.data
        if self.entity_description.key == "home_load_forecast":
            forecast = result.home_load_forecast
            if not forecast or not forecast.intervals:
                return None
            chart_end = min(
                forecast.start + LOAD_CHART_HORIZON, forecast.intervals[-1].end
            )
            points = []
            for interval in forecast.intervals:
                points.append(
                    [int(interval.start.timestamp() * 1000), interval.power_w]
                )
                if interval.end >= chart_end:
                    points.append([int(chart_end.timestamp() * 1000), interval.power_w])
                    break
            return {ATTR_FORECAST: points}
        if (
            self.entity_description.key == "estimated_runtime"
            and result.battery_soc_forecast
        ):
            return {
                ATTR_SOC_FORECAST: [
                    [int(timestamp.timestamp() * 1000), soc]
                    for timestamp, soc in result.battery_soc_forecast
                ]
            }
        return None


__all__ = [
    "SENSOR_DESCRIPTIONS",
    "BatteryRuntimeSensor",
    "BatteryRuntimeSensorEntityDescription",
    "async_setup_entry",
]

"""Pure learning and prediction model for Home Battery Runtime.

All power values at this boundary are watts and all energy values are kWh.  The
module deliberately has no Home Assistant imports so it can be tested and used
by recorder/bootstrap code without framework state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import IntEnum, StrEnum
from typing import Any, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SLOTS_PER_DAY = 96
SLOT_MINUTES = 15
FORECAST_STEP = timedelta(minutes=5)
FORECAST_STEP_HOURS = FORECAST_STEP.total_seconds() / 3600
MAX_FORECAST_HOURS = 48.0

PROFILE_EWMA_ALPHA = 0.2
CURRENT_LOAD_TIME_CONSTANT = timedelta(minutes=10)
CURRENT_DISCHARGE_TIME_CONSTANT = timedelta(minutes=10)
LOAD_ADJUSTMENT_TIME_CONSTANT = timedelta(minutes=20)
CURRENT_ADJUSTMENT_HORIZON_HOURS = 0.5
MIN_PROFILE_CELLS = 4

BATTERY_SHARE_MIN_SAMPLES = 3
BATTERY_SHARE_MIN_HOME_LOAD_W = 50.0
BATTERY_SHARE_MIN_RATIO = 0.5
BATTERY_SHARE_MAX_RATIO = 1.5
CURRENT_ADJUSTMENT_MIN = 0.6
CURRENT_ADJUSTMENT_MAX = 1.6

CONFIDENCE_MEDIUM_SCORE = 0.55
CONFIDENCE_HIGH_SCORE = 0.82
CONFIDENCE_MEDIUM_COVERAGE = 0.5
CONFIDENCE_HIGH_COVERAGE = 0.9
CONFIDENCE_FULL_EFFECTIVE_WEIGHT = 5.0
CONFIDENCE_MAX_COEFFICIENT_OF_VARIATION = 1.0

MODEL_SCHEMA_VERSION = 2


class BatteryPowerSign(IntEnum):
    """Multiplier which normalizes battery power to positive discharge."""

    POSITIVE_DISCHARGE = 1
    NEGATIVE_DISCHARGE = -1


class PredictionStatus(StrEnum):
    """Reason a prediction is or is not available."""

    DISCHARGING = "discharging"
    IDLE = "idle"
    CHARGING = "charging"
    LEARNING = "learning"
    SOURCE_UNAVAILABLE = "source_unavailable"
    BEYOND_HORIZON = "beyond_horizon"


class PredictionConfidence(StrEnum):
    """Deterministic forecast quality classification."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def _require_finite(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return number


def _source_number(
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    try:
        return _require_finite(value, "source value", minimum=minimum, maximum=maximum)
    except ValueError:
        return None


def _require_aware(value: datetime, name: str = "timestamp") -> datetime:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(f"{name} must be timezone-aware")
    return value


def _parse_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO datetime string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as err:
        raise ValueError(f"{name} must be an ISO datetime string") from err
    return _require_aware(parsed, name)


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _timeline_add(value: datetime, elapsed: timedelta) -> datetime:
    """Add real elapsed time, rather than wall time, across a DST transition."""

    return (value.astimezone(UTC) + elapsed).astimezone(value.tzinfo)


def power_to_watts(value: float, unit: str) -> float:
    """Convert a finite W or kW value to watts."""

    number = _require_finite(value, "power")
    if not isinstance(unit, str):
        raise ValueError("power unit must be W or kW")
    normalized_unit = unit.strip().lower()
    if normalized_unit in {"w", "watt", "watts"}:
        return number
    if normalized_unit in {"kw", "kilowatt", "kilowatts"}:
        return number * 1000.0
    raise ValueError("power unit must be W or kW")


def normalize_discharge_power(
    battery_power_w: float, sign: BatteryPowerSign | int
) -> float:
    """Return battery power with positive values representing discharge."""

    power = _require_finite(battery_power_w, "battery_power_w")
    if isinstance(sign, bool):
        raise ValueError("sign must be 1 or -1")
    try:
        normalized_sign = BatteryPowerSign(sign)
    except (TypeError, ValueError) as err:
        raise ValueError("sign must be 1 or -1") from err
    return power * int(normalized_sign)


def available_energy_kwh(
    capacity_kwh: float, soc_percent: float, reserve_soc_percent: float
) -> float:
    """Calculate usable energy remaining above the configured reserve."""

    capacity = _require_finite(capacity_kwh, "capacity_kwh", minimum=0.0)
    if capacity == 0:
        raise ValueError("capacity_kwh must be greater than zero")
    soc = _require_finite(soc_percent, "soc_percent", minimum=0.0, maximum=100.0)
    reserve = _require_finite(
        reserve_soc_percent,
        "reserve_soc_percent",
        minimum=0.0,
        maximum=100.0,
    )
    return capacity * max(soc - reserve, 0.0) / 100.0


def constant_power_runtime_hours(
    remaining_energy_kwh: float, discharge_power_w: float
) -> float | None:
    """Return constant-power runtime, or ``None`` for non-positive power."""

    energy = _require_finite(remaining_energy_kwh, "remaining_energy_kwh", minimum=0.0)
    power = _require_finite(discharge_power_w, "discharge_power_w")
    if power <= 0:
        return None
    return energy * 1000.0 / power


@dataclass(slots=True)
class EWMAStatistics:
    """Exponentially weighted online mean and variance."""

    mean: float = 0.0
    variance: float = 0.0
    effective_weight: float = 0.0
    sample_count: int = 0
    last_update: datetime | None = None

    def update(
        self,
        value: float,
        updated_at: datetime,
        *,
        alpha: float = PROFILE_EWMA_ALPHA,
    ) -> None:
        """Add a non-negative observation using a conventional EWMA update."""

        observation = _require_finite(value, "observation", minimum=0.0)
        timestamp = _require_aware(updated_at)
        smoothing = _require_finite(alpha, "alpha", minimum=0.0, maximum=1.0)
        if smoothing == 0:
            raise ValueError("alpha must be greater than zero")

        if self.sample_count == 0:
            self.mean = observation
            self.variance = 0.0
            self.effective_weight = 1.0
        else:
            delta = observation - self.mean
            self.mean += smoothing * delta
            self.variance = max(
                (1.0 - smoothing) * (self.variance + smoothing * delta * delta),
                0.0,
            )
            self.effective_weight = (1.0 - smoothing) * self.effective_weight + 1.0
        self.sample_count += 1
        if self.last_update is None or timestamp > self.last_update:
            self.last_update = timestamp

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible aggregate state."""

        return {
            "mean": self.mean,
            "variance": self.variance,
            "effective_weight": self.effective_weight,
            "sample_count": self.sample_count,
            "last_update": (
                self.last_update.isoformat() if self.last_update is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: object) -> Self:
        """Load and strictly validate aggregate state."""

        record = _require_mapping(data, "EWMA statistics")
        mean = _require_finite(record.get("mean"), "mean", minimum=0.0)
        variance = _require_finite(record.get("variance"), "variance", minimum=0.0)
        effective_weight = _require_finite(
            record.get("effective_weight"), "effective_weight", minimum=0.0
        )
        sample_count_value = record.get("sample_count")
        if (
            isinstance(sample_count_value, bool)
            or not isinstance(sample_count_value, int)
            or sample_count_value < 0
        ):
            raise ValueError("sample_count must be a non-negative integer")

        last_update_value = record.get("last_update")
        last_update = (
            None
            if last_update_value is None
            else _parse_datetime(last_update_value, "last_update")
        )
        if sample_count_value == 0:
            if (
                mean != 0
                or variance != 0
                or effective_weight != 0
                or last_update is not None
            ):
                raise ValueError("empty statistics have inconsistent state")
        else:
            expected_weight = (
                1.0 - (1.0 - PROFILE_EWMA_ALPHA) ** sample_count_value
            ) / PROFILE_EWMA_ALPHA
            if (
                effective_weight < 1
                or effective_weight > sample_count_value
                or not math.isclose(
                    effective_weight,
                    expected_weight,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
                or last_update is None
                or (sample_count_value == 1 and variance != 0)
            ):
                raise ValueError("populated statistics have inconsistent state")

        return cls(
            mean=mean,
            variance=variance,
            effective_weight=effective_weight,
            sample_count=sample_count_value,
            last_update=last_update,
        )


@dataclass(slots=True)
class TimeEWMA:
    """Time-based EWMA for transient current-condition smoothing."""

    value: float | None = None
    last_update: datetime | None = None

    def update(
        self,
        value: float,
        updated_at: datetime,
        *,
        time_constant: timedelta,
    ) -> float:
        """Smooth a non-negative observation using elapsed real time."""

        observation = _require_finite(value, "observation", minimum=0.0)
        timestamp = _require_aware(updated_at)
        tau_seconds = time_constant.total_seconds()
        if tau_seconds <= 0:
            raise ValueError("time_constant must be greater than zero")

        if self.value is None or self.last_update is None:
            self.value = observation
            self.last_update = timestamp
            return self.value

        elapsed_seconds = (timestamp - self.last_update).total_seconds()
        if elapsed_seconds <= 0:
            return self.value

        alpha = 1.0 - math.exp(-elapsed_seconds / tau_seconds)
        self.value += alpha * (observation - self.value)
        self.last_update = timestamp
        return self.value

    def reset(self) -> None:
        """Clear transient smoothing state."""

        self.value = None
        self.last_update = None


@dataclass(slots=True)
class ProfileCell(EWMAStatistics):
    """EWMA statistics for one local quarter-hour home-load slot."""


@dataclass(frozen=True, slots=True)
class ProfileEstimate:
    """A profile lookup and whether it came from the exact quarter-hour cell."""

    home_load_w: float | None
    exact: bool
    cell: ProfileCell | None = None


class ConsumptionProfile:
    """Home-load profile with 96 local quarter-hour cells shared by all days."""

    def __init__(
        self,
        timezone_name: str,
        *,
        cells: Sequence[ProfileCell] | None = None,
    ) -> None:
        if not isinstance(timezone_name, str) or not timezone_name:
            raise ValueError("timezone_name must be non-empty")
        try:
            timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as err:
            raise ValueError(f"unknown timezone: {timezone_name}") from err
        self.timezone_name = timezone_name
        self.timezone = timezone
        self.cells = self._prepare_cells(cells)

    @staticmethod
    def _prepare_cells(cells: Sequence[ProfileCell] | None) -> list[ProfileCell]:
        if cells is None:
            return [ProfileCell() for _ in range(SLOTS_PER_DAY)]
        if isinstance(cells, (str, bytes)) or len(cells) != SLOTS_PER_DAY:
            raise ValueError("profile must contain 96 cells")
        prepared = list(cells)
        if not all(isinstance(cell, ProfileCell) for cell in prepared):
            raise ValueError("profile contains an invalid cell")
        return prepared

    def slot_for(self, timestamp: datetime) -> int:
        """Map an aware timestamp to its configured local quarter-hour slot."""

        local = _require_aware(timestamp).astimezone(self.timezone)
        return (local.hour * 60 + local.minute) // SLOT_MINUTES

    def cell_at(self, timestamp: datetime) -> ProfileCell:
        """Return the exact profile cell for a timestamp."""

        return self.cells[self.slot_for(timestamp)]

    def update(self, timestamp: datetime, home_load_w: float) -> ProfileCell:
        """Learn a valid non-negative home-load observation."""

        cell = self.cell_at(timestamp)
        cell.update(home_load_w, timestamp)
        return cell

    def estimate_home_load(self, timestamp: datetime) -> ProfileEstimate:
        """Estimate home load from the matching slot or shared profile average.

        A missing exact slot uses the effective-weighted mean of every populated
        cell. Callers may use a current-condition fallback when no cells are
        learned.
        """

        exact_cell = self.cell_at(timestamp)
        if exact_cell.sample_count > 0:
            return ProfileEstimate(exact_cell.mean, True, exact_cell)

        populated = [cell for cell in self.cells if cell.sample_count > 0]
        total_weight = sum(cell.effective_weight for cell in populated)
        if total_weight <= 0:
            return ProfileEstimate(None, False)
        mean = (
            sum(cell.mean * cell.effective_weight for cell in populated) / total_weight
        )
        return ProfileEstimate(mean, False)

    def observed_cell_count(self) -> int:
        """Return the number of exact cells containing observations."""

        return sum(cell.sample_count > 0 for cell in self.cells)

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible profile state suitable for HA Store."""

        return {
            "timezone": self.timezone_name,
            "cells": [cell.to_dict() for cell in self.cells],
        }

    @staticmethod
    def _merge_legacy_cells(weekday: ProfileCell, weekend: ProfileCell) -> ProfileCell:
        """Combine legacy weekday and weekend aggregates for one shared slot."""

        populated = [cell for cell in (weekday, weekend) if cell.sample_count > 0]
        if not populated:
            return ProfileCell()

        total_weight = sum(cell.effective_weight for cell in populated)
        mean = (
            sum(cell.mean * cell.effective_weight for cell in populated) / total_weight
        )
        variance = (
            sum(
                cell.effective_weight * (cell.variance + (cell.mean - mean) ** 2)
                for cell in populated
            )
            / total_weight
        )
        sample_count = sum(cell.sample_count for cell in populated)
        effective_weight = (
            1.0 - (1.0 - PROFILE_EWMA_ALPHA) ** sample_count
        ) / PROFILE_EWMA_ALPHA
        last_updates = [
            cell.last_update for cell in populated if cell.last_update is not None
        ]
        return ProfileCell(
            mean=mean,
            variance=variance,
            effective_weight=effective_weight,
            sample_count=sample_count,
            last_update=max(last_updates),
        )

    @classmethod
    def from_dict(cls, data: object) -> ConsumptionProfile:
        """Load and strictly validate a serialized profile."""

        record = _require_mapping(data, "profile")
        timezone_name = record.get("timezone")
        if not isinstance(timezone_name, str):
            raise ValueError("profile timezone must be a string")

        raw_cells = record.get("cells")
        if isinstance(raw_cells, Sequence) and not isinstance(raw_cells, (str, bytes)):
            if len(raw_cells) != SLOTS_PER_DAY:
                raise ValueError("profile must contain 96 cells")
            return cls(
                timezone_name, cells=[ProfileCell.from_dict(cell) for cell in raw_cells]
            )

        legacy_cells: list[list[ProfileCell]] = []
        for day_type in ("weekday", "weekend"):
            raw_legacy_cells = record.get(day_type)
            if (
                not isinstance(raw_legacy_cells, Sequence)
                or isinstance(raw_legacy_cells, (str, bytes))
                or len(raw_legacy_cells) != SLOTS_PER_DAY
            ):
                raise ValueError("profile must contain 96 cells")
            legacy_cells.append(
                [ProfileCell.from_dict(cell) for cell in raw_legacy_cells]
            )

        weekday_cells, weekend_cells = legacy_cells
        return cls(
            timezone_name,
            cells=[
                cls._merge_legacy_cells(weekday, weekend)
                for weekday, weekend in zip(weekday_cells, weekend_cells, strict=True)
            ],
        )


@dataclass(slots=True)
class BatteryShare:
    """Learn the ratio between battery discharge and measured home load."""

    statistics: EWMAStatistics = field(default_factory=EWMAStatistics)

    @property
    def value(self) -> float:
        """Return a learned ratio, or the neutral default until it is credible."""

        if self.statistics.sample_count < BATTERY_SHARE_MIN_SAMPLES:
            return 1.0
        return min(
            max(self.statistics.mean, BATTERY_SHARE_MIN_RATIO),
            BATTERY_SHARE_MAX_RATIO,
        )

    @property
    def forecast_multiplier(self) -> float:
        """Scale full-load discharge without projecting other supplies forward.

        A ratio below one can mean PV/grid is supplying part of the home, not
        that the battery can deliver the whole load using less energy. Runtime
        assumes full-load discharge without future generation. Keep the observed
        ratio for diagnostics/storage, but never discount future demand with it.
        """
        return max(1.0, self.value)

    def update(
        self,
        discharge_power_w: float,
        home_load_w: float,
        updated_at: datetime,
    ) -> bool:
        """Learn a clamped ratio from an active-discharge observation."""

        discharge = _require_finite(discharge_power_w, "discharge_power_w", minimum=0.0)
        home_load = _require_finite(home_load_w, "home_load_w", minimum=0.0)
        _require_aware(updated_at)
        if discharge <= 0 or home_load < BATTERY_SHARE_MIN_HOME_LOAD_W:
            return False
        ratio = min(
            max(discharge / home_load, BATTERY_SHARE_MIN_RATIO),
            BATTERY_SHARE_MAX_RATIO,
        )
        self.statistics.update(ratio, updated_at)
        return True

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible aggregate state."""

        return self.statistics.to_dict()

    @classmethod
    def from_dict(cls, data: object) -> BatteryShare:
        """Load battery-share aggregate state."""

        statistics = EWMAStatistics.from_dict(data)
        if statistics.sample_count > 0 and not (
            BATTERY_SHARE_MIN_RATIO <= statistics.mean <= BATTERY_SHARE_MAX_RATIO
        ):
            raise ValueError("battery-share mean is outside the allowed range")
        return cls(statistics)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Validated model settings for one battery."""

    capacity_kwh: float
    reserve_soc_percent: float
    timezone_name: str
    battery_power_sign: BatteryPowerSign | int = BatteryPowerSign.POSITIVE_DISCHARGE
    discharge_threshold_w: float = 50.0

    def __post_init__(self) -> None:
        capacity = _require_finite(self.capacity_kwh, "capacity_kwh", minimum=0.0)
        if capacity == 0:
            raise ValueError("capacity_kwh must be greater than zero")
        reserve = _require_finite(
            self.reserve_soc_percent,
            "reserve_soc_percent",
            minimum=0.0,
            maximum=99.0,
        )
        threshold = _require_finite(
            self.discharge_threshold_w, "discharge_threshold_w", minimum=0.0
        )
        if isinstance(self.battery_power_sign, bool):
            raise ValueError("battery_power_sign must be 1 or -1")
        try:
            sign = BatteryPowerSign(self.battery_power_sign)
        except (TypeError, ValueError) as err:
            raise ValueError("battery_power_sign must be 1 or -1") from err
        if not isinstance(self.timezone_name, str) or not self.timezone_name:
            raise ValueError("timezone_name must be non-empty")
        try:
            ZoneInfo(self.timezone_name)
        except ZoneInfoNotFoundError as err:
            raise ValueError(f"unknown timezone: {self.timezone_name}") from err

        object.__setattr__(self, "capacity_kwh", capacity)
        object.__setattr__(self, "reserve_soc_percent", reserve)
        object.__setattr__(self, "discharge_threshold_w", threshold)
        object.__setattr__(self, "battery_power_sign", sign)


@dataclass(frozen=True, slots=True)
class PredictionInput:
    """Current source readings used for one forecast."""

    timestamp: datetime
    soc_percent: float | None
    home_load_w: float | None
    battery_power_w: float | None


@dataclass(frozen=True, slots=True)
class HomeLoadInterval:
    """A constant-power forecast interval on the UTC timeline."""

    start: datetime
    end: datetime
    power_w: float


@dataclass(frozen=True, slots=True)
class HomeLoadForecast:
    """One demand snapshot shared by the dashboard and downstream estimates."""

    start: datetime
    intervals: tuple[HomeLoadInterval, ...] = ()

    def energy_until(self, end: datetime) -> float | None:
        """Integrate the forecast through the given time, including partial steps."""
        end = _require_aware(end, "end").astimezone(UTC)
        if end <= self.start:
            return 0.0
        if not self.intervals or end > self.intervals[-1].end:
            return None
        return math.fsum(
            interval.power_w
            * (min(end, interval.end) - interval.start).total_seconds()
            / 3_600_000
            for interval in self.intervals
            if interval.start < end
        )


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Complete prediction and diagnostic output for coordinator consumers."""

    status: PredictionStatus
    confidence: PredictionConfidence
    depletion_time: datetime | None
    runtime_hours: float | None
    coverage_percent: float
    average_discharge_w: float | None
    used_fallback: bool
    remaining_home_energy_today_kwh: float | None = None
    remaining_home_energy_until_sunset_kwh: float | None = None
    home_load_w: float | None = None
    home_load_forecast: HomeLoadForecast | None = None
    battery_soc_forecast: tuple[tuple[datetime, float], ...] = ()


class BatteryRuntimeModel:
    """Own learned aggregates, recent smoothing, and runtime forecasts."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        profile: ConsumptionProfile | None = None,
        battery_share: BatteryShare | None = None,
    ) -> None:
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be ModelConfig")
        self.config = config
        self.profile = profile or ConsumptionProfile(config.timezone_name)
        if self.profile.timezone_name != config.timezone_name:
            raise ValueError("profile timezone does not match model configuration")
        self.battery_share = battery_share or BatteryShare()
        self._recent_home_load = TimeEWMA()
        self._recent_discharge = TimeEWMA()
        self._load_adjustment = TimeEWMA()
        self.last_sample: datetime | None = None

    def update_current_conditions(
        self,
        timestamp: datetime,
        home_load_w: float | None,
        battery_power_w: float | None,
    ) -> bool:
        """Update recent-condition smoothing without changing profile cells.

        Discharge smoothing is scoped to one active discharge session. A valid
        idle or charging reading ends that session so its zero-normalized power
        cannot dilute the first reading when discharge starts again.
        Household smoothing continues without battery power. Return whether
        both inputs were valid.
        """

        timestamp = _require_aware(timestamp)
        home_load = _source_number(home_load_w, minimum=0.0)
        battery_power = _source_number(battery_power_w)
        if home_load is None:
            self._recent_home_load.reset()
            self._recent_discharge.reset()
            self._load_adjustment.reset()
            return False

        if battery_power is None:
            self._recent_discharge.reset()
        else:
            discharge = normalize_discharge_power(
                battery_power, self.config.battery_power_sign
            )
            if discharge > self.config.discharge_threshold_w:
                self._recent_discharge.update(
                    discharge,
                    timestamp,
                    time_constant=CURRENT_DISCHARGE_TIME_CONSTANT,
                )
            else:
                self._recent_discharge.reset()

        recent_home = self._recent_home_load.update(
            home_load,
            timestamp,
            time_constant=CURRENT_LOAD_TIME_CONSTANT,
        )
        expected = self.profile.estimate_home_load(timestamp)
        if expected.home_load_w is not None and expected.home_load_w > 0:
            raw_adjustment = min(
                max(
                    recent_home / expected.home_load_w,
                    CURRENT_ADJUSTMENT_MIN,
                ),
                CURRENT_ADJUSTMENT_MAX,
            )
            if self._load_adjustment.last_update is None:
                self._load_adjustment.value = 1.0
                self._load_adjustment.last_update = timestamp
            else:
                self._load_adjustment.update(
                    raw_adjustment,
                    timestamp,
                    time_constant=LOAD_ADJUSTMENT_TIME_CONSTANT,
                )
        else:
            self._load_adjustment.reset()
        return battery_power is not None

    def observe(
        self,
        timestamp: datetime,
        home_load_w: float | None,
        battery_power_w: float | None,
    ) -> bool:
        """Learn one live or Recorder aggregate observation.

        A valid home-load value is useful even if battery power is unavailable.
        Battery-share learning occurs only above the configured discharge
        threshold. Invalid source values are ignored and never reach aggregates.
        Historical observations never affect transient current-condition state.
        """

        timestamp = _require_aware(timestamp)
        home_load = _source_number(home_load_w, minimum=0.0)
        battery_power = _source_number(battery_power_w)
        if home_load is None:
            return False

        self.profile.update(timestamp, home_load)
        if battery_power is not None:
            discharge = normalize_discharge_power(
                battery_power, self.config.battery_power_sign
            )
            if discharge > self.config.discharge_threshold_w:
                self.battery_share.update(discharge, home_load, timestamp)
        if self.last_sample is None or timestamp > self.last_sample:
            self.last_sample = timestamp
        return True

    def estimate_energy_kwh(self, start: datetime, end: datetime) -> float | None:
        """Estimate household energy from the same demand forecast as runtime."""
        start = _require_aware(start, "start").astimezone(UTC)
        end = _require_aware(end, "end").astimezone(UTC)
        if end <= start:
            return 0.0
        horizon = max(end, start + timedelta(hours=MAX_FORECAST_HOURS))
        return self.forecast_home_load(start, horizon).energy_until(end)

    def forecast_home_load(
        self, start: datetime, end: datetime | None = None
    ) -> HomeLoadForecast:
        """Forecast adjusted household demand without requiring battery readings."""
        start = _require_aware(start, "start").astimezone(UTC)
        end = (
            _require_aware(end, "end").astimezone(UTC)
            if end is not None
            else start + timedelta(hours=MAX_FORECAST_HOURS)
        )
        intervals: list[HomeLoadInterval] = []
        cursor = start
        adjustment = self._load_adjustment.value or 1.0
        taper_duration = timedelta(hours=CURRENT_ADJUSTMENT_HORIZON_HOURS)
        taper_end = start + taper_duration
        estimates: dict[int, float] = {}
        while cursor < end:
            local = cursor.astimezone(self.profile.timezone)
            slot_end = cursor + timedelta(
                minutes=SLOT_MINUTES - local.minute % SLOT_MINUTES,
                seconds=-local.second,
                microseconds=-local.microsecond,
            )
            slot = self.profile.slot_for(cursor)
            if slot not in estimates:
                power = self.profile.estimate_home_load(cursor).home_load_w
                if power is None:
                    return HomeLoadForecast(start)
                estimates[slot] = power
            interval_end = min(slot_end, end)
            power = estimates[slot]
            if cursor < taper_end and adjustment != 1.0:
                interval_end = min(interval_end, cursor + FORECAST_STEP, taper_end)
                # The midpoint gives the interval's mean for a linear taper.
                midpoint = cursor + (interval_end - cursor) / 2
                power *= 1.0 + (adjustment - 1.0) * (
                    (taper_end - midpoint) / taper_duration
                )
            intervals.append(HomeLoadInterval(cursor, interval_end, power))
            cursor = interval_end
        return HomeLoadForecast(start, tuple(intervals))

    def predict(
        self,
        inputs: PredictionInput,
        *,
        home_load_forecast: HomeLoadForecast | None = None,
    ) -> PredictionResult:
        """Predict reserve depletion from validated current source readings."""

        if not isinstance(inputs, PredictionInput):
            raise TypeError("inputs must be PredictionInput")
        now = _require_aware(inputs.timestamp)
        soc = _source_number(inputs.soc_percent, minimum=0.0, maximum=100.0)
        home_load = _source_number(inputs.home_load_w, minimum=0.0)
        battery_power = _source_number(inputs.battery_power_w)
        if soc is None or home_load is None or battery_power is None:
            return self._empty_result(PredictionStatus.SOURCE_UNAVAILABLE)

        discharge = normalize_discharge_power(
            battery_power, self.config.battery_power_sign
        )
        operating_status: PredictionStatus | None = None
        if discharge < -self.config.discharge_threshold_w:
            operating_status = PredictionStatus.CHARGING
        elif discharge <= self.config.discharge_threshold_w:
            operating_status = PredictionStatus.IDLE

        remaining_energy = available_energy_kwh(
            self.config.capacity_kwh,
            soc,
            self.config.reserve_soc_percent,
        )
        if operating_status is None:
            starting_discharge = (
                self._recent_discharge.value
                if self._recent_discharge.value is not None
                else discharge
            )
        else:
            current_home_load = (
                self._recent_home_load.value
                if self._recent_home_load.value is not None
                else home_load
            )
            starting_discharge = (
                current_home_load * self.battery_share.forecast_multiplier
            )
        if remaining_energy == 0:
            return PredictionResult(
                status=operating_status or PredictionStatus.DISCHARGING,
                confidence=PredictionConfidence.LOW,
                depletion_time=now,
                runtime_hours=0.0,
                coverage_percent=0.0,
                average_discharge_w=None,
                used_fallback=False,
                battery_soc_forecast=((now, soc),),
            )

        if self.profile.observed_cell_count() < MIN_PROFILE_CELLS:
            result = self._constant_power_forecast(
                now, soc, remaining_energy, starting_discharge
            )
        else:
            result = self._profile_forecast(
                now,
                soc,
                remaining_energy,
                starting_discharge,
                discharge if operating_status is None else starting_discharge,
                home_load_forecast or self.forecast_home_load(now),
            )
        if (
            operating_status is not None
            and result.status is not PredictionStatus.BEYOND_HORIZON
        ):
            return replace(result, status=operating_status)
        return result

    @staticmethod
    def _empty_result(status: PredictionStatus) -> PredictionResult:
        return PredictionResult(
            status=status,
            confidence=PredictionConfidence.LOW,
            depletion_time=None,
            runtime_hours=None,
            coverage_percent=0.0,
            average_discharge_w=None,
            used_fallback=False,
        )

    def _constant_power_forecast(
        self,
        now: datetime,
        soc: float,
        remaining_energy_kwh: float,
        discharge_w: float,
    ) -> PredictionResult:
        runtime = constant_power_runtime_hours(remaining_energy_kwh, discharge_w)
        if runtime is None or runtime > MAX_FORECAST_HOURS:
            average = discharge_w if discharge_w > 0 else None
            horizon = _timeline_add(now, timedelta(hours=MAX_FORECAST_HOURS))
            remaining = (
                remaining_energy_kwh - (average or 0) * MAX_FORECAST_HOURS / 1000
            )
            return PredictionResult(
                status=PredictionStatus.BEYOND_HORIZON,
                confidence=PredictionConfidence.LOW,
                depletion_time=None,
                runtime_hours=None,
                coverage_percent=self._coverage_for(now, MAX_FORECAST_HOURS),
                average_discharge_w=average,
                used_fallback=True,
                battery_soc_forecast=(
                    (now, soc),
                    (horizon, self._soc_at_energy(remaining)),
                ),
            )
        depletion_time = _timeline_add(now, timedelta(hours=runtime))
        return PredictionResult(
            status=PredictionStatus.LEARNING,
            confidence=PredictionConfidence.LOW,
            depletion_time=depletion_time,
            runtime_hours=runtime,
            coverage_percent=self._coverage_for(now, runtime),
            average_discharge_w=discharge_w,
            used_fallback=True,
            battery_soc_forecast=(
                (now, soc),
                (depletion_time, self.config.reserve_soc_percent),
            ),
        )

    def _soc_at_energy(self, energy_above_reserve_kwh: float) -> float:
        return self.config.reserve_soc_percent + (
            max(energy_above_reserve_kwh, 0.0) / self.config.capacity_kwh * 100.0
        )

    def _profile_forecast(
        self,
        now: datetime,
        soc: float,
        remaining_energy_kwh: float,
        recent_discharge_w: float,
        current_discharge_w: float,
        home_load_forecast: HomeLoadForecast,
    ) -> PredictionResult:
        share = self.battery_share.forecast_multiplier
        expected_now = self.profile.estimate_home_load(now)
        if expected_now.home_load_w is not None and expected_now.home_load_w > 0:
            expected_current_discharge = expected_now.home_load_w * share
        else:
            expected_current_discharge = recent_discharge_w

        cumulative_energy = 0.0
        elapsed_hours = 0.0
        exact_hours = 0.0
        effective_weight_sum = 0.0
        variation_sum = 0.0
        depletion_time = None
        soc_forecast = [(now, soc)]
        for interval in home_load_forecast.intervals:
            hours = (interval.end - interval.start).total_seconds() / 3600
            discharge_kw = interval.power_w * share / 1000.0
            remaining = remaining_energy_kwh - cumulative_energy
            energy_at_end = cumulative_energy + discharge_kw * hours
            # Summing interval energy can leave an exact horizon hit a few
            # floating-point rounding increments short of reserve.
            reaches_reserve = discharge_kw > 0 and (
                energy_at_end >= remaining_energy_kwh
                or math.isclose(energy_at_end, remaining_energy_kwh, rel_tol=1e-12)
            )
            if reaches_reserve:
                hours = min(hours, remaining / discharge_kw)
                depletion_time = _timeline_add(
                    now, timedelta(hours=elapsed_hours + hours)
                )

            cell = self.profile.cell_at(interval.start)
            if cell.sample_count > 0:
                exact_hours += hours
                effective_weight_sum += cell.effective_weight * hours
                if cell.mean > 0:
                    variation_sum += hours * min(
                        math.sqrt(cell.variance) / cell.mean,
                        CONFIDENCE_MAX_COEFFICIENT_OF_VARIATION,
                    )
                elif cell.variance > 0:
                    variation_sum += hours * CONFIDENCE_MAX_COEFFICIENT_OF_VARIATION

            cumulative_energy += discharge_kw * hours
            elapsed_hours += hours
            if reaches_reserve:
                soc_forecast.append((depletion_time, self.config.reserve_soc_percent))
                break
            soc_forecast.append(
                (
                    interval.end,
                    self._soc_at_energy(remaining_energy_kwh - cumulative_energy),
                )
            )

        coverage = exact_hours / elapsed_hours if elapsed_hours else 0.0
        confidence = self._classify_confidence(
            coverage,
            effective_weight_sum / exact_hours if exact_hours else 0.0,
            variation_sum / exact_hours if exact_hours else 1.0,
            current_discharge_w,
            expected_current_discharge,
        )
        return PredictionResult(
            status=(
                PredictionStatus.DISCHARGING
                if depletion_time is not None
                else PredictionStatus.BEYOND_HORIZON
            ),
            confidence=confidence,
            depletion_time=depletion_time,
            runtime_hours=elapsed_hours if depletion_time is not None else None,
            coverage_percent=coverage * 100.0,
            average_discharge_w=(
                cumulative_energy * 1000.0 / elapsed_hours if elapsed_hours else 0.0
            ),
            used_fallback=False,
            battery_soc_forecast=tuple(soc_forecast),
        )

    def _coverage_for(self, now: datetime, runtime_hours: float) -> float:
        if runtime_hours <= 0:
            return 0.0
        steps = max(1, math.ceil(runtime_hours / FORECAST_STEP_HOURS))
        exact = 0
        for step in range(steps):
            midpoint = _timeline_add(
                now,
                timedelta(hours=(step + 0.5) * FORECAST_STEP_HOURS),
            )
            exact += self.profile.estimate_home_load(midpoint).exact
        return exact / steps * 100.0

    @staticmethod
    def _classify_confidence(
        coverage: float,
        average_effective_weight: float,
        average_coefficient_of_variation: float,
        current_discharge_w: float,
        expected_discharge_w: float,
    ) -> PredictionConfidence:
        coverage = min(max(coverage, 0.0), 1.0)
        sample_quality = min(
            max(average_effective_weight, 0.0) / CONFIDENCE_FULL_EFFECTIVE_WEIGHT,
            1.0,
        )
        variability_quality = 1.0 - min(
            max(average_coefficient_of_variation, 0.0)
            / CONFIDENCE_MAX_COEFFICIENT_OF_VARIATION,
            1.0,
        )
        denominator = max(current_discharge_w, expected_discharge_w, 1.0)
        agreement_quality = 1.0 - min(
            abs(current_discharge_w - expected_discharge_w) / denominator,
            1.0,
        )
        score = (
            0.40 * coverage
            + 0.25 * sample_quality
            + 0.20 * variability_quality
            + 0.15 * agreement_quality
        )
        if coverage >= CONFIDENCE_HIGH_COVERAGE and score >= CONFIDENCE_HIGH_SCORE:
            return PredictionConfidence.HIGH
        if coverage >= CONFIDENCE_MEDIUM_COVERAGE and score >= CONFIDENCE_MEDIUM_SCORE:
            return PredictionConfidence.MEDIUM
        return PredictionConfidence.LOW

    def to_dict(self) -> dict[str, object]:
        """Serialize learned model aggregates for a versioned Store record."""

        return {
            "version": MODEL_SCHEMA_VERSION,
            "profile": self.profile.to_dict(),
            "battery_share": self.battery_share.to_dict(),
            "last_sample": (
                self.last_sample.isoformat() if self.last_sample is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, config: ModelConfig, data: object) -> BatteryRuntimeModel:
        """Restore learned aggregates, rejecting malformed/incompatible data."""

        record = _require_mapping(data, "model")
        version = record.get("version")
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version not in (1, MODEL_SCHEMA_VERSION)
        ):
            raise ValueError("unsupported model schema version")
        profile = ConsumptionProfile.from_dict(record.get("profile"))
        if profile.timezone_name != config.timezone_name:
            raise ValueError("stored profile timezone does not match configuration")
        battery_share = BatteryShare.from_dict(record.get("battery_share"))
        model = cls(config, profile=profile, battery_share=battery_share)
        last_sample_value = record.get("last_sample")
        model.last_sample = (
            None
            if last_sample_value is None
            else _parse_datetime(last_sample_value, "last_sample")
        )
        return model


__all__ = [
    "BATTERY_SHARE_MAX_RATIO",
    "BATTERY_SHARE_MIN_RATIO",
    "CONFIDENCE_HIGH_COVERAGE",
    "CONFIDENCE_HIGH_SCORE",
    "CONFIDENCE_MEDIUM_COVERAGE",
    "CONFIDENCE_MEDIUM_SCORE",
    "MAX_FORECAST_HOURS",
    "MODEL_SCHEMA_VERSION",
    "SLOTS_PER_DAY",
    "BatteryPowerSign",
    "BatteryRuntimeModel",
    "BatteryShare",
    "ConsumptionProfile",
    "EWMAStatistics",
    "ModelConfig",
    "PredictionConfidence",
    "PredictionInput",
    "PredictionResult",
    "PredictionStatus",
    "ProfileCell",
    "ProfileEstimate",
    "available_energy_kwh",
    "constant_power_runtime_hours",
    "normalize_discharge_power",
    "power_to_watts",
]

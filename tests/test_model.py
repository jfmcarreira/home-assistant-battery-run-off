"""Tests for the pure battery runtime prediction model."""

import math
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from custom_components.battery_runtime.model import (
    BATTERY_SHARE_MAX_RATIO,
    BatteryPowerSign,
    BatteryRuntimeModel,
    BatteryShare,
    ConsumptionProfile,
    EWMAStatistics,
    ModelConfig,
    PredictionConfidence,
    PredictionInput,
    PredictionStatus,
    ProfileCell,
    available_energy_kwh,
    constant_power_runtime_hours,
    normalize_discharge_power,
    power_to_watts,
)

UTC_NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


def _config(
    *,
    capacity_kwh: float = 10.0,
    reserve_soc_percent: float = 0.0,
    timezone_name: str = "UTC",
    battery_power_sign: BatteryPowerSign = BatteryPowerSign.POSITIVE_DISCHARGE,
    discharge_threshold_w: float = 50.0,
) -> ModelConfig:
    return ModelConfig(
        capacity_kwh=capacity_kwh,
        reserve_soc_percent=reserve_soc_percent,
        timezone_name=timezone_name,
        battery_power_sign=battery_power_sign,
        discharge_threshold_w=discharge_threshold_w,
    )


def _fill_cells(cells: list[ProfileCell], value: float, *, samples: int = 12) -> None:
    for cell in cells:
        for sample in range(samples):
            cell.update(value, UTC_NOW + timedelta(days=sample))


def _profile(
    *,
    timezone_name: str = "UTC",
    home_load_w: float = 1000.0,
    samples: int = 12,
) -> ConsumptionProfile:
    profile = ConsumptionProfile(timezone_name)
    _fill_cells(profile.cells, home_load_w, samples=samples)
    return profile


def _predict(
    model: BatteryRuntimeModel,
    *,
    timestamp: datetime = UTC_NOW,
    soc_percent: float | None = 100.0,
    home_load_w: float | None = 1000.0,
    battery_power_w: float | None = 1000.0,
):
    return model.predict(
        PredictionInput(
            timestamp=timestamp,
            soc_percent=soc_percent,
            home_load_w=home_load_w,
            battery_power_w=battery_power_w,
        )
    )


@pytest.mark.parametrize("hours", [0, -1, 2.5, 6])
def test_household_energy_constant_and_empty_intervals(hours: float) -> None:
    model = BatteryRuntimeModel(_config(), profile=_profile())
    assert model.estimate_energy_kwh(
        UTC_NOW, UTC_NOW + timedelta(hours=hours)
    ) == pytest.approx(max(hours, 0))


def test_household_energy_partial_slots_and_weighted_fallback() -> None:
    model = BatteryRuntimeModel(_config())
    model.observe(UTC_NOW, 1000, None)
    model.observe(UTC_NOW + timedelta(minutes=15), 2000, None)
    # 5 minutes at 1 kW, 15 at 2 kW, then 5 at the 1.5 kW shared mean.
    assert model.estimate_energy_kwh(
        UTC_NOW + timedelta(minutes=10), UTC_NOW + timedelta(minutes=35)
    ) == pytest.approx(1 / 12 + 0.5 + 0.125)


@pytest.mark.parametrize("current", [None, 0, 1000, float("nan"), -1])
def test_household_energy_empty_profile_has_no_current_power_fallback(current) -> None:
    model = BatteryRuntimeModel(_config())
    model.update_current_conditions(UTC_NOW, current, None)
    assert model.estimate_energy_kwh(UTC_NOW, UTC_NOW + timedelta(hours=1)) is None
    assert model.estimate_energy_kwh(UTC_NOW, UTC_NOW) == 0


@pytest.mark.parametrize("naive_start", [True, False])
def test_household_energy_rejects_naive_endpoints(naive_start: bool) -> None:
    model = BatteryRuntimeModel(_config())
    naive = UTC_NOW.replace(tzinfo=None)
    with pytest.raises(ValueError, match="timezone-aware"):
        model.estimate_energy_kwh(
            naive if naive_start else UTC_NOW,
            UTC_NOW if naive_start else naive,
        )


@pytest.mark.parametrize(("month", "day", "hours"), [(3, 29, 23), (10, 25, 25)])
def test_household_energy_dst_days_and_variable_repeated_slots(
    month: int, day: int, hours: int
) -> None:
    zone = ZoneInfo("Europe/Lisbon")
    start = datetime(2026, month, day, tzinfo=zone)
    end = start + timedelta(days=1)
    profile = _profile(timezone_name=zone.key)
    model = BatteryRuntimeModel(_config(timezone_name=zone.key), profile=profile)
    assert model.estimate_energy_kwh(start, end) == pytest.approx(hours)
    # Local 01:00-02:00 is skipped in spring and repeated in autumn.
    for slot in range(4, 8):
        profile.cells[slot].mean = 2000
    assert model.estimate_energy_kwh(start, end) == pytest.approx(
        hours + (2 if month == 10 else 0)
    )


def test_household_energy_dst_fold_ordering_and_fractional_seconds() -> None:
    zone = ZoneInfo("Europe/Lisbon")
    model = BatteryRuntimeModel(
        _config(timezone_name=zone.key), profile=_profile(timezone_name=zone.key)
    )
    start = datetime(2026, 10, 25, 1, 50, tzinfo=zone, fold=0)
    end = datetime(2026, 10, 25, 1, 10, tzinfo=zone, fold=1)
    assert model.estimate_energy_kwh(start, end) == pytest.approx(1 / 3)
    assert model.estimate_energy_kwh(end, start) == 0
    start = UTC_NOW + timedelta(minutes=14, seconds=59, microseconds=500000)
    assert model.estimate_energy_kwh(start, start + timedelta(seconds=1)) == (
        pytest.approx(1 / 3600)
    )


@pytest.mark.parametrize(
    ("current", "target"),
    [(2000, 1.6), (0, 0.6), (None, 1), (-1, 1), (float("inf"), 1)],
)
def test_household_adjustment_is_bounded_decaying_and_battery_independent(
    current, target: float
) -> None:
    model = BatteryRuntimeModel(_config(capacity_kwh=2), profile=_profile())
    with_battery = BatteryRuntimeModel(_config(capacity_kwh=2), profile=_profile())
    for minute in range(121):
        now = UTC_NOW + timedelta(minutes=minute)
        model.update_current_conditions(now, current, None)
        with_battery.update_current_conditions(now, current, 1200)
    forecast = model.forecast_home_load(now)
    assert forecast == with_battery.forecast_home_load(now)
    end = now + timedelta(hours=2)
    stored = model.to_dict()
    assert forecast.energy_until(end) == pytest.approx(
        2 + (target - 1) * 0.25, abs=0.001
    )
    assert model.estimate_energy_kwh(now, end) == forecast.energy_until(end)
    assert model.to_dict() == stored

    model.update_current_conditions(now + timedelta(minutes=1), None, None)
    assert model.estimate_energy_kwh(now + timedelta(minutes=1), end) == pytest.approx(
        2 - 1 / 60
    )


def test_household_adjustment_partial_horizon_and_zero_profile() -> None:
    model = BatteryRuntimeModel(_config(), profile=_profile())
    model._load_adjustment.value = 1.6
    # First quarter-hour plus half of the 15:00-20:00 forecast interval.
    assert model.estimate_energy_kwh(
        UTC_NOW, UTC_NOW + timedelta(minutes=17, seconds=30)
    ) == pytest.approx(0.25 * 1.45 + 2.5 / 60 * 1.25)
    zero = BatteryRuntimeModel(_config(), profile=_profile(home_load_w=0))
    zero.update_current_conditions(UTC_NOW, 2000, None)
    assert zero.estimate_energy_kwh(UTC_NOW, UTC_NOW + timedelta(hours=2)) == 0


def test_battery_depletion_and_soc_use_the_shared_household_curve() -> None:
    model = BatteryRuntimeModel(
        _config(capacity_kwh=2, reserve_soc_percent=20), profile=_profile()
    )
    for _ in range(3):
        model.battery_share.update(1250, 1000, UTC_NOW)
    model._load_adjustment.value = 1.6
    now = UTC_NOW + timedelta(minutes=13)
    demand = model.forecast_home_load(now)
    result = model.predict(
        PredictionInput(now, 30, 2000, 2000), home_load_forecast=demand
    )
    assert result.depletion_time is not None
    assert demand.energy_until(result.depletion_time) == pytest.approx(0.2 / 1.25)
    assert result.battery_soc_forecast[0] == (now, 30)
    assert result.battery_soc_forecast[-1] == (result.depletion_time, 20)
    for timestamp, soc in result.battery_soc_forecast:
        assert soc == pytest.approx(
            30 - demand.energy_until(timestamp) * 1.25 / 2 * 100
        )


def test_energy_power_and_sign_formulas() -> None:
    """Core formulas validate units, reserve, and both sign conventions."""

    assert available_energy_kwh(13.5, 80, 20) == pytest.approx(8.1)
    assert available_energy_kwh(10, 10, 20) == 0
    assert constant_power_runtime_hours(2.5, 1000) == 2.5
    assert constant_power_runtime_hours(2.5, 0) is None
    assert normalize_discharge_power(850, 1) == 850
    assert normalize_discharge_power(-850, -1) == 850
    assert power_to_watts(1000, "W") == power_to_watts(1, "kW")


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: available_energy_kwh(0, 50, 10), "greater than zero"),
        (lambda: available_energy_kwh(10, math.nan, 10), "finite"),
        (lambda: normalize_discharge_power(100, 0), "1 or -1"),
        (lambda: power_to_watts(1, "MW"), "W or kW"),
        (lambda: ModelConfig(10, 100, "UTC"), "at most 99"),
        (lambda: ModelConfig(10, 10, "Not/AZone"), "unknown timezone"),
    ],
)
def test_numeric_configuration_validation(call, match: str) -> None:
    """Invalid and non-finite numeric configuration fails explicitly."""

    with pytest.raises(ValueError, match=match):
        call()


def test_ewma_tracks_mean_variance_weight_count_and_timestamp() -> None:
    """Profile cell updates use the documented conventional EWMA formulas."""

    cell = ProfileCell()
    cell.update(100, UTC_NOW)
    cell.update(200, UTC_NOW + timedelta(minutes=5))

    assert cell.mean == pytest.approx(120)
    assert cell.variance == pytest.approx(1600)
    assert cell.effective_weight == pytest.approx(1.8)
    assert cell.sample_count == 2
    assert cell.last_update == UTC_NOW + timedelta(minutes=5)


@pytest.mark.parametrize(
    "serialized",
    [
        {
            "mean": 1.0,
            "variance": 0.0,
            "effective_weight": 0.0,
            "sample_count": 0,
            "last_update": None,
        },
        {
            "mean": 0.0,
            "variance": 1.0,
            "effective_weight": 0.0,
            "sample_count": 0,
            "last_update": None,
        },
        {
            "mean": 0.0,
            "variance": 0.0,
            "effective_weight": 1.0,
            "sample_count": 0,
            "last_update": None,
        },
        {
            "mean": 100.0,
            "variance": 0.0,
            "effective_weight": 0.5,
            "sample_count": 1,
            "last_update": UTC_NOW.isoformat(),
        },
        {
            "mean": 100.0,
            "variance": 0.0,
            "effective_weight": 3.0,
            "sample_count": 2,
            "last_update": UTC_NOW.isoformat(),
        },
        {
            "mean": 100.0,
            "variance": 0.0,
            "effective_weight": 1.7,
            "sample_count": 2,
            "last_update": UTC_NOW.isoformat(),
        },
        {
            "mean": 100.0,
            "variance": 1.0,
            "effective_weight": 1.0,
            "sample_count": 1,
            "last_update": UTC_NOW.isoformat(),
        },
    ],
)
def test_ewma_deserialization_rejects_inconsistent_cross_fields(
    serialized: dict[str, object],
) -> None:
    """Stored EWMA fields must describe a state reachable by updates."""

    with pytest.raises(ValueError, match="inconsistent state"):
        EWMAStatistics.from_dict(serialized)


def test_profile_shares_local_slots_across_all_days() -> None:
    """The same local quarter-hour shares history regardless of the day."""

    profile = ConsumptionProfile("Europe/Lisbon")
    monday = datetime(2026, 1, 5, 9, 14, tzinfo=ZoneInfo("Europe/Lisbon"))
    saturday = datetime(2026, 1, 10, 9, 14, tzinfo=ZoneInfo("Europe/Lisbon"))
    profile.update(monday, 500)

    assert profile.slot_for(monday) == 36
    assert profile.slot_for(saturday) == 36
    assert profile.estimate_home_load(monday).home_load_w == 500
    assert profile.estimate_home_load(saturday).home_load_w == 500

    profile.update(saturday, 1500)
    assert profile.estimate_home_load(monday).home_load_w == pytest.approx(700)


def test_profile_converts_utc_before_selecting_slot() -> None:
    """A UTC instant maps to the correct local date across midnight."""

    profile = ConsumptionProfile("Pacific/Auckland")
    instant = datetime(2026, 1, 9, 11, 5, tzinfo=UTC)

    assert profile.slot_for(instant) == 0


def test_battery_share_defaults_then_learns_and_clamps_outliers() -> None:
    """Battery-share evidence is gated and implausible ratios are bounded."""

    share = BatteryShare()
    assert share.value == 1.0
    assert not share.update(100, 10, UTC_NOW)
    for minute in (0, 5, 10):
        assert share.update(10_000, 1000, UTC_NOW + timedelta(minutes=minute))

    assert share.value == BATTERY_SHARE_MAX_RATIO
    assert share.statistics.sample_count == 3


@pytest.mark.parametrize("ratio", [0.5, 0.704097458322842, 1.0, 1.2])
@pytest.mark.parametrize("battery_power_w", [-1000, 0, 2000])
def test_partial_supply_does_not_discount_future_dinner(
    ratio: float, battery_power_w: float
) -> None:
    """A conditional full-load forecast cannot assume today's other supply persists."""
    start = UTC_NOW.replace(hour=17)
    profile = _profile(home_load_w=300)
    for slot in range(18 * 4, 20 * 4):
        profile.cells[slot].mean = 2000
    model = BatteryRuntimeModel(
        _config(capacity_kwh=11.8, reserve_soc_percent=30), profile=profile
    )
    for minute in range(3):
        model.battery_share.update(
            1000 * ratio, 1000, start - timedelta(minutes=minute)
        )

    before = _predict(
        model,
        timestamp=start,
        soc_percent=72,
        home_load_w=300,
        battery_power_w=battery_power_w,
    )
    # Expected full-load energy: 0.3 kWh before dinner, 4 kWh during
    # dinner, then 0.3 kW. A genuine loss factor above one is retained.
    factor = max(1, ratio)
    energy = 11.8 * 0.42
    expected_hours = (
        1 + (energy / factor - 0.3) / 2
        if energy / factor <= 4.3
        else 3 + (energy / factor - 4.3) / 0.3
    )
    assert before.runtime_hours == pytest.approx(expected_hours)
    assert before.coverage_percent == 100
    assert not before.used_fallback
    assert model.estimate_energy_kwh(
        start, start + timedelta(hours=3)
    ) == pytest.approx(4.3)

    # Isolate the false downward revision when partial supply ends. The
    # profile and transient correction stay fixed; only ratio and the
    # genuinely consumed energy change. Both SoCs remain above the 50% cutoff.
    if ratio <= 1:
        after_soc = 72 - 0.3 / 11.8 * 100
        assert after_soc > 50
        for minute in range(3):
            model.battery_share.update(1000, 1000, start + timedelta(minutes=minute))
        after = _predict(
            model,
            timestamp=start + timedelta(hours=1),
            soc_percent=after_soc,
            home_load_w=2000,
            battery_power_w=2000,
        )
        assert (
            after.depletion_time - before.depletion_time
        ).total_seconds() == pytest.approx(0, abs=0.001)
        assert after.runtime_hours == pytest.approx(before.runtime_hours - 1)


def test_partial_supply_floor_survives_restore_and_fallback() -> None:
    model = BatteryRuntimeModel(_config(capacity_kwh=10, reserve_soc_percent=30))
    for minute in range(3):
        model.battery_share.update(500, 1000, UTC_NOW + timedelta(minutes=minute))
    restored = BatteryRuntimeModel.from_dict(model.config, model.to_dict())
    assert restored.battery_share.value == pytest.approx(0.5)
    for battery_power in [0, -1000]:
        result = _predict(restored, soc_percent=80, battery_power_w=battery_power)
        assert result.used_fallback
        assert result.runtime_hours == pytest.approx(5)
    # Actual-discharge fallback still uses measured discharge when no profile exists.
    assert _predict(
        restored, soc_percent=80, battery_power_w=500
    ).runtime_hours == pytest.approx(10)


def test_observe_learns_home_load_in_all_battery_modes() -> None:
    """Charging still trains demand, but it does not train battery share."""

    model = BatteryRuntimeModel(_config())
    assert model.observe(UTC_NOW, 800, -500)
    assert model.profile.cell_at(UTC_NOW).mean == 800
    assert model.battery_share.statistics.sample_count == 0
    assert not model.observe(UTC_NOW, -1, 500)


def test_constant_current_fallback_is_exact_and_marked_learning() -> None:
    """An empty profile produces a useful low-confidence exact fallback."""

    model = BatteryRuntimeModel(_config(capacity_kwh=10))
    result = _predict(model, soc_percent=50, home_load_w=1000, battery_power_w=1000)

    assert result.status is PredictionStatus.LEARNING
    assert result.confidence is PredictionConfidence.LOW
    assert result.runtime_hours == pytest.approx(5)
    assert result.depletion_time == UTC_NOW + timedelta(hours=5)
    assert result.average_discharge_w == pytest.approx(1000)
    assert result.coverage_percent == 0
    assert result.used_fallback


def test_idle_history_does_not_dilute_new_discharge_session() -> None:
    """A discharge starting after idle uses its full current power immediately."""

    model = BatteryRuntimeModel(_config(capacity_kwh=1))
    for sample in range(6):
        model.update_current_conditions(UTC_NOW + timedelta(minutes=sample), 1000, 0)

    result = _predict(
        model,
        timestamp=UTC_NOW + timedelta(minutes=6),
        battery_power_w=1000,
    )

    assert result.status is PredictionStatus.LEARNING
    assert result.runtime_hours == pytest.approx(1)
    assert result.average_discharge_w == pytest.approx(1000)


def test_charging_history_does_not_dilute_new_discharge_session() -> None:
    """Charging current readings reset rather than contribute zero discharge."""

    model = BatteryRuntimeModel(_config(capacity_kwh=1))
    for sample in range(3):
        model.update_current_conditions(
            UTC_NOW + timedelta(minutes=sample * 5), 1000, -1000
        )

    result = _predict(
        model,
        timestamp=UTC_NOW + timedelta(minutes=15),
        battery_power_w=1000,
    )

    assert result.status is PredictionStatus.LEARNING
    assert result.runtime_hours == pytest.approx(1)
    assert result.average_discharge_w == pytest.approx(1000)


@pytest.mark.parametrize(
    ("outage_home_w", "outage_battery_w"),
    [(None, None), (None, 1000), (1000, None)],
)
def test_outage_resets_stale_current_smoothing_for_one_call_recovery(
    outage_home_w: float | None,
    outage_battery_w: float | None,
) -> None:
    """A missing source resets discharge smoothing before battery recovery."""

    model = BatteryRuntimeModel(_config(capacity_kwh=1))
    model.update_current_conditions(UTC_NOW, 5000, 5000)
    assert not model.update_current_conditions(
        UTC_NOW + timedelta(minutes=1), outage_home_w, outage_battery_w
    )
    assert model.update_current_conditions(UTC_NOW + timedelta(minutes=2), 1000, 1000)

    result = _predict(
        model,
        timestamp=UTC_NOW + timedelta(minutes=2),
        home_load_w=1000,
        battery_power_w=1000,
    )

    assert result.runtime_hours == pytest.approx(1)
    assert result.average_discharge_w == pytest.approx(1000)


def test_sustained_active_discharge_still_smooths_power_noise() -> None:
    """Readings within an active session continue through the discharge EWMA."""

    model = BatteryRuntimeModel(_config(capacity_kwh=1))
    for sample in range(3):
        model.update_current_conditions(UTC_NOW + timedelta(minutes=sample), 1000, 1000)
    model.update_current_conditions(UTC_NOW + timedelta(minutes=3), 2000, 2000)

    result = _predict(
        model,
        timestamp=UTC_NOW + timedelta(minutes=3),
        home_load_w=2000,
        battery_power_w=2000,
    )

    assert result.average_discharge_w is not None
    assert 1000 < result.average_discharge_w < 2000


def test_profile_constant_load_runtime_and_reserve_are_exact() -> None:
    """Five-minute integration preserves the constant-load energy formula."""

    model = BatteryRuntimeModel(
        _config(capacity_kwh=10, reserve_soc_percent=20),
        profile=_profile(),
    )
    result = _predict(model, soc_percent=60)

    assert result.status is PredictionStatus.DISCHARGING
    assert result.runtime_hours == pytest.approx(4)
    assert result.depletion_time == UTC_NOW + timedelta(hours=4)
    assert result.average_discharge_w == pytest.approx(1000)
    assert result.coverage_percent == 100
    assert result.confidence is PredictionConfidence.HIGH
    assert not result.used_fallback


@pytest.mark.parametrize("soc_percent", [10, 20])
@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize(
    ("battery_power_w", "status"),
    [
        (1000, PredictionStatus.DISCHARGING),
        (0, PredictionStatus.IDLE),
        (-1000, PredictionStatus.CHARGING),
    ],
)
def test_soc_at_or_below_reserve_has_zero_runtime(
    soc_percent: float,
    learned: bool,
    battery_power_w: float,
    status: PredictionStatus,
) -> None:
    """Zero-runtime results never mislabel current demand as a forecast mean."""

    model = BatteryRuntimeModel(
        _config(capacity_kwh=10, reserve_soc_percent=20),
        profile=_profile() if learned else None,
    )
    model.update_current_conditions(UTC_NOW, 2000, battery_power_w)
    result = _predict(
        model,
        soc_percent=soc_percent,
        home_load_w=2000,
        battery_power_w=battery_power_w,
    )

    assert result.status is status
    assert result.runtime_hours == 0
    assert result.depletion_time == UTC_NOW
    assert result.average_discharge_w is None
    assert not result.used_fallback


def test_negative_discharge_sign_produces_same_prediction() -> None:
    """Configured battery sign is normalized before mode and energy logic."""

    model = BatteryRuntimeModel(
        _config(
            capacity_kwh=1,
            battery_power_sign=BatteryPowerSign.NEGATIVE_DISCHARGE,
        )
    )
    result = _predict(model, battery_power_w=-1000)

    assert result.status is PredictionStatus.LEARNING
    assert result.runtime_hours == pytest.approx(1)


def test_forecasts_use_the_same_profile_on_every_day() -> None:
    """A populated profile remains ready across weekdays and weekends."""

    profile = _profile(home_load_w=1000)
    model = BatteryRuntimeModel(_config(capacity_kwh=2), profile=profile)
    monday = datetime(2026, 1, 5, 12, tzinfo=UTC)
    saturday = datetime(2026, 1, 10, 12, tzinfo=UTC)

    monday_result = _predict(
        model, timestamp=monday, home_load_w=1000, battery_power_w=1000
    )
    saturday_result = _predict(
        model, timestamp=saturday, home_load_w=1000, battery_power_w=1000
    )

    assert monday_result.runtime_hours == pytest.approx(2)
    assert saturday_result.runtime_hours == pytest.approx(2)


def test_forecast_uses_elapsed_time_across_spring_dst_transition() -> None:
    """Runtime and depletion timestamp advance on the real UTC timeline."""

    timezone_name = "America/New_York"
    model = BatteryRuntimeModel(
        _config(capacity_kwh=2, timezone_name=timezone_name),
        profile=_profile(timezone_name=timezone_name),
    )
    before_jump = datetime(2025, 3, 9, 1, 30, tzinfo=ZoneInfo(timezone_name))
    result = _predict(model, timestamp=before_jump)

    assert result.runtime_hours == pytest.approx(2)
    assert result.depletion_time == datetime(
        2025, 3, 9, 4, 30, tzinfo=ZoneInfo(timezone_name)
    )
    assert result.depletion_time is not None
    assert result.depletion_time.utcoffset() == timedelta(hours=-4)


def test_forecast_uses_second_fold_across_fall_dst_transition() -> None:
    """A real two-hour runtime lands in the repeated hour's second fold."""

    timezone_name = "America/New_York"
    model = BatteryRuntimeModel(
        _config(capacity_kwh=2, timezone_name=timezone_name),
        profile=_profile(timezone_name=timezone_name),
    )
    before_fall_back = datetime(2025, 11, 2, 0, 30, tzinfo=ZoneInfo(timezone_name))
    result = _predict(model, timestamp=before_fall_back)

    assert result.runtime_hours == pytest.approx(2)
    assert result.depletion_time is not None
    assert result.depletion_time.fold == 1
    assert result.depletion_time.utcoffset() == timedelta(hours=-5)
    assert result.depletion_time.astimezone(UTC) == datetime(
        2025, 11, 2, 6, 30, tzinfo=UTC
    )


def test_transient_smoothing_is_independent_of_update_frequency() -> None:
    """Time-based smoothing gives the same result for chatty source sensors."""

    sparse = BatteryRuntimeModel(_config(capacity_kwh=1))
    chatty = BatteryRuntimeModel(_config(capacity_kwh=1))

    sparse.update_current_conditions(UTC_NOW, 1000, 1000)
    chatty.update_current_conditions(UTC_NOW, 1000, 1000)

    sparse.update_current_conditions(UTC_NOW + timedelta(minutes=1), 2000, 2000)
    sparse.update_current_conditions(UTC_NOW + timedelta(minutes=11), 2000, 2000)
    for minute in range(1, 12):
        chatty.update_current_conditions(
            UTC_NOW + timedelta(minutes=minute), 2000, 2000
        )

    sparse_result = _predict(
        sparse,
        timestamp=UTC_NOW + timedelta(minutes=11),
        home_load_w=2000,
        battery_power_w=2000,
    )
    chatty_result = _predict(
        chatty,
        timestamp=UTC_NOW + timedelta(minutes=11),
        home_load_w=2000,
        battery_power_w=2000,
    )

    assert sparse_result.average_discharge_w == pytest.approx(
        chatty_result.average_discharge_w
    )
    assert sparse_result.runtime_hours == pytest.approx(chatty_result.runtime_hours)


def test_short_current_spike_has_limited_profile_forecast_effect() -> None:
    """A two-minute load spike only nudges the learned-profile forecast."""

    profile = _profile()
    normal_model = BatteryRuntimeModel(_config(capacity_kwh=2), profile=profile)
    spike_model = BatteryRuntimeModel(
        _config(capacity_kwh=2), profile=ConsumptionProfile.from_dict(profile.to_dict())
    )

    for minute in range(2):
        timestamp = UTC_NOW + timedelta(minutes=minute)
        normal_model.update_current_conditions(timestamp, 1000, 1000)
        spike_model.update_current_conditions(timestamp, 1000, 1000)

    for minute in range(2, 4):
        timestamp = UTC_NOW + timedelta(minutes=minute)
        normal_model.update_current_conditions(timestamp, 1000, 1000)
        spike_model.update_current_conditions(timestamp, 5000, 5000)

    normal = _predict(
        normal_model,
        timestamp=UTC_NOW + timedelta(minutes=3),
    )
    spike = _predict(
        spike_model,
        timestamp=UTC_NOW + timedelta(minutes=3),
        home_load_w=5000,
        battery_power_w=5000,
    )

    assert normal.runtime_hours == pytest.approx(2)
    assert spike.runtime_hours is not None
    assert normal.runtime_hours is not None
    assert normal.runtime_hours * 0.9 < spike.runtime_hours < normal.runtime_hours


def test_sustained_load_change_still_adjusts_profile_forecast() -> None:
    """A lasting load increase gradually becomes part of the forecast."""

    model = BatteryRuntimeModel(_config(capacity_kwh=2), profile=_profile())
    model.update_current_conditions(UTC_NOW, 1000, 1000)
    model.update_current_conditions(UTC_NOW + timedelta(minutes=1), 1000, 1000)

    for minute in range(2, 32):
        model.update_current_conditions(UTC_NOW + timedelta(minutes=minute), 2000, 2000)

    result = _predict(
        model,
        timestamp=UTC_NOW + timedelta(minutes=31),
        home_load_w=2000,
        battery_power_w=2000,
    )

    assert result.runtime_hours is not None
    assert 1.85 < result.runtime_hours < 2


@pytest.mark.parametrize("home_load_w", [500, 3000])
@pytest.mark.parametrize("capacity_kwh", [0.1, 2, 10])
def test_current_adjustment_has_a_bounded_near_term_energy_effect(
    home_load_w: float, capacity_kwh: float
) -> None:
    """Long forecasts cannot accumulate hours of current-load corrections."""

    model = BatteryRuntimeModel(_config(capacity_kwh=capacity_kwh), profile=_profile())
    for minute in range(121):
        model.update_current_conditions(
            UTC_NOW + timedelta(minutes=minute), home_load_w, home_load_w
        )
    timestamp = UTC_NOW + timedelta(hours=2)
    # Restoring aggregates retains the exact same profile and battery share,
    # but clears transient adjustments for a profile-only comparison.
    baseline = BatteryRuntimeModel.from_dict(model.config, model.to_dict())
    normal = _predict(baseline, timestamp=timestamp)
    adjusted = _predict(
        model,
        timestamp=timestamp,
        home_load_w=home_load_w,
        battery_power_w=home_load_w,
    )

    assert normal.runtime_hours == pytest.approx(capacity_kwh)
    assert adjusted.runtime_hours is not None
    assert adjusted.average_discharge_w is not None
    if home_load_w > 1000:
        # At most 60% extra demand, tapering to zero within 30 minutes:
        # 1000 W * 0.6 * 0.5 h / 2 = 150 Wh, or 0.15 baseline hours.
        assert 0 < normal.runtime_hours - adjusted.runtime_hours <= 0.15
        if capacity_kwh == 0.1:
            assert 1200 < adjusted.average_discharge_w < 1600
    else:
        # The corresponding maximum reduction is 100 Wh.
        assert 0 < adjusted.runtime_hours - normal.runtime_hours <= 0.1
        if capacity_kwh == 0.1:
            assert 600 < adjusted.average_discharge_w < 850


@pytest.mark.parametrize("battery_power_w", [0, -1000, 2200])
def test_sustained_load_with_live_learning_does_not_scale_the_whole_forecast(
    battery_power_w: float,
) -> None:
    """An hour-long appliance load stays local even while aggregates learn."""

    model = BatteryRuntimeModel(_config(capacity_kwh=6), profile=_profile())
    for minute in range(61):
        timestamp = UTC_NOW + timedelta(minutes=minute)
        home_load_w = 1000 if minute == 0 else 2000
        if minute % 5 == 0:
            model.observe(timestamp, home_load_w, battery_power_w)
        model.update_current_conditions(timestamp, home_load_w, battery_power_w)

    baseline = BatteryRuntimeModel.from_dict(model.config, model.to_dict())
    normal = _predict(
        baseline, timestamp=timestamp, home_load_w=2000, battery_power_w=battery_power_w
    )
    adjusted = _predict(
        model, timestamp=timestamp, home_load_w=2000, battery_power_w=battery_power_w
    )

    assert normal.average_discharge_w is not None
    assert adjusted.average_discharge_w is not None
    assert normal.average_discharge_w < adjusted.average_discharge_w
    assert adjusted.average_discharge_w < normal.average_discharge_w * 1.05
    assert adjusted.status is normal.status
    assert not adjusted.used_fallback


def test_missing_cells_use_shared_average_and_report_low_coverage() -> None:
    """Sparse exact cells use the shared average without introducing gaps."""

    profile = ConsumptionProfile("UTC")
    for slot in (0, 20, 40, 60):
        for sample in range(8):
            profile.cells[slot].update(1000, UTC_NOW + timedelta(days=sample))
    model = BatteryRuntimeModel(_config(capacity_kwh=1), profile=profile)
    monday_midnight = datetime(2026, 1, 5, tzinfo=UTC)
    result = _predict(model, timestamp=monday_midnight)

    assert result.status is PredictionStatus.DISCHARGING
    assert result.runtime_hours == pytest.approx(1)
    assert 0 < result.coverage_percent < 50
    assert result.confidence is PredictionConfidence.LOW


def test_profile_history_is_available_on_every_day() -> None:
    """History learned on one day makes the same slots ready on every day."""

    profile = ConsumptionProfile("UTC")
    _fill_cells(profile.cells, 1000)
    model = BatteryRuntimeModel(_config(capacity_kwh=1), profile=profile)
    saturday = datetime(2026, 1, 10, 12, tzinfo=UTC)

    result = _predict(model, timestamp=saturday)

    assert result.status is PredictionStatus.DISCHARGING
    assert result.runtime_hours == pytest.approx(1)
    assert result.coverage_percent == pytest.approx(100)
    assert not result.used_fallback


def test_final_five_minute_step_is_interpolated() -> None:
    """Depletion can occur midway through the final integration step."""

    model = BatteryRuntimeModel(
        _config(capacity_kwh=1),
        profile=_profile(),
    )
    result = _predict(model, soc_percent=12.5)

    assert result.runtime_hours == pytest.approx(0.125)
    assert result.depletion_time == UTC_NOW + timedelta(minutes=7, seconds=30)


def test_profile_forecast_enforces_48_hour_horizon() -> None:
    """A profile forecast too long to resolve returns beyond_horizon."""

    model = BatteryRuntimeModel(
        _config(capacity_kwh=10),
        profile=_profile(home_load_w=100),
    )
    result = _predict(model, home_load_w=100, battery_power_w=100)

    assert result.status is PredictionStatus.BEYOND_HORIZON
    assert result.runtime_hours is None
    assert result.depletion_time is None
    assert result.average_discharge_w == pytest.approx(100)


def test_profile_forecast_can_reach_reserve_at_exactly_48_hours() -> None:
    now = UTC_NOW + timedelta(minutes=13, seconds=45, microseconds=125000)
    model = BatteryRuntimeModel(
        _config(capacity_kwh=48 * 0.333), profile=_profile(home_load_w=333)
    )
    result = _predict(model, timestamp=now, home_load_w=333, battery_power_w=333)

    assert result.depletion_time == now + timedelta(hours=48)
    assert result.runtime_hours == pytest.approx(48)
    assert result.battery_soc_forecast[-1] == (result.depletion_time, 0)


def test_fallback_forecast_enforces_48_hour_horizon() -> None:
    """The constant-current path applies the same maximum horizon."""

    model = BatteryRuntimeModel(_config(capacity_kwh=10))
    result = _predict(model, home_load_w=100, battery_power_w=100)

    assert result.status is PredictionStatus.BEYOND_HORIZON
    assert result.used_fallback


def test_confidence_decreases_for_high_variability() -> None:
    """Deterministic thresholds distinguish stable and variable profiles."""

    stable = BatteryRuntimeModel(_config(capacity_kwh=1), profile=_profile())
    variable_profile = ConsumptionProfile("UTC")
    for cell in variable_profile.cells:
        for sample in range(20):
            cell.update(
                0 if sample % 2 == 0 else 2000,
                UTC_NOW + timedelta(days=sample),
            )
    variable = BatteryRuntimeModel(_config(capacity_kwh=1), profile=variable_profile)
    variable_current = variable_profile.cells[48].mean

    stable_result = _predict(stable)
    variable_result = _predict(
        variable,
        home_load_w=variable_current,
        battery_power_w=variable_current,
    )

    assert stable_result.confidence is PredictionConfidence.HIGH
    assert variable_result.confidence is not PredictionConfidence.HIGH


def test_confidence_classification_exact_threshold_boundaries() -> None:
    """Inclusive confidence thresholds classify their exact boundary values."""

    classify = BatteryRuntimeModel._classify_confidence

    assert classify(0.9, 5.0, 0.7, 1000, 1000) is PredictionConfidence.HIGH
    assert (
        classify(math.nextafter(0.9, 0.0), 5.0, 0.7, 1000, 1000)
        is PredictionConfidence.MEDIUM
    )
    assert classify(0.5, 0.0, 0.0, 1000, 1000) is PredictionConfidence.MEDIUM
    assert (
        classify(math.nextafter(0.5, 0.0), 0.0, 0.0, 1000, 1000)
        is PredictionConfidence.LOW
    )


@pytest.mark.parametrize(
    ("soc", "home", "battery"),
    [
        (None, 1000, 1000),
        (50, -1, 1000),
        (50, 1000, math.inf),
    ],
)
def test_unavailable_sources_do_not_produce_forecast_values(soc, home, battery) -> None:
    """Invalid source data never retains prediction values."""

    result = _predict(
        BatteryRuntimeModel(_config()),
        soc_percent=soc,
        home_load_w=home,
        battery_power_w=battery,
    )

    assert result.status is PredictionStatus.SOURCE_UNAVAILABLE
    assert result.runtime_hours is None
    assert result.depletion_time is None
    assert result.average_discharge_w is None


@pytest.mark.parametrize(
    ("soc", "battery", "expected_status", "expected_runtime"),
    [
        (50, 50, PredictionStatus.IDLE, 5),
        (100, 0, PredictionStatus.IDLE, 10),
        (50, -100, PredictionStatus.CHARGING, 5),
    ],
)
def test_idle_and_charging_forecast_discharge_starting_now(
    soc, battery, expected_status, expected_runtime
) -> None:
    """Non-discharging batteries use current demand for a hypothetical forecast."""

    result = _predict(
        BatteryRuntimeModel(_config()),
        soc_percent=soc,
        home_load_w=1000,
        battery_power_w=battery,
    )

    assert result.status is expected_status
    assert result.runtime_hours == pytest.approx(expected_runtime)
    assert result.depletion_time == UTC_NOW + timedelta(hours=expected_runtime)
    assert result.average_discharge_w == pytest.approx(1000)
    assert result.used_fallback


def test_charging_profile_forecast_ignores_current_charge_power() -> None:
    """A hypothetical forecast uses expected demand, not incoming charge power."""

    result = _predict(
        BatteryRuntimeModel(_config(capacity_kwh=1), profile=_profile()),
        battery_power_w=-5000,
    )

    assert result.status is PredictionStatus.CHARGING
    assert result.runtime_hours == pytest.approx(1)
    assert result.average_discharge_w == pytest.approx(1000)
    assert not result.used_fallback


def test_profile_and_model_round_trip_store_serialization() -> None:
    """All aggregate fields survive a JSON-compatible Store round trip."""

    config = _config(timezone_name="Europe/Lisbon")
    model = BatteryRuntimeModel(config)
    local = datetime(2026, 1, 5, 18, tzinfo=ZoneInfo("Europe/Lisbon"))
    for minute in (0, 5, 10):
        model.observe(local + timedelta(minutes=minute), 1000, 1200)

    serialized = model.to_dict()
    restored = BatteryRuntimeModel.from_dict(config, serialized)

    assert restored.to_dict() == serialized
    assert restored.profile.timezone_name == "Europe/Lisbon"
    assert restored.profile.cell_at(local).sample_count == 3
    assert restored.battery_share.value == pytest.approx(1.2)
    assert restored.last_sample == local + timedelta(minutes=10)


def test_legacy_profile_storage_merges_day_categories() -> None:
    """Legacy weekday and weekend cells restore into one shared profile."""

    config = _config()
    weekday = ConsumptionProfile("UTC")
    weekend = ConsumptionProfile("UTC")
    weekday.cells[48].update(800, UTC_NOW)
    weekend.cells[48].update(1000, UTC_NOW + timedelta(days=5))
    serialized = BatteryRuntimeModel(config).to_dict()
    serialized["version"] = 1
    serialized["profile"] = {
        "timezone": "UTC",
        "weekday": weekday.to_dict()["cells"],
        "weekend": weekend.to_dict()["cells"],
    }

    restored = BatteryRuntimeModel.from_dict(config, serialized)
    merged = restored.profile.cells[48]

    assert merged.sample_count == 2
    assert merged.mean == pytest.approx(900)
    assert merged.variance == pytest.approx(10_000)
    assert restored.to_dict()["version"] == 2
    restored_profile = restored.to_dict()["profile"]
    assert isinstance(restored_profile, dict)
    assert "cells" in restored_profile


def test_bootstrap_observations_match_restored_aggregate_model_prediction() -> None:
    """Historical learning has no transient state absent from serialization."""

    config = _config(capacity_kwh=1)
    bootstrapped = BatteryRuntimeModel(config)
    for week in range(3):
        bootstrapped.observe(UTC_NOW - timedelta(days=7 * (week + 1)), 5000, 5000)

    restored = BatteryRuntimeModel.from_dict(config, bootstrapped.to_dict())
    current = PredictionInput(
        timestamp=UTC_NOW,
        soc_percent=100,
        home_load_w=1000,
        battery_power_w=1000,
    )

    bootstrapped_result = bootstrapped.predict(current)
    restored_result = restored.predict(current)

    assert restored.to_dict() == bootstrapped.to_dict()
    assert bootstrapped_result == restored_result
    assert bootstrapped_result.average_discharge_w == pytest.approx(1000)


def test_serialization_rejects_malformed_or_incompatible_data() -> None:
    """Corrupt profile values and timezone changes fail safely for rebuilding."""

    config = _config()
    serialized = BatteryRuntimeModel(config).to_dict()
    profile = serialized["profile"]
    assert isinstance(profile, dict)
    cells = profile["cells"]
    assert isinstance(cells, list)
    cell = cells[0]
    assert isinstance(cell, dict)
    cell["mean"] = math.nan

    with pytest.raises(ValueError, match="finite"):
        BatteryRuntimeModel.from_dict(config, serialized)

    valid = BatteryRuntimeModel(config).to_dict()
    with pytest.raises(ValueError, match="timezone"):
        BatteryRuntimeModel.from_dict(_config(timezone_name="Europe/Lisbon"), valid)


def test_naive_timestamps_are_rejected() -> None:
    """Slot selection and forecasting require an unambiguous aware timestamp."""

    statistics = EWMAStatistics()
    with pytest.raises(ValueError, match="timezone-aware"):
        statistics.update(1, datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="timezone-aware"):
        _predict(
            BatteryRuntimeModel(_config()),
            timestamp=datetime(2026, 1, 1),
        )

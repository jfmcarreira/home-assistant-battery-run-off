# Home Battery Runtime

> [!IMPORTANT]
> This integration is mainly a result of Vibe Coding.

Home Battery Runtime is a local Home Assistant custom integration that forecasts
household power demand from a learned time-of-day profile. It uses that forecast
to estimate energy use until sunset or midnight and when a home battery would
reach its configured reserve state of charge (SoC). No cloud service, external
API, telemetry, or machine-learning library is required.

The battery forecast answers **when the battery would reach reserve
if it started or continued discharging now**. It does not predict future solar
production, charging, or a scheduled change in battery operating mode.

This integration requires Home Assistant `2026.8.0` or newer.

## Installation

### HACS

Install the integration as a HACS custom repository:

1. Open HACS in Home Assistant.
2. Open the three-dot menu and select **Custom repositories**.
3. Enter
   `https://github.com/jfmcarreira/home-assistant-battery-run-off` and select
   **Integration**.
4. Select **Download**, then restart Home Assistant.

### Manual

1. Place `custom_components/battery_runtime` from this repository in the
   `custom_components` directory under the Home Assistant configuration
   directory.
2. Restart Home Assistant.
3. Open **Settings > Devices & services > Add integration**.
4. Search for **Home Battery Runtime**.

## Setup

Setup and reconfiguration are handled in the Home Assistant UI. Add one config
entry for each independently measured battery.

| Field | Requirement |
| --- | --- |
| Name | A non-empty name for this battery |
| Battery SoC entity | Numeric percentage sensor |
| Home consumption power entity | Non-negative whole-home demand in W or kW |
| Excluded consumption (optional) | Multiple load power sensors, each with an optional surplus-active on/off entity |
| Battery power entity | Numeric battery power in W or kW |
| Battery capacity | Positive usable, deliverable capacity in kWh |
| Reserve SoC | Percentage from 0 through 99 |
| Reserve SoC entity (optional) | A `number` or `input_number` entity that overrides the static reserve; accepts 0–99, with `%` or no unit |
| Battery power sign | Whether positive or negative values mean discharge |
| Discharge threshold | Non-negative noise threshold in watts; default 50 W |

The home consumption entity must represent whole-home demand, not grid import or
grid export. The battery normally needs to supply that full demand while it is
discharging for the learned relationship to be meaningful.

### Excluding surplus-only consumption

During setup or **Reconfigure**, add loads under **Excluded consumption**.
For each load, select its power sensor (W or kW). Optionally select a
`binary_sensor`, `input_boolean`, or `switch` that is on when the load is
surplus-only. Without a signal, that load is always excluded; with a signal,
it is excluded only while the signal is on.

Selected power is summed and subtracted from household demand, with a minimum
of zero. This adjusted demand feeds learning, battery profile forecasts, and
both remaining-energy forecasts (until midnight and sunset). Only select loads
already included in whole-home demand; avoid overlapping meters. Actual battery
power is never reduced, including the measured-discharge learning fallback.
Battery-share learning pauses when demand is removed, so exclusions are not
mistaken for increased inverter losses.

Changing exclusions resets incompatible learned history. Unconditional loads
are also subtracted from Recorder history using matching five-minute timestamps;
intervals with missing excluded-load statistics are skipped. With any conditional
exclusion, learning starts live instead, because aggregate statistics cannot
reconstruct past on/off gating.

An unavailable active load sensor or unknown surplus signal prevents new demand
observations and current-load corrections rather than assuming zero exclusion.
Existing learned energy forecasts remain available without that correction.

Capacity must represent the energy between 0% and 100% SoC at the same
measurement boundary as the battery power sensor. The integration does not add
a hidden efficiency factor. If the battery reports positive power while
discharging, keep the default positive-discharge sign. Select
negative-discharge when discharge values are negative.

Changing a source entity, the battery power sign, or Home Assistant's timezone
invalidates incompatible learned history. Changing the name, capacity, reserve,
or discharge threshold preserves it.

When a reserve SoC entity is selected, its current value is used and changes
automatically refresh predictions without resetting learned history. If that
entity is missing, unavailable, non-numeric, or outside 0–99, battery predictions become
unavailable until it recovers. Clear the entity selection to use the static reserve.

## Sensors

Home Assistant derives entity IDs from the configured name. The examples below
assume the name `Home Battery`; check **Developer tools > States** for the actual
entity IDs.

| Sensor | Semantics |
| --- | --- |
| Measured home load | Current measured household power in W, after configured exclusions |
| Home load forecast | Average power in the first forecast interval in W, with the next 24 hours as timestamped points |
| Estimated battery depletion time | Timezone-aware timestamp at which SoC would reach reserve if discharge started or continued now |
| Estimated battery runtime | Decimal hours until reserve if discharge started or continued now, exposed as a duration sensor |

Both primary sensors remain populated while the battery is idle, charging, or
charged. These values are hypothetical and use the current SoC and the demand
the battery is expected to supply if discharge starts now. They are unknown when
source data is invalid or unavailable, or no meaningful forecast exists. They
never retain an old result and present it as a current forecast. A forecast that
does not reach reserve within 48 hours is also unknown; the status sensor
explains that result. At or below reserve, runtime is zero and depletion time is
the current time.

The measured and forecast load sensors do not require valid battery readings.
With a missing household reading, the measured sensor is unavailable and the
forecast uses the learned baseline without a live correction. An empty profile
makes the load forecast unavailable.

Two energy forecast sensors are also enabled by default:

| Sensor | Semantics |
| --- | --- |
| Remaining home energy today | Estimated whole-home consumption from now until the next local midnight, in kWh |
| Remaining home energy until sunset | Estimated whole-home consumption from now until today's local sunset, in kWh |

These sensors integrate the same **household demand forecast** shown on the
chart, without battery-share scaling. They remain usable with missing battery
SoC, power, or reserve readings. Any learned slot is sufficient: missing slots
use the effective-weighted profile average. Current power alone does not
produce a household forecast.

The sunset forecast is zero from sunset through the rest of that local day,
even without learned history. It never switches to tomorrow's sunset before
midnight. If today's sunset cannot be calculated (for example, polar day/night),
only that sensor is unavailable. The midnight forecast continues estimating
consumption after sunset and resets to the new day's forecast at midnight.

Updates follow source changes, the existing minute refresh while battery
predictions are active, and five-minute learning refreshes otherwise. Sunset
and midnight changes therefore appear on the next refresh, potentially about
five minutes later. Restart restores learned history and recalculates forecasts.
These energy sensors intentionally have no state class: they are not cumulative
meters or present-time measurements, and do not provide long-term statistics or
meter inputs for the Energy dashboard.

The following diagnostic sensors are disabled by default. Enable them from the
integration device's entity list when needed.

| Diagnostic sensor | Value and meaning |
| --- | --- |
| Prediction status | `discharging`, `idle`, `charging`, `learning`, `source_unavailable`, or `beyond_horizon` |
| Prediction confidence | `low`, `medium`, or `high`; model-quality classification, not a probability |
| History coverage | Percentage of the forecast backed by observations for the matching time slots |
| Forecast average discharge | Average power demand in watts used by the actual or hypothetical forecast; unknown at or below reserve |

Status values have these exact meanings:

| Status | Meaning |
| --- | --- |
| `discharging` | A profile-based forecast is active while the battery discharges |
| `idle` | A hypothetical forecast is active and normalized battery discharge is below the configured threshold |
| `charging` | A hypothetical forecast is active and normalized battery power indicates charging |
| `learning` | History is insufficient and the constant-current fallback is active |
| `source_unavailable` | At least one configured source has no valid numeric state or supported unit |
| `beyond_horizon` | Predicted energy use does not reach reserve within 48 hours |

## Calculation

The household forecast starts with the learned quarter-hour profile. The model
smooths the current adjusted household demand and its ratio to the learned
baseline. The ratio is bounded to 0.6–1.6 and tapers back to 1.0 over the next
30 minutes. During the taper, each forecast interval is at most five minutes
long; after it, the forecast follows the quarter-hour profile. The chart and
the energy estimates use those same interval averages. Energy is integrated by
elapsed time, including through daylight-saving changes.

Available energy above reserve is:

```text
remaining_kWh = capacity_kWh * max(current_soc - reserve_soc, 0) / 100
```

Battery power is converted to watts and normalized so discharge is always
positive internally:

```text
normalized_discharge_w = battery_power_w * configured_sign
configured_sign = +1 for positive-discharge, -1 for negative-discharge
```

After sign normalization, power less than the negative threshold is charging,
power from the negative threshold through the positive threshold is idle, and
power greater than the positive threshold is active discharge. When enough
history is available, the battery forecast uses the same demand curve:

```text
forecast_discharge_w = forecast_home_load_w * max(1.0, learned_battery_share)
```

The model converts predicted battery discharge to energy consumed and projects
the resulting SoC. It interpolates within the final interval to estimate when
the battery reaches reserve, up to 48 hours ahead. Current battery power is used
for the operating status and the constant-power fallback while learning.

## Learning And Fallback

On first setup, the integration asks Home Assistant Recorder for up to 28 days
of available five-minute mean statistics. Recorder can retain less high-
resolution history; all compatible data that is available is used.

Observations are converted to Home Assistant's local timezone and grouped into
one of 96 fifteen-minute slots in a day.

Each slot learns an exponentially weighted mean home load, variance, effective
sample weight, valid-observation count, and last-update time. During active
discharge, the integration also learns the ratio of battery discharge to home
load. Ratios above one can account for inverter losses or different
measurement points. Ratios below one can mean solar or grid power is supplying
part of the household load; that contribution must not be assumed to continue
through future evening or overnight hours. Runtime therefore uses at least
`1.0` as its forecast multiplier, while retaining the observed ratio in stored
learning and diagnostics. The observed ratio defaults to `1.0` until three valid ratio samples exist,
ignores ratio learning below 50 W home load, and clamps each learned ratio to
the range `0.5` through `1.5`.

Live learning samples every five minutes. Home consumption is learned while
charging, idle, and discharging; the battery-share ratio is learned only during
active discharge. Unknown, unavailable, non-numeric, non-finite, and negative
home-load samples are rejected. Ratio outliers are bounded, and only aggregate
profile data, not raw power history, is persisted.

Battery runtime profile integration requires at least four populated cells. A missing exact
future slot uses the effective-weighted mean of all populated cells. Exact-slot
history coverage excludes these substituted values.

If the shared profile has fewer than four populated cells, runtime uses a
constant-power fallback. During discharge this is the smoothed current battery
power. While idle or charging it is the smoothed current home load multiplied by
the battery-share forecast multiplier (at least `1.0`):

```text
runtime_h = remaining_kWh / (smoothed_discharge_w / 1000)
depletion_time = current_time + runtime_h
```

Fallback results have low confidence. During active discharge they have status
`learning`; idle and charging forecasts retain their operating status. Learning
continues automatically, is saved in batches, and survives Home Assistant
restarts.

Diagnostics report both the observed battery-share `value` and its effective
`forecast_multiplier`. The floor affects predicted full-load demand, not the
measured-power fallback during actual discharge, household energy sensors, or
the configured reserve. It does not model a separate inverter discharge cutoff:
for example, a forecast to 30% remains hypothetical if the inverter stops at 50%.

## Limitations

- Idle and charging predictions assume discharge starts immediately at the
  current SoC; they do not estimate the SoC at the end of the current charge.
- Future solar generation and charging are not modeled.
- Weather, tariffs, battery schedules, and per-appliance demand are not modeled.
- Multiple config entries are independent; batteries are not combined into one
  virtual battery.
- Capacity is not estimated and battery degradation is not inferred.
- Confidence describes input coverage and consistency, not an error interval or
  statistical probability.
- Large temporary loads can still move the estimate, but current-load and
  adjustment smoothing limit short spikes. Sustained load changes gradually
  influence only the next 30 forecast minutes; recurring loads also update the
  learned time-of-day profile.
- Forecast quality depends on accurate SoC, whole-home demand, battery power,
  units, sign convention, usable capacity, reserve, Recorder history, and local
  timezone.
- No prediction extends beyond the 48-hour forecast horizon.

Do not use this forecast as the sole control for safety-critical equipment or
loads that cannot tolerate power loss.

## Diagnostics And Troubleshooting

When no forecast is shown, first enable **Prediction status** and check:

- All three source entities have numeric states and the power entities use `W`
  or `kW`.
- The selected sign makes discharge positive.
- `beyond_horizon` is not active.

Use **Settings > Devices & services > Home Battery Runtime > Download
diagnostics** when reporting a problem. Diagnostics are designed to exclude raw
historical power data. Review the generated file before sharing it, as with any
Home Assistant diagnostic download.

Temporary debug logging can be enabled in `configuration.yaml`:

```yaml
logger:
  logs:
    custom_components.battery_runtime: debug
```

Restart Home Assistant after changing logger configuration, reproduce the
problem, then remove debug logging to limit log volume. Do not manually edit the
integration's aggregate data in Home Assistant's `.storage` directory.

## Dashboard Example

Install [ApexCharts Card](https://github.com/RomRider/apexcharts-card) from HACS
to plot recent measured demand alongside the 24-hour forecast. Add a manual
dashboard card with the YAML below and replace the example entity IDs with yours.
The measured line shows history collected since the sensor was added, provided
Recorder includes that entity.

```yaml
type: custom:apexcharts-card
header:
  show: true
  title: Household load
graph_span: 30h
span:
  start: minute
  offset: -6h
now:
  show: true
  label: Now
series:
  - entity: sensor.home_battery_measured_home_load
    name: Measured
    curve: straight
    extend_to: false
  - entity: sensor.home_battery_home_load_forecast
    name: Forecast
    curve: stepline
    stroke_dash: 5
    extend_to: false
    data_generator: |
      return entity.attributes.forecast ?? [];
```

An optional second card shows estimated SoC if the battery discharges from now.
The line stops at the reserve or after 48 hours. While the model is learning,
it shows the constant-power fallback. The `forecast` and `soc_forecast` series
are live attributes and are excluded from Recorder history.

```yaml
type: custom:apexcharts-card
header:
  show: true
  title: Battery SoC if discharging now
graph_span: 48h
span:
  start: minute
yaxis:
  - min: 0
    max: 100
series:
  - entity: sensor.home_battery_estimated_battery_runtime
    name: Projected SoC
    unit: "%"
    curve: straight
    stroke_dash: 5
    extend_to: false
    data_generator: |
      return entity.attributes.soc_forecast ?? [];
```

For a summary card using only built-in cards, replace the example entity IDs
below. Enable the diagnostic sensors if you want to display their values.

```yaml
type: vertical-stack
cards:
  - type: entities
    title: Home battery forecast
    show_header_toggle: false
    entities:
      - entity: sensor.home_battery_estimated_battery_depletion_time
        name: Expected reserve time
      - entity: sensor.home_battery_estimated_battery_runtime
        name: Runtime remaining
      - entity: sensor.home_battery_remaining_home_energy_today
        name: Home consumption until midnight
      - entity: sensor.home_battery_remaining_home_energy_until_sunset
        name: Home consumption until sunset
      - entity: sensor.home_battery_prediction_status
      - entity: sensor.home_battery_prediction_confidence
      - entity: sensor.home_battery_forecast_average_discharge
  - type: gauge
    entity: sensor.home_battery_history_coverage
    name: Learned history coverage
    min: 0
    max: 100
```

## Automation Examples

The diagnostic status sensor must be enabled for these examples. Replace the
illustrative entity IDs before use.

Create a persistent notification after runtime remains below two hours for five
minutes:

```yaml
alias: Home battery runtime is low
triggers:
  - trigger: numeric_state
    entity_id: sensor.home_battery_estimated_battery_runtime
    below: 2
    for: "00:05:00"
conditions:
  - condition: state
    entity_id: sensor.home_battery_prediction_status
    state: discharging
actions:
  - action: persistent_notification.create
    data:
      title: Home battery runtime is low
      message: The home battery is forecast to reach reserve in under two hours.
mode: single
```

Report a source that remains unavailable for ten minutes:

```yaml
alias: Home battery forecast source unavailable
triggers:
  - trigger: state
    entity_id: sensor.home_battery_prediction_status
    to: source_unavailable
    for: "00:10:00"
actions:
  - action: persistent_notification.create
    data:
      title: Home battery forecast unavailable
      message: Check the configured SoC, home demand, and battery power sensors.
mode: single
```

## Development

Development uses Python 3.14.2 or newer, [uv](https://docs.astral.sh/uv/), pytest with
`pytest-homeassistant-custom-component`, and Ruff:

```bash
uv sync --dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

HACS and hassfest validation run in separate GitHub Actions workflows. The test
dependency is deliberately pinned so CI targets a known Home Assistant test
harness; update that pin intentionally when advancing the tested Home Assistant
version.

## License

Home Battery Runtime is licensed under the
[GNU General Public License v3.0](LICENSE).

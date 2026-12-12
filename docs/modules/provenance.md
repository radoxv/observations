# Module `observations.provenance`

Mandatory source identity, clock-domain-isolated timestamps (`SampleTime`),
freshness checking, and estimator model provenance (`ModelRef`). Reuses
`base.clock` (`Instant`, `Timestamp`) and `base.types` (`TypedId[T]`).

- **Import:** `import observations.provenance`
- **Dependencies:** `base.errors`, `base.types`, `base.clock`, `time`
- **Error code block:** `200200..200299`

## Error Codes & Categories

| Constant | Code | `base.errors.Code` | Raised by |
| --- | --- | --- | --- |
| `err_invalid_source` | `200201` | `invalid_input` | `SourceConfig.validate`, `new_source`, `new_source_with_config` (empty id, invalid UTF-8, NUL/control bytes) |
| `err_invalid_clock_domain` | `200202` | `invalid_input` | `from_device_clock`, `from_device_clock_with_wall` (`clock_id == 0`) |
| `err_invalid_timestamp` | `200203` | `invalid_input` | `from_instant*`, `from_wall`, `from_device_clock_with_wall`, `age_at`, `is_fresh_at`, `require_fresh_at`, `compare_in_domain` (invalid `Instant`/`Timestamp`/`SampleTime`) |
| `err_clock_domain_mismatch` | `200204` | `conflict` | `age_at`, `is_fresh_at`, `require_fresh_at`, `compare_in_domain` (mismatched `(domain, domain_id)`) |
| `err_future_sample` | `200205` | `invalid_input` | `age_at`, `is_fresh_at`, `require_fresh_at` (`now < self`) |
| `err_invalid_limit` | `200206` | `invalid_input` | `is_fresh_at`, `require_fresh_at` (`max_age < 0`, including `min_i64`) |
| `err_stale_sample` | `200207` | `timeout` | `require_fresh_at` (`age > max_age`) |
| `err_invalid_model` | `200208` | `invalid_input` | `ModelConfig.validate`, `new_model`, `new_model_with_config` (invalid name/version or `.unset` method) |
| `err_overflow` | `200209` | `invalid_input` | `age_at`, `is_fresh_at`, `require_fresh_at` (elapsed delta exceeds `max_i64` nanoseconds) |
| `err_uninitialized` | `200210` | `invalid_input` | Reserved for uninitialized provenance receivers (invalid timestamps report `err_invalid_timestamp`) |

## Clock Domains & `SampleTime` (0 Heap Allocations)

- **`ClockDomain`** (`.unset` fails closed):
  - `monotonic_local` — process-local OS monotonic ticks (`domain_id == 0`). Timestamps from remote hosts or hardware devices MUST use `from_device_clock`.
  - `monotonic_manual` — `base.clock.ManualClock` deterministic ticks (`domain_id > 0`).
  - `wall_utc` — civil `base.clock.Timestamp` (NTP-vulnerable; kept strictly disjoint from monotonic clocks).
  - `external_device` — sensor/hardware nanosecond counter (`clock_id > 0`).
- **`SampleTime`** constructors:
  - `from_instant(inst clock.Instant) !SampleTime`
  - `from_instant_with_wall(inst clock.Instant, wall clock.Timestamp) !SampleTime`
  - `from_wall(wall clock.Timestamp) !SampleTime`
  - `from_device_clock(clock_id u64, ticks_ns u64) !SampleTime`
  - `from_device_clock_with_wall(clock_id u64, ticks_ns u64, wall clock.Timestamp) !SampleTime`
- **`SampleTime`** operations:
  - `is_valid() bool`, `domain() ClockDomain`, `domain_id() u64`, `monotonic_ns() ?u64`, `wall() ?clock.Timestamp`, `same_domain(other SampleTime) bool`
  - `compare_in_domain(other SampleTime) !int` — total order returning `-1`, `0`, or `1` across the entire `u64` tick or `(i64 sec, int nsec)` domain without nanosecond-range overflow.
  - `age_at(now SampleTime) !time.Duration` — orders first (rejecting `now < self` with `err_future_sample`), then computes exact checked unsigned/borrow-normalized delta (works near `max_i64` seconds when timestamps are 1 ns apart; rejects delta `> max_i64` ns with `err_overflow`).
  - `is_fresh_at(now SampleTime, max_age time.Duration) !bool` — rejects negative `max_age` (`err_invalid_limit`).
  - `require_fresh_at(now SampleTime, max_age time.Duration) !time.Duration` — fails with `err_stale_sample` when `age > max_age`.

## `Source`, `SourceConfig`, and `SourceView`

- **`SourceConfig`** (`id`, optional `frame`, optional `channel`) with `validate() !`.
  - Represents reusable static sensor identity (per-sample sequence numbers live on `observations.Observation[T]` via `with_sequence`/`sequence`).
  - Non-empty UTF-8 without NUL or ASCII control bytes (`< 0x20` or `0x7f`), enforced via `base.types.TypedId`.
- **`Source`** (single-owner heap type, `clone()`, idempotent `destroy()`):
  - `new_source(id string) !Source`, `new_source_with_config(cfg SourceConfig) !Source`
  - `is_valid() bool`, `id() string`, `frame() string`, `channel() string`, `equals(other Source) bool`, `view() SourceView`.
- **`SourceView`**: non-owning borrowed struct (no `destroy()`).

## `ModelRef`, `ModelConfig`, and `ModelView`

- **`EstimationMethod`** (`.unset` fails closed):
  `direct_measurement`, `sample_statistics`, `weighted_fusion`, `kalman_filter`,
  `least_squares`, `interpolation`, `external_model`.
- **`ModelConfig`** (`name`, `version`, `method`) with `validate() !`.
- **`ModelRef`** (single-owner heap type, `clone()`, idempotent `destroy()`):
  - `new_model(name string, version string, method EstimationMethod) !ModelRef`
  - `new_model_with_config(cfg ModelConfig) !ModelRef`
  - `is_valid() bool`, `name() string`, `version() string`, `method() EstimationMethod`, `equals(other ModelRef) bool`, `view() ModelView`.
- **`ModelView`**: non-owning borrowed struct (no `destroy()`).

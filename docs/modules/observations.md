# Module `observations` (Root)

Canonical owner of generic `Observation[T]` and `Estimate[T]`, `ReadPolicy`,
freshness enforcement (`require_fresh`), physical unit conversion preserving
uncertainty semantics, and inverse-variance scalar estimate fusion.

- **Import:** `import observations`
- **Dependencies:** `observations.quality`, `observations.provenance`, `observations.uncertainty`, `base.errors`, `base.clock`, `kernels.units`, `math`, `time`
- **Error code block:** `200000..200099`

## Constants & Error Codes

Root module `observations` re-maps lower-layer provenance/uncertainty/units
errors into its own disjoint code block (`200000..200099`), destroying any
consumed lower-layer error exactly once before returning:

- `pub const version = '0.3.0'`

| Constant | Code | `base.errors.Code` | Raised by |
| --- | --- | --- | --- |
| `err_uninitialized` | `200001` | `invalid_input` | Methods/functions called on invalid/zero-value `Observation[T]` or `Estimate[T]` |
| `err_invalid_observation` | `200002` | `invalid_input` | `new_observation*`, `new_absent_observation` (invalid source/time/quality or presence/quality mismatch) |
| `err_invalid_estimate` | `200003` | `invalid_input` | `new_estimate`, `new_absent_estimate`, `fuse_scalar_estimates` (invalid source/model/time/quality or presence mismatch) |
| `err_missing_value` | `200004` | `not_found` | `require_value`, `require_fresh*`, `fuse_scalar_estimates` on absent (`.unknown`/`.bad`) reading |
| `err_unusable_quality` | `200005` | `invalid_input` | `require_value`, `require_fresh*`, `fuse_scalar_estimates` when quality fails `UsabilityPolicy` |
| `err_stale_observation` | `200006` | `timeout` | `require_fresh*`, `fuse_scalar_estimates` when `age > max_age` |
| `err_clock_domain_mismatch` | `200007` | `conflict` | `age_at`, `is_fresh`, `require_fresh*`, `evaluate_freshness`, `fuse_scalar_estimates` on mismatched clock domain |
| `err_future_observation` | `200008` | `invalid_input` | `age_at`, `is_fresh`, `require_fresh*`, `evaluate_freshness`, `fuse_scalar_estimates` when `now < at` |
| `err_invalid_limit` | `200009` | `invalid_input` | `ReadPolicy.validate`, `is_fresh`, `require_fresh*`, `evaluate_freshness`, `fuse_scalar_estimates` (`max_age < 0`) |
| `err_invalid_unit` | `200010` | `invalid_input` | `new_observation*`, `new_estimate*`, `convert_*` (invalid `Unit` or invalid `Quantity`) |
| `err_unit_mismatch` | `200011` | `invalid_input` | `new_observation*`/`new_estimate` (`Quantity` unit != observation `unit`), `convert_*`/`fuse_scalar_estimates` (incompatible dimensions) |
| `err_nan_or_inf` | `200012` | `invalid_input` | `new_observation*`, `new_estimate`, `convert_*`, `fuse_scalar_estimates` (non-finite `f32`/`f64`/conversion result) |
| `err_invalid_policy` | `200013` | `invalid_input` | `ReadPolicy.validate`, `require_value`, `require_fresh*`, `fuse_scalar_estimates` (`.unset` `UsabilityPolicy`) |
| `err_invalid_uncertainty` | `200014` | `invalid_input` | `new_observation_with_uncertainty`/`new_estimate` (invalid `unc` or `unc.dim() != 1` for scalar `T`), `uncertainty_copy` (absent), `fuse_scalar_estimates` (interval/multi-dim or zero `std_dev`) |
| `err_overflow` | `200015` | `invalid_input` | `age_at`, `is_fresh`, `require_fresh*`, `evaluate_freshness`, `convert_*`, `fuse_scalar_estimates` (duration or uncertainty overflow) |

## Types

### `ReadPolicy`
Explicit freshness and quality acceptance policy (pure value struct, 0 heap allocs):
- `max_age time.Duration` (must be `>= 0`)
- `usability quality.UsabilityPolicy` (must not be `.unset`)
- `pub fn (p ReadPolicy) validate() !`

### `Observation[T]`
Typed physical observation combining mandatory `provenance.Source`,
`provenance.SampleTime`, `kernels.units.Unit`, `quality.Quality`, optional
value (`has_val == qual.has_value()` distinguishes absent readings from zero),
optional per-sample `sequence ?u64`, and optional `uncertainty.Uncertainty`.
Single-owner of provenance and uncertainty; generic payload `T` is copied by
value (shallow copy for pointer-bearing `T`). Call `destroy()` under `-gc none`.

- Constructors:
  - `new_observation[T](value T, source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Observation[T]` — requires `qual.has_value()`; rejects non-finite `f32`/`f64`; when `T` is `units.Quantity`, requires `value.is_valid()` and exact unit equality (dimension, scale, offset -> `err_unit_mismatch`).
  - `new_observation_with_uncertainty[T](value T, source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality, unc uncertainty.Uncertainty) !Observation[T]` — same checks plus mandatory valid `unc` (and `unc.dim() == 1` for scalar `T`: `f32`, `f64`, `i64`, `u64`, `int`, `bool`, `units.Quantity`).
  - `new_absent_observation[T](source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Observation[T]` — requires `!qual.has_value()` (`.unknown` or `.bad`); stores no value.
- Queries & Freshness:
  - `is_valid() bool`, `has_value() bool`, `has_uncertainty() bool`, `sequence() ?u64`, `with_sequence(seq u64) !Observation[T]`
  - `value() ?T` — returns `none` when invalid or absent (never `0`).
  - `require_fresh(now provenance.SampleTime, max_age time.Duration) !T` — enforces `is_valid()`, `has_value()` (`err_missing_value`), `quality.is_nominal()` (`err_unusable_quality`), same clock domain (`err_clock_domain_mismatch`), `now >= at` (`err_future_observation`), and `age <= max_age` (`err_stale_observation`).
  - `require_fresh_with_policy(now provenance.SampleTime, policy ReadPolicy) !T` — same checks with explicit `ReadPolicy`.
  - `require_value(usability quality.UsabilityPolicy) !T` — enforces quality policy without freshness check.
  - `age_at(now provenance.SampleTime) !time.Duration`
  - `is_fresh(now provenance.SampleTime, max_age time.Duration) !bool`
  - `evaluate_freshness(now provenance.SampleTime, max_age time.Duration) !Observation[T]` — returns cloned `Observation[T]` whose quality is downgraded via `mark_stale(.expired)` if `age > max_age` (leaving `.unknown`/`.bad` unchanged).
  - `source_view() provenance.SourceView`, `sample_time() provenance.SampleTime`, `unit() units.Unit`, `quality() quality.Quality`, `uncertainty_kind() ?uncertainty.UncertaintyKind`, `uncertainty_copy() !uncertainty.Uncertainty`.
- Lifecycle: `clone() Observation[T]`, `destroy()` (idempotent).

### `Estimate[T]`
Typed inferred/estimated physical quantity requiring mandatory `provenance.ModelRef`
in addition to `provenance.Source`, `provenance.SampleTime`, `units.Unit`,
`quality.Quality`, and (when present) mandatory `uncertainty.Uncertainty`.
Single-owner heap type: call `destroy()` under `-gc none`.

- Constructors:
  - `new_estimate[T](value T, source provenance.Source, model provenance.ModelRef, at provenance.SampleTime, unit units.Unit, qual quality.Quality, unc uncertainty.Uncertainty) !Estimate[T]` — requires `qual.has_value()`, `unc.is_valid()`, `unc.dim() == 1` for scalar `T`, and exact unit equality when `T` is `units.Quantity`.
  - `new_absent_estimate[T](source provenance.Source, model provenance.ModelRef, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Estimate[T]` — requires `!qual.has_value()` (`.unknown` or `.bad`); no dummy value or synthetic zero uncertainty.
- Queries & Freshness: full parity with `Observation[T]` (`is_valid`, `has_value`, `has_uncertainty`, `value`, `require_fresh`, `require_fresh_with_policy`, `require_value`, `age_at`, `is_fresh`, `evaluate_freshness`, `source_view`, `sample_time`, `unit`, `quality`, `uncertainty_kind`, `uncertainty_copy`) plus `model_view() provenance.ModelView`.
- Lifecycle: `clone() Estimate[T]`, `destroy()` (idempotent).

## Unit Conversion & Scalar Fusion

- `convert_observation_f64(obs Observation[f64], target units.Unit) !Observation[f64]`
- `convert_estimate_f64(est Estimate[f64], target units.Unit) !Estimate[f64]`
  - Validates dimensional compatibility via `kernels.units`.
  - For present values, converts value via `units.Quantity.convert(target)`.
  - For attached uncertainty, let `r = src.scale() / target.scale()`:
    - `.scalar_std_dev`: scales by `|r|` via exponent-safe 106-bit scaling (affine offset cancels in differences; positive values underflowing to `0.0` fail closed with `err_overflow`).
    - `.interval`: converts both absolute endpoints with exact directed outward rounding so the converted enclosure contains the exact affine-transformed endpoints.
    - `.covariance`: scales the 1x1 variance by `r^2` via exponent-safe 106-bit scaling (e.g. `4.0 m^2 -> 4e-6 km^2`; positive variance underflowing to `0.0` fails closed with `err_overflow`).
  - For absent observations/estimates, checks dimensional compatibility and preserves absence.
- `fuse_scalar_estimates(a Estimate[f64], b Estimate[f64], fused_source provenance.Source, fused_model provenance.ModelRef, now provenance.SampleTime, policy ReadPolicy) !Estimate[f64]`
  - Enforces `policy`, freshness at `now` in the same clock domain for both `a` and `b`, dimensional compatibility (converting `b` into `a.unit()`), strictly positive scalar `std_dev` on both (`err_invalid_uncertainty` for `.interval`, multi-dim covariance, or zero variance), inverse-variance fusion via `uncertainty.fuse_scalar_gaussian`, and semilattice quality join via `quality.combine`.
  - **Freshness monotonicity:** sets the fused estimate's `SampleTime` to `min(a.sample_time(), b.sample_time())` (oldest contributing input), so fusion never makes near-expired inputs appear freshly sampled.
- `fuse_scalar_estimates_batch(estimates []Estimate[f64], fused_source provenance.Source, fused_model provenance.ModelRef, now provenance.SampleTime, policy ReadPolicy) !Estimate[f64]`
  - Validates `policy`, `fused_source`, `fused_model`, `now`, non-empty `estimates`, freshness/usability of every input at `now`, dimensional compatibility (converting every input value and scalar `std_dev` into `estimates[0].unit()` before weighting with zero per-item heap allocation), strictly positive scalar `std_dev` (or 1x1 covariance), associative semilattice `quality.combine`, and oldest-timestamp freshness monotonicity.
  - Delegates numeric accumulation to `uncertainty`'s 106-bit exponent-scaled canonical dyadic tree (unrolled in 64-element blocks) so fused value and uncertainty are resistant to catastrophic cancellation and extreme dynamic ranges.
- **`ScalarEstimateFusionPart`**, `reduce_scalar_estimates_partition(estimates []Estimate[f64], start_index int, target_unit units.Unit, now provenance.SampleTime, policy ReadPolicy) !ScalarEstimateFusionPart`, and `finalize_scalar_estimate_partitions(parts []ScalarEstimateFusionPart, fused_source provenance.Source, fused_model provenance.ModelRef) !Estimate[f64]`
  - Explicit partitionable map-reduce API binding `(target_unit, now, policy)` into each partition and verifying exact agreement at finalization, unconditionally producing bit-for-bit identical fused value, uncertainty, quality, and oldest `SampleTime` to `fuse_scalar_estimates_batch` across arbitrary worker counts and unaligned chunk splits; fails closed on uninitialized, unit-mismatched, policy-mismatched (`err_invalid_policy`), `now`-mismatched (`err_invalid_estimate`), clock-domain-mismatched, or non-contiguous partitions. Single-owner heap type; call `destroy()` idempotently under `-gc none`.

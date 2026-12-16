# Architecture — `radoxv/observations`

`radoxv/observations` is the canonical Phase 07 owner of typed physical
observations and statistical estimates in the `radoxv` V6 ecosystem. It serves
IoT telemetry (`iot.device`), robotics sensors/frames/fusion (`robotics.sensors`,
`robotics.frames`, `robotics.fusion`), and scientific/simulation pipelines
without pulling in transport, hardware abstraction, or storage frameworks.

## 1. Strictly Acyclic 3-Layer Import DAG

External runtime dependencies are strictly limited to:
- `radoxv/base` (`base.errors`, `base.types`, `base.clock`)
- `radoxv/kernels` (`kernels`, `kernels.units`, `kernels.numeric`, `kernels.stats`; transitively depends on `radoxv/memory`)
- Audited V `vlib` primitives (`math`, `time`)

```text
Layer 0 (external pinned runtime dependencies):
  base.errors, base.types, base.clock
  kernels, kernels.units, kernels.numeric, kernels.stats  (+ transitive memory)
  vlib: math, time

Layer 1 (independent leaf submodules):
  observations.quality      -> base.errors
  observations.provenance   -> base.errors, base.types, base.clock, time
  observations.uncertainty  -> base.errors, kernels, kernels.numeric, math

Layer 2 (canonical root surface):
  observations              -> observations.quality, observations.provenance,
                               observations.uncertainty, base.errors,
                               base.clock, kernels.units, math, time

Layer 3 (bounded telemetry windows & statistical reduction):
  observations.series       -> observations, observations.quality,
                               observations.provenance, observations.uncertainty,
                               base.errors, base.clock, kernels, kernels.units,
                               kernels.stats, math, time
```

Every runtime import is statically verified against the allow-list in
[`tools/check_imports.py`](../tools/check_imports.py). No submodule name collides
with V `vlib` top-level modules (`vlint` rule `build-submodule-vlib-conflict`).
DRIFT (`drift_v`) is strictly excluded from production code and resides only in
`tools/drift/`.

## 2. Disjoint Error Code Registry (`200000..202999`)

`observations` owns the inclusive error-code block `200000..202999`:

| Module | Assigned Range | Scope |
| --- | --- | --- |
| `observations` | `200000..200099` | `Observation[T]`, `Estimate[T]`, freshness, unit conversion, scalar & batch fusion |
| `observations.quality` | `200100..200199` | `Status`, `Reason`, diagnostic flags, `UsabilityPolicy`, `Quality` |
| `observations.provenance` | `200200..200299` | `ClockDomain`, `SampleTime`, `Source`, `ModelRef` |
| `observations.uncertainty` | `200300..200399` | `Interval`, `Covariance`, `CholeskyFactor`, `Uncertainty`, Mahalanobis, Gaussian & batch fusion |
| `observations.series` | `200400..200499` | `Window[T]`, `WindowConfig`, `ReductionConfig`, `summarize_f64`, `estimate_mean_f64`, `SlidingMedian`, `SlidingExtrema`, `TimedSlidingExtrema` |
| Reserved | `200500..202999` | Future `observations` extensions |

All errors are created via `base.errors.new_literal(code, category, literal_message)`
with zero heap-allocated message strings.

## 3. Progressive Dogfooding of Lower Layers

- **Clocks (`base.clock`):** `SampleTime` wraps `clock.Instant` (monotonic OS
  or `ManualClock` domain IDs) and `clock.Timestamp` (RFC3339 civil UTC with
  zero heap pointers) rather than redefining clock types.
- **Validated identifiers (`base.types`):** `Source` and `ModelRef` validate and
  own identifiers using `base.types.TypedId[T]` (UTF-8, non-empty, no NUL or
  ASCII control bytes).
- **Physical units (`kernels.units`):** `Observation[T]`, `Estimate[T]`, and
  `Window[T]` carry `units.Unit` and convert scalar readings using
  `units.Quantity.convert`, preserving affine offset physics for uncertainty:
  with linear ratio `r = src.scale() / target.scale()`, standard deviation
  scales by `|r|`, covariance entries scale by `r^2`, and absolute interval
  endpoints convert affinely with offsets applied.
- **Compensated numerics and online statistics (`kernels.numeric`, `kernels.stats`):**
  `Covariance.trace()` and `mahalanobis_sq()` use `kernels.numeric` compensated
  reductions; `series.estimate_mean_f64` uses `kernels.stats.Moments` (Welford
  online mean/variance).

## 4. Explicit Guarantee Boundaries (What This Library Does NOT Promise)

- **No hardware drivers or wire protocols:** `observations` defines in-memory
  domain contracts inspired by ROS2 and OPC UA semantics; it does not implement
  DDS, MQTT, OPC UA binary codecs, or sensor HALs.
- **No automatic clock synchronization or NTP repair:** `SampleTime` isolates
  clock domains and fails closed on domain mismatch (`err_clock_domain_mismatch`)
  or backward wall-clock jumps (`err_future_sample`). `.monotonic_local`
  (`domain_id == 0`) is strictly process-local; remote host or hardware sensor
  ticks must be tagged via `from_device_clock(clock_id, ticks_ns)`.
- **No safety-critical certification or WCET proof:** Passing unit, law,
  sanitizer, and DRIFT checks does not constitute IEC 61508 / ISO 26262
  functional safety certification or worst-case execution time verification.
- **No implicit correlation tracking in independent fusion:** `fuse_scalar_gaussian`,
  `fuse_covariance_gaussian`, `fuse_covariance_gaussian_into`, and
  `combine_independent` assume statistically independent inputs; fusing
  correlated estimates without explicit cross-covariance or Covariance
  Intersection is the caller's responsibility.
- **Scalar vs vector payload scope in `v0.1.0`:** Automatic NaN/Inf rejection
  and `unc.dim() == 1` enforcement apply to scalar payloads (`f32`, `f64`,
  `i64`, `u64`, `int`, `bool`, `kernels.units.Quantity`, which also requires
  exact unit equality with the observation's `unit`). Fixed-size vector
  payloads (e.g. `[3]f64`) can carry `N x N` `Covariance`, with element
  finiteness validated by the caller; multivariate `Estimate` fusion operates on
  `[]f64` + `Covariance` via `uncertainty.fuse_covariance_gaussian*`.
- **No deep ownership over arbitrary generic `T` payloads:** `Observation[T]`,
  `Estimate[T]`, and `Window[T]` own their provenance, model, and uncertainty
  storage; generic payload `T` is copied by value (shallow copy if `T` embeds
  pointers or slices; see [ownership and lifetime](ownership-lifetime.md)).

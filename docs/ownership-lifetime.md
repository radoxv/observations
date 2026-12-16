# Ownership, Lifetime (`-gc none`), Precision, and Error Atomicity

This document specifies the memory ownership, `-gc none` cleanup, concurrency,
numerical precision, and error-atomicity contracts for `radoxv/observations`
under both **V default GC** and **`-gc none`** (target invariant: 0 leaks and
0 ASan/UBSan findings via `make lsan` across all native test suites and public
examples).

---

## 1. Dual-Mode Ownership Matrix (GC Default & `-gc none`)

| Category | Public types | Cleanup under `-gc none` | Copy rule |
| --- | --- | --- | --- |
| **Pure value structs & enums (0 heap)** | `quality.Status`, `quality.Reason`, `quality.UsabilityPolicy`, `quality.Quality`, `provenance.ClockDomain`, `provenance.SampleTime`, `provenance.EstimationMethod`, `uncertainty.UncertaintyKind`, `uncertainty.Interval`, `uncertainty.CovarianceConfig`, `observations.ReadPolicy`, `series.OverflowPolicy`, `series.OrderPolicy`, `series.WindowConfig`, `series.UncertaintyMode`, `series.ReductionConfig`, `series.SeriesSummary`, `series.SlidingMedianConfig`, `series.MedianSlot` (instance-local handle), `series.Extrema`, `series.SlidingExtremaConfig`, `series.TimedSlidingExtremaConfig` | None | Freely copyable value types |
| **Config structs with borrowed strings** | `provenance.SourceConfig`, `provenance.ModelConfig` | Caller owns input strings; constructors clone strings into owned objects | Valid for duration of constructor / `.validate()` call |
| **Non-owning borrowed views** | `provenance.SourceView`, `provenance.ModelView` (and `string` getters on `Source`/`ModelRef`) | **Never free or destroy** | Valid strictly while the owning `Source`, `ModelRef`, `Observation[T]`, `Estimate[T]`, or `Window[T]` slot remains alive |
| **Single-owner cloneable heap types** | `provenance.Source`, `provenance.ModelRef`, `uncertainty.Covariance`, `uncertainty.CholeskyFactor`, `uncertainty.ScalarFusionPart`, `uncertainty.Uncertainty`, `observations.Observation[T]`, `observations.Estimate[T]`, `observations.ScalarEstimateFusionPart` | Call `destroy()` idempotently once owned use ends | **Single owner only (shallow copies forbidden for destruction):** use `.clone()` to deep-clone owned metadata/buffers; note that `T` in `Observation[T]`/`Estimate[T]` is copied by value (shallow copy if `T` contains pointers) |
| **Non-copyable single-owner container** | `series.Window[T]`, `series.SlidingMedian`, `series.SlidingExtrema`, `series.TimedSlidingExtrema` | Call `destroy()` idempotently once owned use ends | **Non-copyable by contract (no `.clone()`):** shallow copying aliases internal backing buffers and causes double-free/UAF; inspect via zero-alloc accessors (`value_at`, `median`, `value_of`, `min`, `max`, `extrema`) or `at_clone`/`latest_clone` for owned `Window[T]` element copies |
| **Owned result slices** | `[]f64` mean vector returned by `uncertainty.fuse_covariance_gaussian` | Caller owns returned slice and frees it under `-gc none` (`unsafe { mean.free() }`) along with `cov.destroy()` (or use `fuse_covariance_gaussian_into`) | Independent heap allocation per call |
| **Errors (`IError`)** | All `base.errors.new_literal(...)` returns | Release with `base.errors.destroy_error(err)` when handling errors without propagating | Static-literal message payload; only the `IError` box allocates on error paths |

---

## 2. Explicit Lifetime, Payload, and Concurrency Rules

### A. Generic Payload `T` in `Observation[T]`, `Estimate[T]`, and `Window[T]`
1. `Observation[T]` owns its `provenance.Source` and optional `uncertainty.Uncertainty`.
2. `Estimate[T]` owns its `provenance.Source`, `provenance.ModelRef`, and optional `uncertainty.Uncertainty`.
3. `Window[T]` owns its backing ring slice and every stored `Observation[T]`. On `push(obs)`, `Window[T]` clones `obs` (so the caller retains ownership of `obs`). On eviction (`overwrite_oldest`, `prune_older_than`), `clear()`, or `destroy()`, `Window[T]` calls `destroy()` on every evicted/stored `Observation[T]`. On `pop()`, ownership of the removed `Observation[T]` transfers to the caller (who must call `destroy()`).
4. **Payload `T` value contract:** `T` is copied by value and is **not** recursively cloned or destroyed by `Observation[T]`, `Estimate[T]`, or `Window[T]` (matching `base.types.NonEmptyArray[T]`). Value payloads (`f64`, `f32`, `i64`, `u64`, `int`, `bool`, `kernels.units.Quantity`, fixed-size numeric structs) are completely independent and leak-free. If a caller stores a pointer-bearing custom struct as `T`, the payload acts as a borrowed value across every clone, extracted value, and window entry, and the caller must keep the underlying payload storage alive until the **last** referencing observation, estimate, extracted value, and window entry is destroyed.

### B. Copy-on-Construction Boundary
Constructors (`new_observation`, `new_observation_with_uncertainty`, `new_estimate`, `from_covariance`, `Window.push`) **clone** heap-owning input arguments (`Source`, `ModelRef`, `Covariance`, `Uncertainty`, `Observation[T]`) rather than stealing pointers. Callers always retain clean, unconditional ownership of the arguments they pass in, eliminating ambiguous partial-move cleanup on error paths under `-gc none`.

### C. Idempotent `destroy()`
Every single-owner type zeros its pointers, lengths, and validity flags in `destroy()` so repeated calls to `destroy()` are safe no-ops and subsequent method calls fail closed (`is_valid() == false`, returning `err_uninitialized`).

### D. Concurrency Model
All types in `radoxv/observations` are **single-owner / externally synchronized** (not internally locked). Immutable read-only sharing of constructed objects without concurrent mutation or destruction is safe; mutating a `Window[T]` or destroying shared instances requires external synchronization. Deterministic virtual clocks (`base.clock.ManualClock`) are internally synchronized by `radoxv/base`.

---

## 3. Error Atomicity Matrix

| Module | Operations | Observable state on error |
| --- | --- | --- |
| `observations.quality` | `new_quality`, `combine`, `with_flags`, `mark_stale`, `is_usable` | Pure value operations; zero side effects |
| `observations.provenance` | `new_source*`, `new_model*`, `from_*`, `age_at`, `is_fresh_at`, `require_fresh_at`, `compare_in_domain` | Pure constructors/queries; partial allocations cleaned up on validation error |
| `observations.uncertainty` | `new_interval`, `new_covariance*`, `from_*`, `add`, `scale_linear`, `propagate_linear`, `mahalanobis_sq`, `fuse_*`, `copy_into` | Pure operations or pre-validated `copy_into`; all temporary Cholesky/Joseph scratch matrices freed via `defer` on every error path; `dst` untouched on `copy_into` error |
| `observations` | `new_observation*`, `new_estimate*`, `require_fresh*`, `require_value`, `evaluate_freshness`, `convert_*`, `fuse_scalar_estimates` | Pure constructors/queries; receiver untouched; partial clones freed on failure |
| `observations.series` | `Window.push` | Full validation (unit, domain, monotonicity, overflow `.reject`) completes before cloning or mutating `len`, `head`, `evicted`, or ring slots; failed `push` leaves window state bit-for-bit unchanged |
| `observations.series` | `Window.prune_older_than` | Two-phase validation: validates `now`, `max_age`, domain, and non-future timestamps across all entries before evicting/destroying a single element |
| `observations.series` | `collect_fresh_values_into` | Two-phase validation: checks domain, non-future timestamps, and counts usable fresh elements against `dst.len` before writing a single element into `dst` |
| `observations.series` | `summarize_f64`, `estimate_mean_f64` | Read-only over `&Window[f64]`; window never mutated; temporary objects freed on failure |
| `observations.series` | `SlidingMedian.push`, `push_slot`, `remove`, `median`, `value_of` | Validates initialization, finiteness (`NaN`/`±Inf`), generation limit, and slot handle generation before mutating heaps, slot table, FIFO links, or eviction counter |
| `observations.series` | `SlidingExtrema.push`, `TimedSlidingExtrema.push`, `prune` | Two-phase validation checks initialization, finiteness, clock domain, monotonic `at`/`now`, age representability, and `.reject` capacity before expiring or mutating rings/deques |
| `observations.uncertainty` | `CholeskyFactor.rank1_update_in_place`, `rank1_downdate_in_place` | Computes entire updated lower-triangular factor into scratch first (including `chol_cancel_eps` and compensated fallback); any error leaves `f` bit-for-bit untouched |

---

## 4. `vlint` & Pinned V `-gc none` Notes

- `vlint.toml` enforces schema `version = 2` with `gc_none = true` and `v_version` matched to `.v-version`.
- All `or {}` blocks handling errors either propagate or call `base.errors.destroy_error(err)` (`mem-or-err-leak`).
- All slices are pre-sized with explicit `cap` before `<<` (`mem-append-uncapped-alloc`).
- Methods avoid returning `!R` containing pointers from `&T` receivers when avoidable (preferring value receivers or free functions) to prevent pinned-V escape-analysis `memdup` leaks under `-gc none`.
- Narrow scalar Result unwraps (`!bool`, `!u8`) are isolated from owning stack structs whenever needed to avoid `vlang/v#33658` leaks under LSan.

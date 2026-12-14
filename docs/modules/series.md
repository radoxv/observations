# Module `observations.series`

Bounded telemetry observation windows (`Window[T]`) with explicit overflow and
ordering policies, freshness pruning, conservation-checked `SeriesSummary`,
statistical `Estimate[f64]` reduction via `kernels.stats.Moments`,
error-atomic `collect_fresh_values_into`, and bounded `O(log W)` running median
(`SlidingMedian`) backed by two indexed binary heaps.

- **Import:** `import observations.series`
- **Dependencies:** `observations`, `observations.quality`, `observations.provenance`, `observations.uncertainty`, `base.errors`, `base.clock`, `kernels`, `kernels.units`, `kernels.stats`, `math`, `time`
- **Error code block:** `200400..200499`

## Constants & Error Codes

`observations.series` re-maps lower-layer errors into its own disjoint block
(`200400..200499`), releasing any consumed lower-layer error once before return:

- `pub const max_window_capacity = 1_048_576`

| Constant | Code | `base.errors.Code` | Raised by |
| --- | --- | --- | --- |
| `err_invalid_config` | `200401` | `invalid_input` | `WindowConfig.validate`, `new_window`, `ReductionConfig.validate`, `estimate_mean_f64`, `SlidingMedianConfig.validate`, `new_sliding_median` |
| `err_uninitialized` | `200402` | `invalid_input` | Operations on invalid/destroyed `Window[T]` or `SlidingMedian` |
| `err_window_full` | `200403` | `limit_exceeded` | `Window.push` when full under `OverflowPolicy.reject` |
| `err_clock_domain_mismatch` | `200404` | `conflict` | `push`, `prune_older_than`, `summarize_f64`, `estimate_mean_f64`, `collect_fresh_values_into` on mismatched clock domain |
| `err_non_monotonic_time` | `200405` | `invalid_input` | `Window.push` when `OrderPolicy` (`.non_decreasing` / `.strictly_increasing`) is violated |
| `err_unit_mismatch` | `200406` | `invalid_input` | `Window.push` when `obs.unit()` differs from `expected_unit` (dim, scale, or offset) |
| `err_insufficient_samples` | `200407` | `invalid_input` | `estimate_mean_f64` when `usable_count < cfg.min_samples`; `SlidingMedian.median` on empty window |
| `err_invalid_observation` | `200408` | `invalid_input` | `Window.push` on invalid `Observation[T]` |
| `err_out_of_bounds` | `200409` | `invalid_input` | `collect_fresh_values_into` when `usable_count > dst.len` |
| `err_invalid_policy` | `200410` | `invalid_input` | `prune_older_than` (`max_age < 0` or invalid `now`), `summarize_f64`, `estimate_mean_f64`, `collect_fresh_values_into` (invalid `ReadPolicy` or invalid `now`) |
| `err_invalid_model` | `200411` | `invalid_input` | `estimate_mean_f64` on invalid `ModelRef` |
| `err_invalid_source` | `200412` | `invalid_input` | `estimate_mean_f64` on invalid `Source` |
| `err_future_observation` | `200413` | `invalid_input` | `prune_older_than`, `summarize_f64`, `estimate_mean_f64`, `collect_fresh_values_into` when any entry has `at > now` |
| `err_overflow` | `200414` | `invalid_input` | `prune_older_than`, `summarize_f64`, `estimate_mean_f64`, `collect_fresh_values_into` (age delta `> max_i64` ns or non-finite moments overflow); `SlidingMedian.push*` generation counter overflow |
| `err_nan_or_inf` | `200415` | `invalid_input` | `SlidingMedian.push` / `push_slot` on `NaN` or `±Inf` input |
| `err_invalid_slot` | `200416` | `invalid_input` | `SlidingMedian.remove` / `value_of` on invalid, evicted, cleared, or wrong-generation `MedianSlot` |

## Policies & Configs (`.unset` Fails Closed, Explicit `.validate() !`)

- **`OverflowPolicy`**: `.unset`, `.reject` (error-atomic `err_window_full`), `.overwrite_oldest` (destroys evicted observation cleanly).
- **`OrderPolicy`**: `.unset`, `.non_decreasing`, `.strictly_increasing`, `.unordered`. Checked against the **currently retained newest entry** when `len > 0` (when emptied via `pop`/`prune`/`clear`, the next valid sample in the locked domain starts fresh).
- **`WindowConfig`**: `capacity int` (`1..max_window_capacity`), `overflow OverflowPolicy`, `order OrderPolicy`, `expected_unit units.Unit`; exposes `validate() !`.
- **`UncertaintyMode`**: `.unset`, `.sample_std_dev` (`ddof=1`, needs `>= 2` usable), `.standard_error` (`std_dev(1) / sqrt(n)`, needs `>= 2` usable), `.min_max_interval` (`[min, max]`, needs `>= 1` usable).
- **`ReductionConfig`**: `read observations.ReadPolicy`, `min_samples int`, `uncertainty_mode UncertaintyMode`; exposes `validate() !`.

## `Window[T]` (Non-Copyable Single-Owner Bounded Ring)

- `new_window[T](cfg WindowConfig) !Window[T]`
- `is_valid() bool`, `len() int`, `cap() int`, `is_empty() bool`, `is_full() bool`, `evicted_count() u64`, `expected_unit() units.Unit`
- **Zero-allocation element accessors (`0 <= index < len`, `0` = oldest):**
  - `value_at(index int) ?T`
  - `quality_at(index int) ?quality.Quality`
  - `sample_time_at(index int) ?provenance.SampleTime`
  - `source_view_at(index int) ?provenance.SourceView` (borrowed view valid while `w` retains the slot)
- `push(obs observations.Observation[T]) !` — validates `obs.is_valid()`, exact unit match (`dim`, `scale`, `offset`), clock domain consistency (locked on first accepted push until `clear()` — NOT reset when `pop()` or `prune_older_than()` empties the window), `OrderPolicy` against retained newest entry, and `OverflowPolicy` **before** mutating state; clones `obs` into the ring.
- `pop() ?observations.Observation[T]` — removes oldest observation and transfers ownership to caller (caller must call `destroy()`).
- `at_clone(index int) ?observations.Observation[T]` — returns independent owned clone at `0 <= index < len` (`0` = oldest), or `none` if out of bounds/uninitialized.
- `latest_clone() ?observations.Observation[T]` — returns independent owned clone of newest entry, or `none` if empty.
- `prune_older_than(now provenance.SampleTime, max_age time.Duration) !int` — two-phase validation (rejects invalid `now`, negative `max_age`, domain mismatch, future sample `err_future_observation`, or age overflow `err_overflow` without mutating); destroys and removes every entry with `age > max_age` (works even for `.unordered` windows with expired middle entries); returns removed count. Preserves clock-domain lock even if emptied.
- `clear()` — destroys all stored entries, resets clock-domain lock, retains backing capacity, and **preserves** the lifetime `evicted_count()` counter.
- `destroy()` — destroys all stored entries, frees backing slice, idempotent.

## Summaries, Extraction & Statistical Reduction

- **`SeriesSummary`** (pure value struct, 0 heap allocs):
  `total_count`, `usable_count`, `absent_count`, `stale_count`, `rejected_quality_count`, `combined_quality quality.Quality`.
  - **Exact total classification precedence** (shared across `summarize_f64`, `estimate_mean_f64`, and `collect_fresh_values_into`; runs after validating `now`, `policy`, clock domain, and non-future/representable age for every sample):
    1. `!obs.has_value()` (`.unknown` / `.bad`) → `absent_count` (precedes staleness even if over-age)
    2. `age > policy.max_age` → `stale_count` (age-expired)
    3. `!obs.quality().is_usable(policy.usability)` → `rejected_quality_count` (in-age readings rejected by policy, including in-age `Status.stale`)
    4. otherwise → `usable_count` (folded into `combined_quality` via `quality.combine`; when `usable_count == 0`, `combined_quality = quality.unknown(.insufficient_samples)`)
  - Satisfies exact conservation: `usable_count + absent_count + stale_count + rejected_quality_count == total_count`.
- `summarize_f64(win &Window[f64], now provenance.SampleTime, policy observations.ReadPolicy) !SeriesSummary`
- `estimate_mean_f64(win &Window[f64], source provenance.Source, model provenance.ModelRef, now provenance.SampleTime, cfg ReductionConfig) !observations.Estimate[f64]`
  - Feeds fresh usable readings into `kernels.stats.Moments` (`.reject` NaN policy), combines qualities via `quality.combine`, checks `usable_count >= cfg.min_samples` (`err_insufficient_samples`), attaches uncertainty per `cfg.uncertainty_mode`, and sets the returned `Estimate`'s `SampleTime` to the **oldest contributing usable sample** (freshness monotonicity).
- `collect_fresh_values_into[T](win &Window[T], now provenance.SampleTime, mut dst []T, policy observations.ReadPolicy) !int`
  - Canonical `*_into(inputs..., mut dst, policy)` order. Two-phase validation ensures the **entire** `dst` buffer is untouched on domain mismatch, future sample, age overflow, invalid policy, or `usable > dst.len` (`err_out_of_bounds`).

## `SlidingMedian` (Bounded `O(log W)` Two-Heap Running Median)

- **`SlidingMedianConfig`**: `window_size int` (`1..max_window_capacity`); zero value fails closed via `validate() !` (`err_invalid_config`).
- **`MedianSlot`** (pure value handle, 0 heap allocs): opaque, instance-local generational handle (`is_valid() bool`, `slot_index() int`, `generation() u64`, `equals(other MedianSlot) bool`). Zero value fails closed (`is_valid() == false`, `slot_index() == -1`, `generation() == 0`). Remains stable across heap swaps, rebalancing, and unrelated evictions within the issuing `SlidingMedian` instance; becomes permanently invalid once its entry is evicted, removed, or cleared. Not isolated across distinct `SlidingMedian` instances.
- **`SlidingMedian`** (non-copyable single-owner bounded container, zero post-init heap allocations):
  - `new_sliding_median(cfg SlidingMedianConfig) !SlidingMedian` — pre-allocates the fixed-capacity slot table, lower max-heap, upper min-heap, and free-slot stack.
  - `is_valid() bool`, `len() int`, `cap() int`, `is_empty() bool`, `is_full() bool`, `evicted_count() u64`
  - `median() !f64` — `O(1)` query. Odd count returns the exact central sample; even count returns the correctly rounded (0.5 ULP), coordinate-wise monotonic, overflow-safe IEEE-754 binary64 midpoint (`(lo + hi) * 0.5` when finite, falling back to `0.5*lo + 0.5*hi` only on same-sign sum overflow — exact on subnormals, `[-1e308, +1e308]`, and `[-max_f64, +max_f64]`). Rejects uninitialized (`err_uninitialized`) or empty (`err_insufficient_samples`) windows.
  - `push(val f64) !` / `push_slot(val f64) !MedianSlot` — `O(log W)` insert with automatic oldest-entry FIFO eviction when `len() == cap()` (in-place slot reuse + root-boundary rebalance). Error-atomic: rejects uninitialized state (`err_uninitialized`), `NaN`/`±Inf` (`err_nan_or_inf`), or generation counter exhaustion (`err_overflow`) without mutating live state.
  - `contains_slot(slot MedianSlot) bool`, `value_of(slot MedianSlot) !f64` — `O(1)` generational handle check and lookup (`err_invalid_slot` on stale/evicted/invalid handles).
  - `pop_oldest() ?f64` — `O(log W)` removes and returns the oldest active sample, or `none` if empty/uninitialized.
  - `remove(slot MedianSlot) !` — `O(log W)` removes any active interior or boundary entry by generational handle, maintaining `slot <-> heap_pos` back-pointers and `|lo| - |hi| in {0, 1}`. Error-atomic on invalid/stale handles (`err_invalid_slot`).
  - `clear()` — `O(len)` resets active entries, invalidates all previously issued `MedianSlot` handles (monotonic generation counter is preserved), retains backing capacity, and preserves lifetime `evicted_count()`.
  - `destroy()` — frees all pre-allocated buffers idempotently under `-gc none`.

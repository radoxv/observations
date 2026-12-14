# Changelog

## [Unreleased]

## 0.2.0

- Add bounded `O(log W)` running median `series.SlidingMedian`, `series.SlidingMedianConfig`, and generational handle `series.MedianSlot` backed by two indexed binary heaps (lower max-heap + upper min-heap) and a fixed-capacity slot table with O(1) FIFO eviction tracking, overflow-safe even midpoint (`[-1e308, +1e308]`), zero post-init hot-path allocations, and idempotent `-gc none` `destroy()`.
- Add `series.err_nan_or_inf` (`200415`) and `series.err_invalid_slot` (`200416`) within the `observations.series` error registry (`200400..200499`).
- Add unit, boundary, differential-oracle (`O(W log W)` reference sort + full structural heap/slot/FIFO invariant verification), and DRIFT contract cases (`observations-series`) for `SlidingMedian`.
- Update CI dependency pins (`radoxv/base@v0.2.4`, `radoxv/memory@v0.2.0`, `radoxv/kernels@v0.3.0`) and enable `attach_drift_evidence: true` in `.github/workflows/release.yml`.

## 0.1.0

- Initial release of `radoxv/observations` (Phase 07 V6 ecosystem library).
- Add `observations.quality`: `Status`, `Reason`, diagnostic bitmask flags, `UsabilityPolicy`, and bounded join-semilattice `combine`.
- Add `observations.provenance`: clock-domain-isolated `SampleTime` (monotonic local, `base.clock.ManualClock`, UTC wall, and external device clocks), `Source`/`SourceConfig`/`SourceView`, and `ModelRef`/`ModelConfig`/`ModelView`.
- Add `observations.uncertainty`: closed `Interval` algebra, symmetric PSD `Covariance` with pivoted Cholesky validation, `mahalanobis_sq`, linear Jacobian propagation `J * Sigma * J^T`, overflow-safe scalar inverse-variance fusion, and Joseph-form multivariate Gaussian fusion.
- Add root `observations`: generic `Observation[T]` and `Estimate[T]` enforcing mandatory provenance, time, clock domain, unit, quality, and absence-distinct-from-zero semantics, `require_fresh` / `require_fresh_with_policy`, linear and affine unit conversion preserving uncertainty physics, and inverse-variance scalar estimate fusion.
- Add `observations.series`: bounded `Window[T]` ring with explicit `OverflowPolicy`/`OrderPolicy`, `prune_older_than`, `SeriesSummary` conservation accounting, statistical `estimate_mean_f64` backed by `kernels.stats.Moments`, and error-atomic `collect_fresh_values_into`.
- Add native unit, boundary, negative, and mathematical law suites, runnable offline telemetry example, `-gc none` ASan/LSan/UBSan 0-leak verification, `vlint` schema v2 policy, and 5 DRIFT behavior contracts.

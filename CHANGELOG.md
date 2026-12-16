# Changelog

## [Unreleased]

## 0.3.0

- Add bounded `O(1)` amortized monotonic-deque sliding window extrema trackers `series.SlidingExtrema` (`SlidingExtremaConfig`, `Extrema`) and monotonic time-horizon `series.TimedSlidingExtrema` (`TimedSlidingExtremaConfig`) with zero post-init allocations, IEEE-754 total-order signed-zero determinism (`-0.0 < +0.0`), error-atomic NaN/Inf/overflow/regressive-time rejection, and idempotent `-gc none` `destroy()`.
- Add persistent lower-triangular `uncertainty.CholeskyFactor` (`cholesky_from_covariance`) with `O(d^2)` orthogonal Givens `cholesky_rank1_update`, `O(d^2)` typical (`O(d^3)` 106-bit Double-Double fallback on near-singular row cancellation) orthogonal LINPACK `dchdd` `cholesky_rank1_downdate` (plus error-atomic `rank1_update_in_place` / `rank1_downdate_in_place` and `O(d^2)` `mahalanobis_sq` / `mahalanobis`), preserving immutable `Covariance` semantics and enforcing `chol_cancel_eps` consistently while separating non-PSD (`err_not_psd`), PSD-singular (`err_singular_covariance`), non-finite (`err_nan_or_inf`), and overflow (`err_overflow`).
- Add deterministic block-compensated scalar inverse-variance fusion `uncertainty.fuse_scalar_gaussian_batch` (`ScalarFusionPart`, `reduce_scalar_gaussian_partition`, `finalize_scalar_gaussian_partitions`) and root `observations.fuse_scalar_estimates_batch` (`ScalarEstimateFusionPart`, `reduce_scalar_estimates_partition`, `finalize_scalar_estimate_partitions`) using 106-bit Dekker double-double arithmetic, integer power-of-2 exponent scaling (`frexp`/`ldexp`), canonical multi-band non-overlapping numerator expansion, and a canonical dyadic reduction tree unrolled in 64-element blocks — bit-for-bit invariant across arbitrary worker counts and unaligned splits while resisting catastrophic cancellation across arbitrary permutations and extreme dynamic ranges.
- Add unit, boundary, negative, multiprecision differential-oracle, and 12 new DRIFT contract cases across `observations-series`, `observations-uncertainty`, and `observations-core` (72 contract cases total across 5 contracts).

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

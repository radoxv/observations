# Changelog

## [Unreleased]

## 0.1.0

- Initial release of `radoxv/observations` (Phase 07 V6 ecosystem library).
- Add `observations.quality`: `Status`, `Reason`, diagnostic bitmask flags, `UsabilityPolicy`, and bounded join-semilattice `combine`.
- Add `observations.provenance`: clock-domain-isolated `SampleTime` (monotonic local, `base.clock.ManualClock`, UTC wall, and external device clocks), `Source`/`SourceConfig`/`SourceView`, and `ModelRef`/`ModelConfig`/`ModelView`.
- Add `observations.uncertainty`: closed `Interval` algebra, symmetric PSD `Covariance` with pivoted Cholesky validation, `mahalanobis_sq`, linear Jacobian propagation `J * Sigma * J^T`, overflow-safe scalar inverse-variance fusion, and Joseph-form multivariate Gaussian fusion.
- Add root `observations`: generic `Observation[T]` and `Estimate[T]` enforcing mandatory provenance, time, clock domain, unit, quality, and absence-distinct-from-zero semantics, `require_fresh` / `require_fresh_with_policy`, linear and affine unit conversion preserving uncertainty physics, and inverse-variance scalar estimate fusion.
- Add `observations.series`: bounded `Window[T]` ring with explicit `OverflowPolicy`/`OrderPolicy`, `prune_older_than`, `SeriesSummary` conservation accounting, statistical `estimate_mean_f64` backed by `kernels.stats.Moments`, and error-atomic `collect_fresh_values_into`.
- Add native unit, boundary, negative, and mathematical law suites, runnable offline telemetry example, `-gc none` ASan/LSan/UBSan 0-leak verification, `vlint` schema v2 policy, and 5 DRIFT behavior contracts.

# Module `observations.uncertainty`

Explicit non-scalar uncertainty representation and propagation: scalar standard
deviation, closed interval enclosure `[lo, hi]`, symmetric positive
semi-definite `N x N` covariance matrices, Cholesky Mahalanobis distance,
linear Jacobian propagation `J * Sigma * J^T`, and scalar/multivariate Gaussian
fusion.

- **Import:** `import observations.uncertainty`
- **Dependencies:** `base.errors`, `kernels`, `kernels.numeric`, `math`
- **Error code block:** `200300..200399`

## Constants & Error Codes

- `pub const max_covariance_dim = 64`

| Constant | Code | `base.errors.Code` | Raised by |
| --- | --- | --- | --- |
| `err_invalid_kind` | `200301` | `invalid_input` | Reserved (unused) |
| `err_nan_or_inf` | `200302` | `invalid_input` | Non-finite inputs (`NaN`/`±Inf`) in `Interval`, `Covariance`, `Uncertainty`, or fusion |
| `err_negative_uncertainty` | `200303` | `invalid_input` | Negative `half_width`, `sigma`, `variance`, or diagonal variance |
| `err_invalid_interval` | `200304` | `invalid_input` | `new_interval` (`lo > hi`) or invalid `Interval` passed to `from_interval` |
| `err_invalid_dimension` | `200305` | `invalid_input` | `dim < 1 || dim > max_covariance_dim`, `out_dim < 1 || out_dim > max_covariance_dim`, or out-of-bounds `(row, col)` / `i` |
| `err_not_symmetric` | `200306` | `invalid_input` | `new_covariance` (`|M[i,j] - M[j,i]| > cfg.sym_tol`) |
| `err_not_psd` | `200307` | `invalid_input` | `new_covariance` / `propagate_linear` / `fuse_covariance_gaussian*` (negative diagonal, Cauchy-Schwarz violation, pivot `< -cfg.psd_tol`, or residual block entry `|A[i,j]| > cfg.psd_tol` on rank termination) |
| `err_singular_covariance` | `200308` | `invalid_input` | `mahalanobis_sq` / `mahalanobis` (non-PD `c`) or `fuse_covariance_gaussian*` (singular innovation `S = Sigma_a + Sigma_b`) |
| `err_dimension_mismatch` | `200309` | `invalid_input` | Slice length mismatch (`row_major`, `residual`, `jacobian`, `dst`, `mean_a`/`mean_b`) or mismatched matrix dimensions in `add`/`combine_independent`/`fuse_*` |
| `err_kind_mismatch` | `200310` | `invalid_input` | `std_dev`/`variance`/`interval`/`covariance_copy`/`to_covariance`/`variance_at`/`combine_independent` on incompatible `UncertaintyKind` (or multi-dim covariance for 1D `std_dev`/`variance`) |
| `err_uninitialized` | `200311` | `invalid_input` | Operations on invalid/zero-value `Interval`, `Covariance`, or `Uncertainty` |
| `err_overflow` | `200312` | `invalid_input` | Finite arithmetic overflow, positive `std_dev`/covariance diagonal underflowing to `0.0`, or covariance `add`/`scale_linear` violating PSD under rounding/subnormal underflow (`width`, `add`, `sub`, `scale`, `scale_linear`, `propagate_linear`, `fuse_*`) |
| `err_invalid_tolerance` | `200313` | `invalid_input` | `CovarianceConfig.validate`, `is_positive_definite` (non-finite or `< 0.0` tolerance) |
| `err_zero_variance` | `200314` | `invalid_input` | `fuse_scalar_gaussian` (`std_a == 0.0` or `std_b == 0.0`) |

## `Interval` (Closed Absolute Enclosure `[lo, hi]`, 0 Heap Allocations)

An `Interval` represents an **absolute physical enclosure** of the value (not a
relative error margin), so affine unit conversion shifts both endpoints.

- Constructors: `new_interval(lo f64, hi f64) !Interval`, `from_center_half_width(center f64, half_width f64) !Interval` (outward-rounded closed enclosure)
- Queries: `is_valid() bool`, `lower() f64`, `upper() f64`, `midpoint() f64` (always satisfies `iv.contains(iv.midpoint())`, including subnormal point intervals `[p, p]` and `[-max_f64, max_f64]`), `width() !f64` (rejects overflow), `half_width() !f64` (`(hi - lo) * 0.5`, falling back to `0.5*hi - 0.5*lo` on overflow; succeeds on `[-p, p] -> p` and `[-max_f64, max_f64] -> max_f64`), `contains(x f64) bool`, `overlaps(other Interval) bool`
- Algebra: `intersect(other Interval) ?Interval`, `hull(other Interval) !Interval`, `add(other Interval) !Interval` (outward-rounded), `sub(other Interval) !Interval` (outward-rounded), `scale(factor f64) !Interval` (outward-rounded; flips bounds when `factor < 0`).

## `Covariance` (Symmetric PSD `dim x dim`, Single-Owner Heap Type)

- **`CovarianceConfig`** (`sym_tol f64`, `psd_tol f64` in absolute variance units) with `validate() !` (both finite and `>= 0.0`; `0.0` enforces exact symmetry and exact non-negative pivots + exact zero residual block).
- Constructors:
  - `new_covariance(dim int, row_major []f64, cfg CovarianceConfig) !Covariance` — validates `1 <= dim <= max_covariance_dim`, `row_major.len == dim * dim`, finite entries, `|M[i,j] - M[j,i]| <= cfg.sym_tol` (stores overflow-safe exact symmetric average `a == b ? a : a*0.5 + b*0.5`), diagonal `>= 0.0`, Cauchy-Schwarz consistency, and pivoted Cholesky PSD verification (no pivot `< -cfg.psd_tol`, and on rank termination `p <= cfg.psd_tol` every remaining diagonal and off-diagonal entry in the trailing block must satisfy `|A[i,j]| <= cfg.psd_tol`).
  - `new_diagonal_covariance(variances []f64) !Covariance`
  - `new_isotropic_covariance(dim int, variance f64) !Covariance`
- Queries & Operations:
  - `is_valid() bool`, `dim() int`, `at(row int, col int) !f64`, `variance_at(i int) !f64`, `std_dev_at(i int) !f64`, `trace() !f64`, `copy_into(mut dst []f64) !int`
  - `is_positive_definite(tol f64) !bool`
  - `add(other Covariance) !Covariance` — independent sum `Sigma_a + Sigma_b`; propagates `psd_tol` additively (saturating on metadata overflow, `0.0` for 1x1), re-validates PSD on `dim > 1` (applying conservative upward diagonal rounding of at most `0.5*n*eps` relative on normal-range correlated rows only; correlated subnormal PSD violations fail closed with `err_overflow`)
  - `scale_linear(factor f64) !Covariance` — state scaling `factor * x` -> `factor^2 * Sigma` via exact 159-bit triple products; rejects positive diagonal underflowing to `0.0` with `err_overflow`, scales `psd_tol` proportionally (`0.0` for 1x1), re-validates PSD on `dim > 1` (conservative upward diagonal rounding of at most `0.5*n*eps` relative on normal-range correlated rows only; correlated subnormal PSD violations fail closed with `err_overflow`)
  - `propagate_linear(jacobian []f64, out_dim int, cfg CovarianceConfig) !Covariance` — computes `J * Sigma * J^T` for `out_dim x dim` row-major Jacobian `J`
  - `mahalanobis_sq(residual []f64) !f64`, `mahalanobis(residual []f64) !f64` — Cholesky solve `L y = r` (with cancellation-aware singularity detection and automatic 106-bit exponent-separated Shewchuk/DD forward-solve fallback on underflow/subnormals), returning `||y||_2^2` via `kernels.numeric.dot_compensated` and `||y||_2` via `kernels.numeric.norm_l2`; rejects singular/non-PD matrices with `err_singular_covariance`
  - `clone() Covariance`, `destroy()` (idempotent)

## `Uncertainty` (Tagged Union, Single-Owner Heap Type)

- **`UncertaintyKind`**: `.unset`, `.scalar_std_dev`, `.interval`, `.covariance`
- Constructors: `from_std_dev(sigma f64) !Uncertainty`, `from_variance(variance f64) !Uncertainty`, `from_interval(iv Interval) !Uncertainty`, `from_covariance(cov Covariance) !Uncertainty` (clones `cov`)
- Queries: `is_valid() bool`, `kind() UncertaintyKind`, `dim() int`, `std_dev() !f64` (`.scalar_std_dev` or 1x1 `.covariance`), `variance() !f64`, `interval() !Interval`, `covariance_copy() !Covariance`, `to_covariance() !Covariance` (`.covariance` or 1x1 from `.scalar_std_dev`), `variance_at(i int) !f64`
- Operations: `scale_linear(factor f64) !Uncertainty` (rejects positive `.scalar_std_dev` or covariance diagonal underflowing to `0.0` with `err_overflow`), `combine_independent(other Uncertainty) !Uncertainty` (`hypot` for scalar std_dev, Minkowski `add` for interval, matrix `add` for covariance)
- Lifecycle: `clone() Uncertainty`, `destroy()` (idempotent)

## Independent Gaussian Fusion

- `fuse_scalar_gaussian(mean_a f64, std_a f64, mean_b f64, std_b f64) !(f64, f64)`
  - Requires finite inputs and `std_a > 0`, `std_b > 0` (rejects `std == 0` with `err_zero_variance`, `std < 0` with `err_negative_uncertainty`).
  - Scale-normalized weights prevent `std^2` overflow up to `max_f64`.
- `fuse_covariance_gaussian(mean_a []f64, cov_a Covariance, mean_b []f64, cov_b Covariance, cfg CovarianceConfig) !([]f64, Covariance)`
- `fuse_covariance_gaussian_into(mean_a []f64, cov_a Covariance, mean_b []f64, cov_b Covariance, mut dst_mean []f64, cfg CovarianceConfig) !Covariance`
  - Computes innovation covariance `S = Sigma_a + Sigma_b` (rejecting overflow with `err_overflow` and singular/cancellation-singular `S` with `err_singular_covariance`), Cholesky solve for both Kalman gains `K_a = Sigma_a * S^{-1}` and `K_b = Sigma_b * S^{-1}` (eliminating `I - K_a` cancellation), fused mean `K_b * mean_a + K_a * mean_b`, and Joseph-form covariance `K_b * Sigma_a * K_b^T + K_a * Sigma_b * K_a^T` for numerical symmetry and PSD preservation.
  - `fuse_covariance_gaussian_into` is error-atomic on `dst_mean` (writes `dst_mean` only after all checks and covariance construction succeed).

## `CholeskyFactor` & `O(d^2)` Rank-1 Update / Downdate

- **`CholeskyFactor`** (single-owner heap container storing lower-triangular positive-definite `L` with `L * L^T = P`, `L[i,i] > 0`, `L[i,j] == 0` for `j > i`; preserves immutable `Covariance` semantics; call `destroy()` idempotently under `-gc none`):
  - `cholesky_from_covariance(cov Covariance) !CholeskyFactor` — strict positive-definite Cholesky factorization enforcing `chol_cancel_eps` with automatic 106-bit Double-Double and exact strict-PD verification (`err_singular_covariance` on PSD-singular or ghost-pivot matrices).
  - `is_valid() bool`, `dim() int`, `at(row int, col int) !f64`, `copy_into(mut dst []f64) !int`
  - `to_covariance(cfg CovarianceConfig) !Covariance` — reconstructs `L * L^T` via compensated summation and validates under `cfg`.
  - `mahalanobis_sq(residual []f64) !f64`, `mahalanobis(residual []f64) !f64` — `O(d^2)` fast forward solve with Higham componentwise forward-error monitoring and automatic 106-bit Double-Double / exact rational `PsdBigInt` fallback on ill-conditioned systems without refactorizing.
  - `cholesky_rank1_update(factor CholeskyFactor, alpha f64, v []f64) !CholeskyFactor` — immutable `O(d^2)` orthogonal Givens update computing `L' L'^T = L L^T + alpha * v v^T` (`alpha >= 0`), enforcing the same `chol_cancel_eps` strict-PD factor invariant as `cholesky_from_covariance`.
  - `cholesky_rank1_downdate(factor CholeskyFactor, alpha f64, v []f64) !CholeskyFactor` — immutable `O(d^2)` typical (`O(d^3)` 106-bit Double-Double and exact arbitrary-precision rational `PsdBigInt` fallback when Higham forward-error bounds or expansion capacity straddle `0` or `chol_cancel_eps`) orthogonal LINPACK `dchdd` downdate computing `L' L'^T = L L^T - alpha * v v^T` (`alpha >= 0`), cleanly separating non-PSD (`err_not_psd`), PSD-singular/cancellation (`err_singular_covariance`), non-finite (`err_nan_or_inf`), negative `alpha` (`err_negative_uncertainty`), and overflow (`err_overflow`).
  - `rank1_update_in_place(alpha f64, v []f64) !`, `rank1_downdate_in_place(alpha f64, v []f64) !` — error-atomic scratch-buffered in-place updates (zero partial mutation on rejection).
  - `clone() CholeskyFactor`, `destroy()` (idempotent).

## Deterministic Block-Compensated Scalar Gaussian Batch Fusion

- `pub const scalar_fusion_block_size = 64`
- **`ScalarFusionPart`** (single-owner heap container holding maximal canonical dyadic subtrees for `[start_index .. end_index)`; call `destroy()` idempotently under `-gc none`):
  - `is_valid() bool`, `len() int`, `start_index() int`, `end_index() int`, `clone() ScalarFusionPart`, `destroy()`
- `fuse_scalar_gaussian_batch(means []f64, stds []f64) !(f64, f64)` — 106-bit Dekker double-double inverse-variance fusion with integer power-of-2 exponent scaling (`frexp`/`ldexp`), canonical multi-band non-overlapping numerator expansion (surviving arbitrary >110-bit cancellations across any permutation such as `[-1e308, 42.0, +1e308]`), and a canonical dyadic reduction tree unrolled in 64-element blocks (zero heap allocations in reduction nodes when all standard deviations share a single odd mantissa on ordinary dynamic ranges; allocates canonical per-mantissa `SfMantGroup` storage when multiple distinct odd mantissas are present and exact rational `PsdBigInt` scratch on severe cross-mantissa cancellation); preserves bit-exact singleton `(mean, sigma)` identity (including `max_f64`) and fails closed with `err_overflow` if `fused_std` underflows to `0.0`.
- `reduce_scalar_gaussian_partition(means []f64, stds []f64, start_index int) !ScalarFusionPart` & `finalize_scalar_gaussian_partitions(parts []ScalarFusionPart) !(f64, f64)` — independent worker/chunk map-reduce producing bit-for-bit identical output to `fuse_scalar_gaussian_batch` across arbitrary worker counts and unaligned split points; rejects empty, uninitialized, overlapping, or non-contiguous partitions.

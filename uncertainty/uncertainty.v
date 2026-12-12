// Module uncertainty represents explicit non-scalar measurement and estimator
// uncertainty: scalar standard deviation, closed intervals [lo, hi], symmetric
// positive semi-definite NxN covariance matrices, Cholesky Mahalanobis distance,
// linear Jacobian propagation, and independent Gaussian fusion.
module uncertainty

import math
import base.errors
import kernels
import kernels.numeric

// Maximum supported covariance matrix dimension (64x64 = 4096 f64 elements).
pub const max_covariance_dim = 64

// Local stable error codes for module observations.uncertainty (200300..200399).
pub const err_invalid_kind = 200301
pub const err_nan_or_inf = 200302
pub const err_negative_uncertainty = 200303
pub const err_invalid_interval = 200304
pub const err_invalid_dimension = 200305
pub const err_not_symmetric = 200306
pub const err_not_psd = 200307
pub const err_singular_covariance = 200308
pub const err_dimension_mismatch = 200309
pub const err_kind_mismatch = 200310
pub const err_uninitialized = 200311
pub const err_overflow = 200312
pub const err_invalid_tolerance = 200313
pub const err_zero_variance = 200314

// UncertaintyKind tags the concrete uncertainty model. Zero value .unset fails closed.
pub enum UncertaintyKind {
	unset
	scalar_std_dev
	interval
	covariance
}

// Interval represents an absolute closed physical enclosure [lo, hi] with finite lo <= hi
// (absolute bounds of the measured value, not a relative error margin).
// Zero value Interval{} is invalid (is_valid() == false). Value type; 0 heap allocations.
pub struct Interval {
	lo    f64
	hi    f64
	valid bool
}

// new_interval constructs a closed Interval [lo, hi], rejecting non-finite bounds or lo > hi.
pub fn new_interval(lo f64, hi f64) !Interval {
	_ = lo
	_ = hi
	_ = math.is_finite(0.0)
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// from_center_half_width constructs [center - half_width, center + half_width] with finite checks.
pub fn from_center_half_width(center f64, half_width f64) !Interval {
	_ = center
	_ = half_width
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// is_valid reports whether iv is a validly constructed closed Interval.
pub fn (iv Interval) is_valid() bool {
	return iv.valid && math.is_finite(iv.lo) && math.is_finite(iv.hi) && iv.lo <= iv.hi
}

// lower returns the inclusive lower bound lo.
pub fn (iv Interval) lower() f64 {
	return iv.lo
}

// upper returns the inclusive upper bound hi.
pub fn (iv Interval) upper() f64 {
	return iv.hi
}

// midpoint returns a finite midpoint guaranteed to satisfy iv.contains(iv.midpoint())
// across all valid intervals including smallest positive subnormals and [-max_f64, max_f64].
pub fn (iv Interval) midpoint() f64 {
	if !iv.is_valid() {
		return 0.0
	}
	if iv.lo == iv.hi {
		return iv.lo
	}
	diff := iv.hi - iv.lo
	m := if math.is_finite(diff) {
		iv.lo + diff * 0.5
	} else {
		iv.lo * 0.5 + iv.hi * 0.5
	}
	if m < iv.lo {
		return iv.lo
	}
	if m > iv.hi {
		return iv.hi
	}
	return m
}

// width returns the finite interval width hi - lo, failing with err_overflow when hi - lo overflows.
pub fn (iv Interval) width() !f64 {
	_ = iv
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// half_width returns 0.5 * hi - 0.5 * lo (succeeds even on [-max_f64, max_f64] -> max_f64).
pub fn (iv Interval) half_width() !f64 {
	_ = iv
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// contains reports whether iv is valid and lo <= x && x <= hi (false on NaN).
pub fn (iv Interval) contains(x f64) bool {
	return iv.is_valid() && math.is_finite(x) && iv.lo <= x && x <= iv.hi
}

// overlaps reports whether two valid closed intervals share at least one point.
pub fn (iv Interval) overlaps(other Interval) bool {
	return iv.is_valid() && other.is_valid() && iv.lo <= other.hi && other.lo <= iv.hi
}

// intersect returns the non-empty closed intersection of two valid intervals, or none if disjoint.
pub fn (iv Interval) intersect(other Interval) ?Interval {
	if !iv.overlaps(other) {
		return none
	}
	lo := if iv.lo >= other.lo { iv.lo } else { other.lo }
	hi := if iv.hi <= other.hi { iv.hi } else { other.hi }
	return Interval{
		lo:    lo
		hi:    hi
		valid: true
	}
}

// hull returns the smallest closed interval enclosing both iv and other (join-semilattice).
pub fn (iv Interval) hull(other Interval) !Interval {
	_ = iv
	_ = other
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// add computes Minkowski interval addition [iv.lo + other.lo, iv.hi + other.hi].
pub fn (iv Interval) add(other Interval) !Interval {
	_ = iv
	_ = other
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// sub computes Minkowski interval subtraction [iv.lo - other.hi, iv.hi - other.lo].
pub fn (iv Interval) sub(other Interval) !Interval {
	_ = iv
	_ = other
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// scale multiplies iv by a finite factor, flipping endpoints when factor < 0.
pub fn (iv Interval) scale(factor f64) !Interval {
	_ = iv
	_ = factor
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// CovarianceConfig supplies explicit absolute matrix-entry tolerances (in variance units):
// - sym_tol: maximum accepted |M[i,j] - M[j,i]| before overflow-safe symmetric averaging.
// - psd_tol: maximum tolerated negative pivot / residual-block magnitude during pivoted Cholesky;
//   0.0 enforces exact non-negative pivots and exact zero residual block on rank termination.
pub struct CovarianceConfig {
pub:
	sym_tol f64
	psd_tol f64
}

// validate checks that sym_tol and psd_tol are finite and non-negative.
pub fn (c CovarianceConfig) validate() ! {
	_ = c
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// Covariance stores a validated symmetric positive semi-definite dim x dim matrix
// in row-major order. Single-owner heap container; call destroy() idempotently under -gc none.
pub struct Covariance {
	n     int
	valid bool
mut:
	data []f64
}

// new_covariance validates dimensions, finiteness, symmetry (within cfg.sym_tol),
// and positive semi-definiteness via pivoted Cholesky (within cfg.psd_tol).
pub fn new_covariance(dim int, row_major []f64, cfg CovarianceConfig) !Covariance {
	_ = dim
	_ = row_major
	_ = cfg
	_ = kernels.NanPolicy.reject
	_ = numeric.sum_compensated
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// new_diagonal_covariance constructs a diagonal PSD Covariance from non-negative finite variances.
pub fn new_diagonal_covariance(variances []f64) !Covariance {
	_ = variances
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// new_isotropic_covariance constructs variance * I_dim for 1 <= dim <= max_covariance_dim.
pub fn new_isotropic_covariance(dim int, variance f64) !Covariance {
	_ = dim
	_ = variance
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// is_valid reports whether c holds a validly constructed Covariance matrix.
pub fn (c Covariance) is_valid() bool {
	return c.valid && c.n >= 1 && c.n <= max_covariance_dim && c.data.len == c.n * c.n
}

// dim returns the matrix dimension N (0 on uninitialized zero value).
pub fn (c Covariance) dim() int {
	if !c.is_valid() {
		return 0
	}
	return c.n
}

// at returns entry (row, col), failing closed on uninitialized c or out-of-bounds indices.
pub fn (c Covariance) at(row int, col int) !f64 {
	_ = c
	_ = row
	_ = col
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// variance_at returns diagonal entry (i, i).
pub fn (c Covariance) variance_at(i int) !f64 {
	return c.at(i, i)
}

// std_dev_at returns sqrt(variance_at(i)).
pub fn (c Covariance) std_dev_at(i int) !f64 {
	v := c.variance_at(i)!
	return math.sqrt(v)
}

// trace returns the compensated sum of diagonal variances.
pub fn (c Covariance) trace() !f64 {
	_ = c
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// copy_into copies all N*N row-major entries into dst (dst.len >= N*N), error-atomic.
pub fn (c Covariance) copy_into(mut dst []f64) !int {
	_ = c
	_ = dst
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// is_positive_definite reports whether strict Cholesky factorization succeeds with all pivots > tol.
pub fn (c Covariance) is_positive_definite(tol f64) !bool {
	_ = c
	_ = tol
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// add computes the independent covariance sum c + other, preserving symmetry and PSD.
pub fn (c Covariance) add(other Covariance) !Covariance {
	_ = c
	_ = other
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// scale_linear computes factor^2 * c for linear state scaling y = factor * x.
pub fn (c Covariance) scale_linear(factor f64) !Covariance {
	_ = c
	_ = factor
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// propagate_linear computes J * c * J^T for an out_dim x c.dim() row-major Jacobian J.
pub fn (c Covariance) propagate_linear(jacobian []f64, out_dim int, cfg CovarianceConfig) !Covariance {
	_ = c
	_ = jacobian
	_ = out_dim
	_ = cfg
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// mahalanobis_sq computes r^T * c^{-1} * r via Cholesky solve; fails with err_singular_covariance if not PD.
pub fn (c Covariance) mahalanobis_sq(residual []f64) !f64 {
	_ = c
	_ = residual
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// mahalanobis returns sqrt(mahalanobis_sq(residual)).
pub fn (c Covariance) mahalanobis(residual []f64) !f64 {
	d2 := c.mahalanobis_sq(residual)!
	return math.sqrt(d2)
}

// clone returns an independent owned copy of c (caller must destroy() under -gc none).
pub fn (c Covariance) clone() Covariance {
	if !c.is_valid() {
		return Covariance{}
	}
	mut copy := []f64{cap: c.data.len}
	for v in c.data {
		copy << v
	}
	return Covariance{
		n:     c.n
		valid: true
		data:  copy
	}
}

// destroy releases owned matrix storage idempotently under -gc none.
pub fn (mut c Covariance) destroy() {
	if c.data.cap > 0 {
		unsafe { c.data.free() }
	}
	c = Covariance{}
}

// Uncertainty is a tagged representation of scalar standard deviation, closed interval,
// or NxN symmetric PSD covariance. Single-owner when .covariance; call destroy() under -gc none.
pub struct Uncertainty {
	k     UncertaintyKind
	sigma f64
	iv    Interval
mut:
	cov Covariance
}

// from_std_dev constructs a .scalar_std_dev Uncertainty for finite sigma >= 0.
pub fn from_std_dev(sigma f64) !Uncertainty {
	_ = sigma
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// from_variance constructs a .scalar_std_dev Uncertainty from finite variance >= 0.
pub fn from_variance(variance f64) !Uncertainty {
	_ = variance
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// from_interval constructs an .interval Uncertainty from a valid closed Interval.
pub fn from_interval(iv Interval) !Uncertainty {
	_ = iv
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// from_covariance constructs a .covariance Uncertainty by cloning cov (caller keeps ownership of cov).
pub fn from_covariance(cov Covariance) !Uncertainty {
	_ = cov
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// is_valid reports whether u holds a validly constructed Uncertainty.
pub fn (u Uncertainty) is_valid() bool {
	return match u.k {
		.unset { false }
		.scalar_std_dev { math.is_finite(u.sigma) && u.sigma >= 0.0 }
		.interval { u.iv.is_valid() }
		.covariance { u.cov.is_valid() }
	}
}

// kind returns the UncertaintyKind of u.
pub fn (u Uncertainty) kind() UncertaintyKind {
	return u.k
}

// dim returns the dimension (1 for scalar/interval, cov.dim() for covariance, 0 if invalid).
pub fn (u Uncertainty) dim() int {
	if !u.is_valid() {
		return 0
	}
	return match u.k {
		.unset { 0 }
		.scalar_std_dev, .interval { 1 }
		.covariance { u.cov.dim() }
	}
}

// std_dev returns the 1D standard deviation for .scalar_std_dev or 1x1 .covariance.
// Rejects .interval and multi-dimensional .covariance with err_kind_mismatch.
pub fn (u Uncertainty) std_dev() !f64 {
	_ = u
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// variance returns the 1D variance for .scalar_std_dev or 1x1 .covariance.
// Rejects .interval and multi-dimensional .covariance with err_kind_mismatch.
pub fn (u Uncertainty) variance() !f64 {
	_ = u
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// interval returns the closed Interval for .interval Uncertainty (err_kind_mismatch otherwise).
pub fn (u Uncertainty) interval() !Interval {
	_ = u
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// covariance_copy returns an independent owned Covariance clone for .covariance Uncertainty.
pub fn (u Uncertainty) covariance_copy() !Covariance {
	_ = u
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// to_covariance returns an owned Covariance for .covariance or 1x1 .scalar_std_dev.
// Rejects .interval with err_kind_mismatch.
pub fn (u Uncertainty) to_covariance() !Covariance {
	_ = u
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// variance_at returns diagonal variance i for .scalar_std_dev (i == 0) or .covariance.
pub fn (u Uncertainty) variance_at(i int) !f64 {
	_ = u
	_ = i
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// scale_linear propagates uncertainty through y = factor * x.
pub fn (u Uncertainty) scale_linear(factor f64) !Uncertainty {
	_ = u
	_ = factor
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// combine_independent propagates independent additive uncertainty for X + Y of matching kind.
pub fn (u Uncertainty) combine_independent(other Uncertainty) !Uncertainty {
	_ = u
	_ = other
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// clone returns an independent owned copy of u (caller must destroy() under -gc none).
pub fn (u Uncertainty) clone() Uncertainty {
	if !u.is_valid() {
		return Uncertainty{}
	}
	return Uncertainty{
		k:     u.k
		sigma: u.sigma
		iv:    u.iv
		cov:   if u.k == .covariance { u.cov.clone() } else { Covariance{} }
	}
}

// destroy releases owned covariance storage idempotently under -gc none.
pub fn (mut u Uncertainty) destroy() {
	u.cov.destroy()
	u = Uncertainty{}
}

// fuse_scalar_gaussian performs overflow-safe inverse-variance fusion of two independent
// scalar Gaussian estimates with strictly positive standard deviations.
pub fn fuse_scalar_gaussian(mean_a f64, std_a f64, mean_b f64, std_b f64) !(f64, f64) {
	_ = mean_a
	_ = std_a
	_ = mean_b
	_ = std_b
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// fuse_covariance_gaussian performs multivariate Kalman/information fusion of two independent
// Gaussian estimates using Joseph-form covariance update for numerical symmetry and PSD.
// Caller owns both returned mean []f64 and Covariance under -gc none.
pub fn fuse_covariance_gaussian(mean_a []f64, cov_a Covariance, mean_b []f64, cov_b Covariance, cfg CovarianceConfig) !([]f64, Covariance) {
	_ = mean_a
	_ = cov_a
	_ = mean_b
	_ = cov_b
	_ = cfg
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// fuse_covariance_gaussian_into writes the fused mean into caller-provided dst_mean (len == dim)
// and returns the Joseph-form fused Covariance. Error-atomic: dst_mean is untouched on failure.
pub fn fuse_covariance_gaussian_into(mean_a []f64, cov_a Covariance, mean_b []f64, cov_b Covariance, mut dst_mean []f64, cfg CovarianceConfig) !Covariance {
	_ = mean_a
	_ = cov_a
	_ = mean_b
	_ = cov_b
	_ = dst_mean
	_ = cfg
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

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

// Relative diagonal cancellation threshold in strict Cholesky factorization.
const chol_cancel_eps = 1e-13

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
	if !math.is_finite(lo) || !math.is_finite(hi) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'interval bounds must be finite')
	}
	if lo > hi {
		return errors.new_literal(err_invalid_interval, .invalid_input, 'interval lower bound exceeds upper bound')
	}
	return Interval{
		lo:    if lo == 0.0 { 0.0 } else { lo }
		hi:    if hi == 0.0 { 0.0 } else { hi }
		valid: true
	}
}

fn new_acc_wrapped() !numeric.Accumulator {
	return numeric.new_accumulator(.reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'failed to initialize compensated accumulator')
	}
}

fn mul3_scaled(a f64, b f64, c f64) f64 {
	if a == 0.0 || b == 0.0 || c == 0.0 {
		return 0.0
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	mc, ec := math.frexp(c)
	return math.ldexp(ma * mb * mc, ea + eb + ec)
}

fn add_down(a f64, b f64) f64 {
	s := a + b
	if !math.is_finite(s) {
		return s
	}
	v := s - a
	err := (a - (s - v)) + (b - v)
	return if err < 0.0 { math.nextafter(s, math.inf(-1)) } else { s }
}

fn add_up(a f64, b f64) f64 {
	s := a + b
	if !math.is_finite(s) {
		return s
	}
	v := s - a
	err := (a - (s - v)) + (b - v)
	return if err > 0.0 { math.nextafter(s, math.inf(1)) } else { s }
}

fn sub_down(a f64, b f64) f64 {
	return add_down(a, -b)
}

fn sub_up(a f64, b f64) f64 {
	return add_up(a, -b)
}

fn mul_down(a f64, b f64) f64 {
	p := a * b
	if !math.is_finite(p) {
		return p
	}
	err := math.fma(a, b, -p)
	return if err < 0.0 { math.nextafter(p, math.inf(-1)) } else { p }
}

fn mul_up(a f64, b f64) f64 {
	p := a * b
	if !math.is_finite(p) {
		return p
	}
	err := math.fma(a, b, -p)
	return if err > 0.0 { math.nextafter(p, math.inf(1)) } else { p }
}

// from_center_half_width constructs an outward-rounded closed interval enclosing [center - half_width, center + half_width].
pub fn from_center_half_width(center f64, half_width f64) !Interval {
	if !math.is_finite(center) || !math.is_finite(half_width) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'interval center and half_width must be finite')
	}
	if half_width < 0.0 {
		return errors.new_literal(err_negative_uncertainty, .invalid_input, 'interval half_width must be non-negative')
	}
	lo := sub_down(center, half_width)
	hi := add_up(center, half_width)
	if !math.is_finite(lo) || !math.is_finite(hi) {
		return errors.new_literal(err_overflow, .invalid_input, 'interval endpoint overflow')
	}
	return new_interval(lo, hi)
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
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	w := iv.hi - iv.lo
	if !math.is_finite(w) {
		return errors.new_literal(err_overflow, .invalid_input, 'interval width overflow')
	}
	return if w <= 0.0 { 0.0 } else { w }
}

// half_width returns the half-width (hi - lo) * 0.5, falling back to 0.5*hi - 0.5*lo when hi - lo overflows.
pub fn (iv Interval) half_width() !f64 {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	diff := iv.hi - iv.lo
	hw := if math.is_finite(diff) {
		diff * 0.5
	} else {
		iv.hi * 0.5 - iv.lo * 0.5
	}
	if !math.is_finite(hw) {
		return errors.new_literal(err_overflow, .invalid_input, 'interval half_width overflow')
	}
	return if hw <= 0.0 { 0.0 } else { hw }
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
	if !iv.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	lo := if iv.lo <= other.lo { iv.lo } else { other.lo }
	hi := if iv.hi >= other.hi { iv.hi } else { other.hi }
	return Interval{
		lo:    lo
		hi:    hi
		valid: true
	}
}

// add computes outward-rounded Minkowski interval addition enclosing [iv.lo + other.lo, iv.hi + other.hi].
pub fn (iv Interval) add(other Interval) !Interval {
	if !iv.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	lo := add_down(iv.lo, other.lo)
	hi := add_up(iv.hi, other.hi)
	if !math.is_finite(lo) || !math.is_finite(hi) {
		return errors.new_literal(err_overflow, .invalid_input, 'interval addition overflow')
	}
	return new_interval(lo, hi)
}

// sub computes outward-rounded Minkowski interval subtraction enclosing [iv.lo - other.hi, iv.hi - other.lo].
pub fn (iv Interval) sub(other Interval) !Interval {
	if !iv.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	lo := sub_down(iv.lo, other.hi)
	hi := sub_up(iv.hi, other.lo)
	if !math.is_finite(lo) || !math.is_finite(hi) {
		return errors.new_literal(err_overflow, .invalid_input, 'interval subtraction overflow')
	}
	return new_interval(lo, hi)
}

// scale multiplies iv by a finite factor with outward rounding, flipping endpoints when factor < 0.
pub fn (iv Interval) scale(factor f64) !Interval {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if !math.is_finite(factor) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'interval scale factor must be finite')
	}
	if factor == 0.0 {
		return Interval{
			lo:    0.0
			hi:    0.0
			valid: true
		}
	}
	lo := if factor >= 0.0 { mul_down(iv.lo, factor) } else { mul_down(iv.hi, factor) }
	hi := if factor >= 0.0 { mul_up(iv.hi, factor) } else { mul_up(iv.lo, factor) }
	if !math.is_finite(lo) || !math.is_finite(hi) {
		return errors.new_literal(err_overflow, .invalid_input, 'interval scaling overflow')
	}
	return new_interval(lo, hi)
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
	if !math.is_finite(c.sym_tol) || c.sym_tol < 0.0 || !math.is_finite(c.psd_tol)
		|| c.psd_tol < 0.0 {
		return errors.new_literal(err_invalid_tolerance, .invalid_input, 'covariance tolerances must be finite and non-negative')
	}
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
	cfg.validate()!
	if dim < 1 || dim > max_covariance_dim {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'covariance dimension out of range')
	}
	if row_major.len != dim * dim {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'covariance slice length mismatch')
	}
	for v in row_major {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'covariance entry must be finite')
		}
	}
	mut data := []f64{len: dim * dim, cap: dim * dim}
	mut ok := false
	defer {
		if !ok {
			unsafe { data.free() }
		}
	}
	for i := 0; i < dim; i++ {
		d := row_major[i * dim + i]
		if d < 0.0 {
			return errors.new_literal(err_not_psd, .invalid_input, 'covariance diagonal variance must be non-negative')
		}
		data[i * dim + i] = if d == 0.0 { 0.0 } else { d }
		for j := i + 1; j < dim; j++ {
			a := row_major[i * dim + j]
			b := row_major[j * dim + i]
			diff := math.abs(a - b)
			if !math.is_finite(diff) || diff > cfg.sym_tol {
				return errors.new_literal(err_not_symmetric, .invalid_input, 'covariance matrix is not symmetric within tolerance')
			}
			avg := if a == b { a } else { a * 0.5 + b * 0.5 }
			norm_avg := if avg == 0.0 { 0.0 } else { avg }
			data[i * dim + j] = norm_avg
			data[j * dim + i] = norm_avg
		}
	}
	// Cauchy-Schwarz pre-check for zero diagonals.
	for i := 0; i < dim; i++ {
		di := data[i * dim + i]
		for j := i + 1; j < dim; j++ {
			dj := data[j * dim + j]
			off := math.abs(data[i * dim + j])
			if (di == 0.0 || dj == 0.0) && off > cfg.psd_tol {
				return errors.new_literal(err_not_psd, .invalid_input, 'covariance violates Cauchy-Schwarz with zero diagonal')
			}
		}
	}
	// Pivoted Cholesky PSD check on a scratch copy.
	mut work := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { work.free() }
	}
	for idx := 0; idx < data.len; idx++ {
		work[idx] = data[idx]
	}
	for k := 0; k < dim; k++ {
		mut piv_idx := k
		mut max_diag := work[k * dim + k]
		for i := k + 1; i < dim; i++ {
			d := work[i * dim + i]
			if d > max_diag {
				max_diag = d
				piv_idx = i
			}
		}
		if !math.is_finite(max_diag) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during pivoted Cholesky')
		}
		if max_diag < -cfg.psd_tol {
			return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
		}
		if max_diag <= cfg.psd_tol {
			for r := k; r < dim; r++ {
				for c := k; c < dim; c++ {
					rem := work[r * dim + c]
					if !math.is_finite(rem) {
						return errors.new_literal(err_overflow, .invalid_input, 'overflow in pivoted Cholesky residual')
					}
					if math.abs(rem) > cfg.psd_tol {
						return errors.new_literal(err_not_psd, .invalid_input, 'covariance residual block is not positive semi-definite')
					}
				}
			}
			break
		}
		if piv_idx != k {
			for c := 0; c < dim; c++ {
				tmp := work[k * dim + c]
				work[k * dim + c] = work[piv_idx * dim + c]
				work[piv_idx * dim + c] = tmp
			}
			for r := 0; r < dim; r++ {
				tmp := work[r * dim + k]
				work[r * dim + k] = work[r * dim + piv_idx]
				work[r * dim + piv_idx] = tmp
			}
		}
		p := work[k * dim + k]
		for i := k + 1; i < dim; i++ {
			lik := work[i * dim + k]
			if math.abs(lik) > p && cfg.psd_tol == 0.0 {
				return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
			}
			ratio := lik / p
			if !math.is_finite(ratio) {
				if math.abs(lik) > p {
					return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
				}
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during pivoted Cholesky update')
			}
			for j := i; j < dim; j++ {
				ljk := work[j * dim + k]
				prod := ratio * ljk
				upd := work[i * dim + j] - prod
				if !math.is_finite(prod) || !math.is_finite(upd) {
					if math.abs(lik) > p || math.abs(ljk) > p {
						return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
					}
					return errors.new_literal(err_overflow, .invalid_input, 'overflow during pivoted Cholesky update')
				}
				work[i * dim + j] = upd
				work[j * dim + i] = upd
			}
		}
	}
	ok = true
	return Covariance{
		n:     dim
		valid: true
		data:  data
	}
}

// new_diagonal_covariance constructs a diagonal PSD Covariance from non-negative finite variances.
pub fn new_diagonal_covariance(variances []f64) !Covariance {
	dim := variances.len
	if dim < 1 || dim > max_covariance_dim {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'covariance dimension out of range')
	}
	for v in variances {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'diagonal variance must be finite')
		}
		if v < 0.0 {
			return errors.new_literal(err_negative_uncertainty, .invalid_input, 'diagonal variance must be non-negative')
		}
	}
	mut data := []f64{len: dim * dim, cap: dim * dim}
	for i := 0; i < dim; i++ {
		v := variances[i]
		data[i * dim + i] = if v == 0.0 { 0.0 } else { v }
	}
	return Covariance{
		n:     dim
		valid: true
		data:  data
	}
}

// new_isotropic_covariance constructs variance * I_dim for 1 <= dim <= max_covariance_dim.
pub fn new_isotropic_covariance(dim int, variance f64) !Covariance {
	if dim < 1 || dim > max_covariance_dim {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'covariance dimension out of range')
	}
	if !math.is_finite(variance) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'isotropic variance must be finite')
	}
	if variance < 0.0 {
		return errors.new_literal(err_negative_uncertainty, .invalid_input, 'isotropic variance must be non-negative')
	}
	mut data := []f64{len: dim * dim, cap: dim * dim}
	norm_v := if variance == 0.0 { 0.0 } else { variance }
	for i := 0; i < dim; i++ {
		data[i * dim + i] = norm_v
	}
	return Covariance{
		n:     dim
		valid: true
		data:  data
	}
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
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	if row < 0 || row >= c.n || col < 0 || col >= c.n {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'covariance index out of bounds')
	}
	return c.data[row * c.n + col]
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
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	mut acc := new_acc_wrapped()!
	for i := 0; i < c.n; i++ {
		acc.add(c.data[i * c.n + i]) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'covariance trace overflow')
		}
	}
	res := acc.sum() or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'covariance trace overflow')
	}
	if !math.is_finite(res) {
		return errors.new_literal(err_overflow, .invalid_input, 'covariance trace overflow')
	}
	return res
}

// copy_into copies all N*N row-major entries into dst (dst.len >= N*N), error-atomic.
pub fn (c Covariance) copy_into(mut dst []f64) !int {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	if dst.len < c.data.len {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'destination slice too small')
	}
	for i := 0; i < c.data.len; i++ {
		dst[i] = c.data[i]
	}
	return c.data.len
}

fn cholesky_factorize(mat []f64, n int, tol f64, mut l []f64) ! {
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			mut acc := new_acc_wrapped()!
			for k := 0; k < j; k++ {
				prod := l[i * n + k] * l[j * n + k]
				acc.add(prod) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
				}
			}
			sum_prod := acc.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
			}
			diff := mat[i * n + j] - sum_prod
			val := diff / l[j * n + j]
			if !math.is_finite(val) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
			}
			l[i * n + j] = val
		}
		mut acc_diag := new_acc_wrapped()!
		for k := 0; k < i; k++ {
			lik := l[i * n + k]
			acc_diag.add(lik * lik) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
			}
		}
		sum_sq := acc_diag.sum() or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
		}
		a_ii := mat[i * n + i]
		diag_rem := a_ii - sum_sq
		if !math.is_finite(sum_sq) || !math.is_finite(diag_rem) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
		}
		if diag_rem <= tol || (sum_sq > 0.0 && diag_rem <= chol_cancel_eps * a_ii) {
			return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
		}
		l[i * n + i] = math.sqrt(diag_rem)
	}
}

fn cholesky_forward_solve(c Covariance, residual []f64, mut y []f64) ! {
	n := c.n
	mut l := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { l.free() }
	}
	cholesky_factorize(c.data, n, 0.0, mut l)!
	for i := 0; i < n; i++ {
		mut sum := residual[i]
		for k := 0; k < i; k++ {
			sum -= l[i * n + k] * y[k]
		}
		val := sum / l[i * n + i]
		if !math.is_finite(val) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis forward solve')
		}
		y[i] = val
	}
}

fn cholesky_solve_gain(l []f64, rhs_sym []f64, dim int, mut y []f64, mut x []f64, mut k_out []f64) ! {
	for r := 0; r < dim; r++ {
		for i := 0; i < dim; i++ {
			mut sum := rhs_sym[i * dim + r]
			for k := 0; k < i; k++ {
				sum -= l[i * dim + k] * y[k]
			}
			val := sum / l[i * dim + i]
			if !math.is_finite(val) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Kalman gain forward solve')
			}
			y[i] = val
		}
		for i := dim - 1; i >= 0; i-- {
			mut sum := y[i]
			for k := i + 1; k < dim; k++ {
				sum -= l[k * dim + i] * x[k]
			}
			val := sum / l[i * dim + i]
			if !math.is_finite(val) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Kalman gain back solve')
			}
			x[i] = val
			k_out[r * dim + i] = val
		}
	}
}

// is_positive_definite reports whether strict Cholesky factorization succeeds with all pivots > tol.
pub fn (c Covariance) is_positive_definite(tol f64) !bool {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	if !math.is_finite(tol) || tol < 0.0 {
		return errors.new_literal(err_invalid_tolerance, .invalid_input, 'tolerance must be finite and non-negative')
	}
	n := c.n
	mut l := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { l.free() }
	}
	cholesky_factorize(c.data, n, tol, mut l) or {
		errors.destroy_error(err)
		return false
	}
	return true
}

// add computes the independent covariance sum c + other, preserving symmetry and PSD.
pub fn (c Covariance) add(other Covariance) !Covariance {
	if !c.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	if c.n != other.n {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'covariance dimension mismatch')
	}
	mut data := []f64{len: c.data.len, cap: c.data.len}
	mut ok := false
	defer {
		if !ok {
			unsafe { data.free() }
		}
	}
	for i := 0; i < c.data.len; i++ {
		s := c.data[i] + other.data[i]
		if !math.is_finite(s) {
			return errors.new_literal(err_overflow, .invalid_input, 'covariance addition overflow')
		}
		data[i] = if s == 0.0 { 0.0 } else { s }
	}
	ok = true
	return Covariance{
		n:     c.n
		valid: true
		data:  data
	}
}

// scale_linear computes factor^2 * c for linear state scaling y = factor * x.
pub fn (c Covariance) scale_linear(factor f64) !Covariance {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	if !math.is_finite(factor) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'scale factor must be finite')
	}
	mut data := []f64{len: c.data.len, cap: c.data.len}
	mut ok := false
	defer {
		if !ok {
			unsafe { data.free() }
		}
	}
	if factor == 0.0 {
		ok = true
		return Covariance{
			n:     c.n
			valid: true
			data:  data
		}
	}
	for i := 0; i < c.data.len; i++ {
		v := mul3_scaled(c.data[i], factor, factor)
		if !math.is_finite(v) {
			return errors.new_literal(err_overflow, .invalid_input, 'covariance scaling overflow')
		}
		data[i] = if v == 0.0 { 0.0 } else { v }
	}
	ok = true
	return Covariance{
		n:     c.n
		valid: true
		data:  data
	}
}

// propagate_linear computes J * c * J^T for an out_dim x c.dim() row-major Jacobian J.
pub fn (c Covariance) propagate_linear(jacobian []f64, out_dim int, cfg CovarianceConfig) !Covariance {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	cfg.validate()!
	if out_dim < 1 || out_dim > max_covariance_dim {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'output dimension out of range')
	}
	if jacobian.len != out_dim * c.n {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'jacobian slice length mismatch')
	}
	for v in jacobian {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'jacobian entry must be finite')
		}
	}
	n := c.n
	mut res := []f64{len: out_dim * out_dim, cap: out_dim * out_dim}
	defer {
		unsafe { res.free() }
	}
	for i := 0; i < out_dim; i++ {
		for j := i; j < out_dim; j++ {
			mut acc := new_acc_wrapped()!
			for a := 0; a < n; a++ {
				jia := jacobian[i * n + a]
				if jia == 0.0 {
					continue
				}
				for b := 0; b < n; b++ {
					jjb := jacobian[j * n + b]
					cab := c.data[a * n + b]
					if jjb == 0.0 || cab == 0.0 {
						continue
					}
					prod := mul3_scaled(jia, cab, jjb)
					if !math.is_finite(prod) {
						return errors.new_literal(err_overflow, .invalid_input, 'overflow in J * Sigma * J^T')
					}
					acc.add(prod) or {
						errors.destroy_error(err)
						return errors.new_literal(err_overflow, .invalid_input, 'overflow in J * Sigma * J^T')
					}
				}
			}
			val := acc.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in J * Sigma * J^T')
			}
			if !math.is_finite(val) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in J * Sigma * J^T')
			}
			res[i * out_dim + j] = val
			res[j * out_dim + i] = val
		}
	}
	return new_covariance(out_dim, res, cfg)
}

// mahalanobis_sq computes r^T * c^{-1} * r via Cholesky solve; fails with err_singular_covariance if not PD.
pub fn (c Covariance) mahalanobis_sq(residual []f64) !f64 {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	if residual.len != c.n {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'residual length mismatch')
	}
	for v in residual {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'residual entry must be finite')
		}
	}
	n := c.n
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	cholesky_forward_solve(c, residual, mut y)!
	d2 := numeric.dot_compensated(y, y, kernels.NanPolicy.reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis squared norm')
	}
	if !math.is_finite(d2) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis squared norm')
	}
	return if d2 < 0.0 { 0.0 } else { d2 }
}

// mahalanobis returns ||L^{-1} * residual||_2 via numeric.norm_l2; fails with err_singular_covariance if not PD.
pub fn (c Covariance) mahalanobis(residual []f64) !f64 {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	if residual.len != c.n {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'residual length mismatch')
	}
	for v in residual {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'residual entry must be finite')
		}
	}
	n := c.n
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	cholesky_forward_solve(c, residual, mut y)!
	d := numeric.norm_l2(y, kernels.NanPolicy.reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis norm')
	}
	if !math.is_finite(d) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis norm')
	}
	return if d < 0.0 { 0.0 } else { d }
}

// clone returns an independent owned copy of c (caller must destroy() under -gc none).
pub fn (c Covariance) clone() Covariance {
	if !c.is_valid() {
		return Covariance{}
	}
	mut out := []f64{cap: c.data.len}
	for v in c.data {
		out << v
	}
	return Covariance{
		n:     c.n
		valid: true
		data:  out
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
	if !math.is_finite(sigma) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'standard deviation must be finite')
	}
	if sigma < 0.0 {
		return errors.new_literal(err_negative_uncertainty, .invalid_input, 'standard deviation must be non-negative')
	}
	return Uncertainty{
		k:     .scalar_std_dev
		sigma: if sigma == 0.0 { 0.0 } else { sigma }
	}
}

// from_variance constructs a .scalar_std_dev Uncertainty from finite variance >= 0.
pub fn from_variance(variance f64) !Uncertainty {
	if !math.is_finite(variance) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'variance must be finite')
	}
	if variance < 0.0 {
		return errors.new_literal(err_negative_uncertainty, .invalid_input, 'variance must be non-negative')
	}
	return Uncertainty{
		k:     .scalar_std_dev
		sigma: if variance == 0.0 { 0.0 } else { math.sqrt(variance) }
	}
}

// from_interval constructs an .interval Uncertainty from a valid closed Interval.
pub fn from_interval(iv Interval) !Uncertainty {
	if !iv.is_valid() {
		return errors.new_literal(err_invalid_interval, .invalid_input, 'invalid interval')
	}
	return Uncertainty{
		k:  .interval
		iv: iv
	}
}

// from_covariance constructs a .covariance Uncertainty by cloning cov (caller keeps ownership of cov).
pub fn from_covariance(cov Covariance) !Uncertainty {
	if !cov.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	return Uncertainty{
		k:   .covariance
		cov: cov.clone()
	}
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
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	return match u.k {
		.scalar_std_dev {
			u.sigma
		}
		.covariance {
			if u.cov.dim() == 1 {
				u.cov.std_dev_at(0)!
			} else {
				errors.new_literal(err_kind_mismatch, .invalid_input, 'std_dev requires scalar or 1x1 covariance uncertainty')
			}
		}
		.interval, .unset {
			errors.new_literal(err_kind_mismatch, .invalid_input, 'std_dev is not defined for interval uncertainty')
		}
	}
}

// variance returns the 1D variance for .scalar_std_dev or 1x1 .covariance.
// Rejects .interval and multi-dimensional .covariance with err_kind_mismatch.
pub fn (u Uncertainty) variance() !f64 {
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	return match u.k {
		.scalar_std_dev {
			v := u.sigma * u.sigma
			if !math.is_finite(v) {
				return errors.new_literal(err_overflow, .invalid_input, 'variance overflow')
			}
			v
		}
		.covariance {
			if u.cov.dim() == 1 {
				u.cov.variance_at(0)!
			} else {
				errors.new_literal(err_kind_mismatch, .invalid_input, 'variance requires scalar or 1x1 covariance uncertainty')
			}
		}
		.interval, .unset {
			errors.new_literal(err_kind_mismatch, .invalid_input, 'variance is not defined for interval uncertainty')
		}
	}
}

// interval returns the closed Interval for .interval Uncertainty (err_kind_mismatch otherwise).
pub fn (u Uncertainty) interval() !Interval {
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if u.k != .interval {
		return errors.new_literal(err_kind_mismatch, .invalid_input, 'uncertainty is not an interval')
	}
	return u.iv
}

// covariance_copy returns an independent owned Covariance clone for .covariance Uncertainty.
pub fn (u Uncertainty) covariance_copy() !Covariance {
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if u.k != .covariance {
		return errors.new_literal(err_kind_mismatch, .invalid_input, 'uncertainty is not a covariance')
	}
	return u.cov.clone()
}

// to_covariance returns an owned Covariance for .covariance or 1x1 .scalar_std_dev.
// Rejects .interval with err_kind_mismatch.
pub fn (u Uncertainty) to_covariance() !Covariance {
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	return match u.k {
		.covariance {
			u.cov.clone()
		}
		.scalar_std_dev {
			v := u.sigma * u.sigma
			if !math.is_finite(v) {
				return errors.new_literal(err_overflow, .invalid_input, 'variance overflow')
			}
			new_isotropic_covariance(1, v)!
		}
		.interval, .unset {
			errors.new_literal(err_kind_mismatch, .invalid_input, 'cannot convert interval uncertainty to covariance')
		}
	}
}

// variance_at returns diagonal variance i for .scalar_std_dev (i == 0) or .covariance.
pub fn (u Uncertainty) variance_at(i int) !f64 {
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	return match u.k {
		.scalar_std_dev {
			if i != 0 {
				return errors.new_literal(err_invalid_dimension, .invalid_input, 'scalar uncertainty index out of bounds')
			}
			v := u.sigma * u.sigma
			if !math.is_finite(v) {
				return errors.new_literal(err_overflow, .invalid_input, 'variance overflow')
			}
			v
		}
		.covariance {
			u.cov.variance_at(i)!
		}
		.interval, .unset {
			errors.new_literal(err_kind_mismatch, .invalid_input, 'variance_at is not defined for interval uncertainty')
		}
	}
}

// scale_linear propagates uncertainty through y = factor * x.
pub fn (u Uncertainty) scale_linear(factor f64) !Uncertainty {
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if !math.is_finite(factor) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'scale factor must be finite')
	}
	return match u.k {
		.scalar_std_dev {
			s := u.sigma * math.abs(factor)
			if !math.is_finite(s) {
				return errors.new_literal(err_overflow, .invalid_input, 'scaled std_dev overflow')
			}
			from_std_dev(s)!
		}
		.interval {
			scaled := u.iv.scale(factor)!
			from_interval(scaled)!
		}
		.covariance {
			sc := u.cov.scale_linear(factor)!
			Uncertainty{
				k:   .covariance
				cov: sc
			}
		}
		.unset {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
		}
	}
}

// combine_independent propagates independent additive uncertainty for X + Y of matching kind.
pub fn (u Uncertainty) combine_independent(other Uncertainty) !Uncertainty {
	if !u.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if u.k != other.k {
		return errors.new_literal(err_kind_mismatch, .invalid_input, 'uncertainty kind mismatch')
	}
	return match u.k {
		.scalar_std_dev {
			s := math.hypot(u.sigma, other.sigma)
			if !math.is_finite(s) {
				return errors.new_literal(err_overflow, .invalid_input, 'combined std_dev overflow')
			}
			from_std_dev(s)!
		}
		.interval {
			sum := u.iv.add(other.iv)!
			from_interval(sum)!
		}
		.covariance {
			sum := u.cov.add(other.cov)!
			Uncertainty{
				k:   .covariance
				cov: sum
			}
		}
		.unset {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
		}
	}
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
	if !math.is_finite(mean_a) || !math.is_finite(std_a) || !math.is_finite(mean_b)
		|| !math.is_finite(std_b) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'Gaussian fusion inputs must be finite')
	}
	if std_a < 0.0 || std_b < 0.0 {
		return errors.new_literal(err_negative_uncertainty, .invalid_input, 'standard deviation must be non-negative')
	}
	if std_a == 0.0 || std_b == 0.0 {
		return errors.new_literal(err_zero_variance, .invalid_input, 'Gaussian fusion requires strictly positive standard deviation')
	}
	lo_s := if std_a <= std_b { std_a } else { std_b }
	hi_s := if std_a <= std_b { std_b } else { std_a }
	q := lo_s / hi_s
	fused_std := lo_s / math.hypot(1.0, q)
	mut fused_mean := mean_a
	if mean_a != mean_b {
		denom := 1.0 + q * q
		if std_a <= std_b {
			term_a := mean_a / denom
			mbq := mean_b * q
			term_b := if math.is_finite(mbq) {
				(mbq / denom) * q
			} else {
				((mean_b / denom) * q) * q
			}
			fused_mean = term_a + term_b
		} else {
			term_b := mean_b / denom
			maq := mean_a * q
			term_a := if math.is_finite(maq) {
				(maq / denom) * q
			} else {
				((mean_a / denom) * q) * q
			}
			fused_mean = term_a + term_b
		}
	}
	if !math.is_finite(fused_mean) || !math.is_finite(fused_std) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian fusion')
	}
	return fused_mean, fused_std
}

// fuse_covariance_gaussian performs multivariate Kalman/information fusion of two independent
// Gaussian estimates using Joseph-form covariance update for numerical symmetry and PSD.
// Caller owns both returned mean []f64 and Covariance under -gc none.
pub fn fuse_covariance_gaussian(mean_a []f64, cov_a Covariance, mean_b []f64, cov_b Covariance, cfg CovarianceConfig) !([]f64, Covariance) {
	cfg.validate()!
	if !cov_a.is_valid() || !cov_b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	dim := cov_a.n
	mut out_mean := []f64{len: dim, cap: dim}
	mut ok := false
	defer {
		if !ok {
			unsafe { out_mean.free() }
		}
	}
	fused_cov := fuse_covariance_gaussian_into(mean_a, cov_a, mean_b, cov_b, mut out_mean,
		cfg)!
	ok = true
	return out_mean, fused_cov
}

// fuse_covariance_gaussian_into writes the fused mean into caller-provided dst_mean (len == dim)
// and returns the Joseph-form fused Covariance. Error-atomic: dst_mean is untouched on failure.
pub fn fuse_covariance_gaussian_into(mean_a []f64, cov_a Covariance, mean_b []f64, cov_b Covariance, mut dst_mean []f64, cfg CovarianceConfig) !Covariance {
	cfg.validate()!
	if !cov_a.is_valid() || !cov_b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	dim := cov_a.n
	if cov_b.n != dim || mean_a.len != dim || mean_b.len != dim || dst_mean.len != dim {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'Gaussian fusion dimension mismatch')
	}
	for i := 0; i < dim; i++ {
		if !math.is_finite(mean_a[i]) || !math.is_finite(mean_b[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'mean entries must be finite')
		}
	}
	mut s_mat := cov_a.add(cov_b)!
	defer {
		s_mat.destroy()
	}
	mut l := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { l.free() }
	}
	cholesky_factorize(s_mat.data, dim, 0.0, mut l)!
	// Solve S * K_a^T = cov_a and S * K_b^T = cov_b using the same Cholesky factor L
	// to avoid catastrophic cancellation in (I - K_a).
	mut k_a := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { k_a.free() }
	}
	mut k_b := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { k_b.free() }
	}
	mut y := []f64{len: dim, cap: dim}
	defer {
		unsafe { y.free() }
	}
	mut x := []f64{len: dim, cap: dim}
	defer {
		unsafe { x.free() }
	}
	cholesky_solve_gain(l, cov_a.data, dim, mut y, mut x, mut k_a)!
	cholesky_solve_gain(l, cov_b.data, dim, mut y, mut x, mut k_b)!
	mut tmp_mean := []f64{len: dim, cap: dim}
	defer {
		unsafe { tmp_mean.free() }
	}
	mut all_equal := true
	for i := 0; i < dim; i++ {
		if mean_a[i] != mean_b[i] {
			all_equal = false
			break
		}
	}
	if all_equal {
		for i := 0; i < dim; i++ {
			tmp_mean[i] = mean_a[i]
		}
	} else {
		for i := 0; i < dim; i++ {
			mut acc := new_acc_wrapped()!
			for j := 0; j < dim; j++ {
				acc.add(k_b[i * dim + j] * mean_a[j]) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow in fused mean')
				}
				acc.add(k_a[i * dim + j] * mean_b[j]) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow in fused mean')
				}
			}
			m := acc.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in fused mean')
			}
			if !math.is_finite(m) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in fused mean')
			}
			tmp_mean[i] = m
		}
	}
	// Joseph form: K_b * cov_a * K_b^T + K_a * cov_b * K_a^T
	mut t1 := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { t1.free() }
	}
	mut t2 := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { t2.free() }
	}
	for i := 0; i < dim; i++ {
		for j := 0; j < dim; j++ {
			mut acc1 := new_acc_wrapped()!
			mut acc2 := new_acc_wrapped()!
			for k := 0; k < dim; k++ {
				acc1.add(k_b[i * dim + k] * cov_a.data[k * dim + j]) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
				}
				acc2.add(k_a[i * dim + k] * cov_b.data[k * dim + j]) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
				}
			}
			v1 := acc1.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
			}
			v2 := acc2.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
			}
			if !math.is_finite(v1) || !math.is_finite(v2) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
			}
			t1[i * dim + j] = v1
			t2[i * dim + j] = v2
		}
	}
	mut joseph := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { joseph.free() }
	}
	for i := 0; i < dim; i++ {
		for j := i; j < dim; j++ {
			mut acc := new_acc_wrapped()!
			for k := 0; k < dim; k++ {
				acc.add(t1[i * dim + k] * k_b[j * dim + k]) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
				}
				acc.add(t2[i * dim + k] * k_a[j * dim + k]) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
				}
			}
			v := acc.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
			}
			if !math.is_finite(v) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow in Joseph covariance update')
			}
			joseph[i * dim + j] = v
			joseph[j * dim + i] = v
		}
	}
	fused_cov := new_covariance(dim, joseph, cfg)!
	for i := 0; i < dim; i++ {
		dst_mean[i] = tmp_mean[i]
	}
	return fused_cov
}

// Persistent lower-triangular positive-definite CholeskyFactor with O(d^2)
// orthogonal Givens rank-1 updates (L L^T + alpha * v v^T) and LINPACK dchdd
// rank-1 downdates (L L^T - alpha * v v^T) with explicit chol_cancel_eps
// positive-definiteness enforcement and automatic compensated fallback on
// near-singular boundaries. Preserves immutable Covariance semantics.
module uncertainty

import math
import base.errors
import kernels
import kernels.numeric

// CholeskyFactor stores a validated strictly lower-triangular positive-definite
// factor L (L[i,i] > 0, L[i,j] == 0 for j > i) of an N x N symmetric positive-definite
// Covariance matrix P = L * L^T.
// Single-owner heap container; call destroy() idempotently under -gc none.
pub struct CholeskyFactor {
	n     int
	valid bool
mut:
	data []f64
}

@[inline]
fn chol_safe_hypot(a f64, b f64) f64 {
	aa := if a < 0.0 { -a } else { a }
	bb := if b < 0.0 { -b } else { b }
	mx := if aa >= bb { aa } else { bb }
	if mx >= 1e-150 && mx <= 1e150 {
		return math.sqrt(a * a + b * b)
	}
	return math.hypot(a, b)
}

@[inline]
fn chol_two_sum(a f64, b f64) (f64, f64) {
	s := a + b
	v := s - a
	e := (a - (s - v)) + (b - v)
	return s, e
}

// cholesky_from_covariance computes the strict positive-definite Cholesky factor L
// such that L * L^T = cov, enforcing chol_cancel_eps without mutating cov.
// Rejects uninitialized cov (err_uninitialized), singular/non-PD cov (err_singular_covariance),
// or finite overflow (err_overflow).
pub fn cholesky_from_covariance(cov Covariance) !CholeskyFactor {
	if !cov.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized covariance')
	}
	n := cov.n
	mut l := []f64{len: n * n, cap: n * n}
	mut ok := false
	defer {
		if !ok {
			unsafe { l.free() }
		}
	}
	cholesky_factorize(cov.data, n, 0.0, mut l)!
	for i := 0; i < l.len; i++ {
		if l[i] == 0.0 {
			l[i] = 0.0
		}
	}
	ok = true
	return CholeskyFactor{
		n:     n
		valid: true
		data:  l
	}
}

// is_valid reports whether f holds a validly constructed CholeskyFactor.
pub fn (f CholeskyFactor) is_valid() bool {
	return f.valid && f.n >= 1 && f.n <= max_covariance_dim && f.data.len == f.n * f.n
}

// dim returns the matrix dimension N (0 if uninitialized).
pub fn (f CholeskyFactor) dim() int {
	if !f.is_valid() {
		return 0
	}
	return f.n
}

// at returns lower-triangular factor entry L[row, col] (0.0 for col > row).
pub fn (f CholeskyFactor) at(row int, col int) !f64 {
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Cholesky factor')
	}
	if row < 0 || row >= f.n || col < 0 || col >= f.n {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'Cholesky factor index out of bounds')
	}
	return f.data[row * f.n + col]
}

// copy_into copies all N*N row-major entries of L into dst (dst.len >= N*N), error-atomic.
pub fn (f CholeskyFactor) copy_into(mut dst []f64) !int {
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Cholesky factor')
	}
	if dst.len < f.data.len {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'destination slice too small')
	}
	for i := 0; i < f.data.len; i++ {
		dst[i] = f.data[i]
	}
	return f.data.len
}

// to_covariance reconstructs the symmetric PSD Covariance P = L * L^T via compensated
// summation and validates it under cfg. Does not mutate f.
pub fn (f CholeskyFactor) to_covariance(cfg CovarianceConfig) !Covariance {
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Cholesky factor')
	}
	cfg.validate()!
	n := f.n
	mut mat := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { mat.free() }
	}
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			mut acc := new_acc_wrapped()!
			for k := 0; k <= i; k++ {
				prod := f.data[i * n + k] * f.data[j * n + k]
				if !math.is_finite(prod) {
					return errors.new_literal(err_overflow, .invalid_input, 'overflow reconstructing covariance from Cholesky factor')
				}
				acc.add(prod) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'overflow reconstructing covariance from Cholesky factor')
				}
			}
			val := acc.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'overflow reconstructing covariance from Cholesky factor')
			}
			if !math.is_finite(val) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow reconstructing covariance from Cholesky factor')
			}
			mat[i * n + j] = val
			mat[j * n + i] = val
		}
	}
	return new_covariance(n, mat, cfg)
}

fn (f CholeskyFactor) forward_solve_into(residual []f64, mut y []f64) ! {
	n := f.n
	for i := 0; i < n; i++ {
		mut sum := residual[i]
		row := i * n
		for k := 0; k < i; k++ {
			sum -= f.data[row + k] * y[k]
		}
		val := sum / f.data[row + i]
		if !math.is_finite(val) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky forward solve')
		}
		y[i] = val
	}
}

// mahalanobis_sq computes r^T * (L * L^T)^{-1} * r in O(d^2) time without refactorizing.
pub fn (f CholeskyFactor) mahalanobis_sq(residual []f64) !f64 {
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Cholesky factor')
	}
	if residual.len != f.n {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'residual length mismatch')
	}
	for v in residual {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'residual entry must be finite')
		}
	}
	n := f.n
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	f.forward_solve_into(residual, mut y)!
	d2 := numeric.dot_compensated(y, y, kernels.NanPolicy.reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis squared norm')
	}
	if !math.is_finite(d2) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis squared norm')
	}
	return if d2 < 0.0 { 0.0 } else { d2 }
}

// mahalanobis computes ||L^{-1} * residual||_2 in O(d^2) time without refactorizing.
pub fn (f CholeskyFactor) mahalanobis(residual []f64) !f64 {
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Cholesky factor')
	}
	if residual.len != f.n {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'residual length mismatch')
	}
	for v in residual {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'residual entry must be finite')
		}
	}
	n := f.n
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	f.forward_solve_into(residual, mut y)!
	d := numeric.norm_l2(y, kernels.NanPolicy.reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis norm')
	}
	if !math.is_finite(d) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis norm')
	}
	return if d < 0.0 { 0.0 } else { d }
}

// clone returns an independent owned copy of f (caller must destroy() under -gc none).
pub fn (f CholeskyFactor) clone() CholeskyFactor {
	if !f.is_valid() {
		return CholeskyFactor{}
	}
	mut out := []f64{len: f.data.len, cap: f.data.len}
	for i := 0; i < f.data.len; i++ {
		out[i] = f.data[i]
	}
	return CholeskyFactor{
		n:     f.n
		valid: true
		data:  out
	}
}

// destroy releases owned factor storage idempotently under -gc none.
pub fn (mut f CholeskyFactor) destroy() {
	if f.data.cap > 0 {
		unsafe { f.data.free() }
	}
	f = CholeskyFactor{}
}

fn validate_rank1_inputs(factor CholeskyFactor, alpha f64, v []f64) ! {
	if !factor.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Cholesky factor')
	}
	if !math.is_finite(alpha) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'rank-1 alpha must be finite')
	}
	if alpha < 0.0 {
		return errors.new_literal(err_negative_uncertainty, .invalid_input, 'rank-1 alpha must be non-negative')
	}
	if v.len != factor.n {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'rank-1 vector dimension mismatch')
	}
	for x in v {
		if !math.is_finite(x) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'rank-1 vector entry must be finite')
		}
	}
}

@[inline]
fn chol_two_prod(a f64, b f64) (f64, f64) {
	p := a * b
	e := math.fma(a, b, -p)
	return p, e
}

struct CholDD {
	hi  f64
	lo  f64
	exp int
}

@[inline]
fn chol_dd_norm(hi f64, lo f64, exp int) CholDD {
	if hi == 0.0 && lo == 0.0 {
		return CholDD{}
	}
	s, e := chol_two_sum(hi, lo)
	if s == 0.0 {
		return CholDD{}
	}
	mh, sh := math.frexp(s)
	ml := math.ldexp(e, -sh)
	return CholDD{
		hi:  mh
		lo:  ml
		exp: exp + sh
	}
}

@[inline]
fn chol_dd_from_f64(x f64) CholDD {
	if x == 0.0 {
		return CholDD{}
	}
	m, e := math.frexp(x)
	return CholDD{
		hi:  m
		lo:  0.0
		exp: e
	}
}

@[inline]
fn chol_dd_neg(a CholDD) CholDD {
	return CholDD{
		hi:  -a.hi
		lo:  -a.lo
		exp: a.exp
	}
}

@[inline]
fn chol_dd_add(a CholDD, b CholDD) CholDD {
	if a.hi == 0.0 {
		return b
	}
	if b.hi == 0.0 {
		return a
	}
	mut x := a
	mut y := b
	if x.exp < y.exp {
		x = b
		y = a
	}
	diff := x.exp - y.exp
	if diff > 110 {
		return x
	}
	yh := math.ldexp(y.hi, -diff)
	yl := math.ldexp(y.lo, -diff)
	s1, s2 := chol_two_sum(x.hi, yh)
	t1, t2 := chol_two_sum(x.lo, yl)
	v1, v2 := chol_two_sum(s1, s2 + t1)
	r_hi, r_lo := chol_two_sum(v1, v2 + t2)
	return chol_dd_norm(r_hi, r_lo, x.exp)
}

@[inline]
fn chol_dd_mul(a CholDD, b CholDD) CholDD {
	if a.hi == 0.0 || b.hi == 0.0 {
		return CholDD{}
	}
	ph, pl := chol_two_prod(a.hi, b.hi)
	r_hi, r_lo := chol_two_sum(ph, pl + a.hi * b.lo + a.lo * b.hi)
	return chol_dd_norm(r_hi, r_lo, a.exp + b.exp)
}

@[inline]
fn chol_dd_div_f64(a CholDD, b f64) CholDD {
	if a.hi == 0.0 {
		return CholDD{}
	}
	mb, eb := math.frexp(b)
	q1 := a.hi / mb
	ph, pl := chol_two_prod(q1, mb)
	r_hi, r_lo := chol_two_sum(a.hi - ph, a.lo - pl)
	q2 := (r_hi + r_lo) / mb
	return chol_dd_norm(q1, q2, a.exp - eb)
}

@[inline]
fn chol_dd_sqrt(a CholDD) CholDD {
	if a.hi <= 0.0 {
		return CholDD{}
	}
	mut m_hi := a.hi
	mut m_lo := a.lo
	mut e := a.exp
	if (e & 1) != 0 {
		m_hi *= 2.0
		m_lo *= 2.0
		e--
	}
	x := math.sqrt(m_hi)
	ph, pl := chol_two_prod(x, x)
	r_hi, r_lo := chol_two_sum(m_hi - ph, m_lo - pl)
	dx := (r_hi + r_lo) / (2.0 * x)
	return chol_dd_norm(x, dx, e / 2)
}

@[inline]
fn chol_dd_to_f64(a CholDD) f64 {
	if a.hi == 0.0 {
		return 0.0
	}
	return math.ldexp(a.hi + a.lo, a.exp)
}

// Overflow-safe exact row cancellation check matching cholesky_factorize's chol_cancel_eps:
// returns true if L[i,i]^2 <= chol_cancel_eps * (sum_{k=0..i} L[i,k]^2) with non-zero off-diagonal sum.
// Uses direct division by max_abs (never 1.0/max_abs) so subnormal rows cannot overflow.
fn row_violates_cancel_eps(l []f64, row_off int, i int, lii f64, max_abs f64) bool {
	if i == 0 || lii <= 0.0 {
		return lii <= 0.0
	}
	// Since sum_{k=0..i} L[i,k]^2 <= 64 * max_abs^2, lii > 1e-5 * max_abs guarantees
	// lii^2 / a_ii > 1e-10 / 64 > 1.5e-12 > chol_cancel_eps (1e-13).
	if lii > 1e-5 * max_abs {
		return false
	}
	mut off_sq := 0.0
	for k := 0; k < i; k++ {
		s := l[row_off + k] / max_abs
		off_sq += s * s
	}
	if off_sq == 0.0 {
		return false
	}
	ds := lii / max_abs
	diag_sq := ds * ds
	return diag_sq <= chol_cancel_eps * (off_sq + diag_sq)
}

fn compute_rank1_update(l_in []f64, n int, alpha f64, v []f64, mut l_out []f64) ! {
	for i := 0; i < n; i++ {
		row := i * n
		for j := 0; j <= i; j++ {
			l_out[row + j] = l_in[row + j]
		}
		for j := i + 1; j < n; j++ {
			l_out[row + j] = 0.0
		}
	}
	if alpha == 0.0 {
		return
	}
	mut w := [max_covariance_dim]f64{}
	sa := math.sqrt(alpha)
	for i := 0; i < n; i++ {
		wi := sa * v[i]
		if !math.is_finite(wi) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow scaling rank-1 update vector')
		}
		w[i] = wi
	}
	for k := 0; k < n; k++ {
		wk := w[k]
		if wk == 0.0 {
			continue
		}
		lkk := l_out[k * n + k]
		r := chol_safe_hypot(lkk, wk)
		if !math.is_finite(r) || r <= 0.0 {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 update')
		}
		c := lkk / r
		s := wk / r
		l_out[k * n + k] = r
		for i := k + 1; i < n; i++ {
			idx := i * n + k
			lik := l_out[idx]
			wi := w[i]
			new_lik := c * lik + s * wi
			new_wi := -s * lik + c * wi
			if !math.is_finite(new_lik) || !math.is_finite(new_wi) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 update')
			}
			l_out[idx] = if new_lik == 0.0 { 0.0 } else { new_lik }
			w[i] = new_wi
		}
	}
	// Enforce the same strict-PD chol_cancel_eps factor invariant as cholesky_from_covariance.
	for i := 1; i < n; i++ {
		row_off := i * n
		mut max_abs := 0.0
		for k := 0; k <= i; k++ {
			al := if l_out[row_off + k] < 0.0 { -l_out[row_off + k] } else { l_out[row_off + k] }
			if al > max_abs {
				max_abs = al
			}
		}
		if row_violates_cancel_eps(l_out, row_off, i, l_out[row_off + i], max_abs) {
			return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 update violates positive-definiteness threshold')
		}
	}
}

// High-precision 106-bit Double-Double O(d^3) fallback on P_new = L L^T - alpha v v^T.
// Uses dimensionless 106-bit dd_rho_sq = 1 - alpha * ||L^{-1} v||_2^2 and exact error-free
// triple products so negative variances at any scale (1e-300..1e+300) cannot be misclassified.
fn cholesky_downdate_fallback(l_in []f64, n int, alpha f64, v []f64, dd_rho_sq CholDD, mut l_out []f64) ! {
	rho_val := chol_dd_to_f64(dd_rho_sq)
	if dd_rho_sq.hi < 0.0 && rho_val < -1e-26 {
		return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate is not positive semi-definite')
	}
	if dd_rho_sq.hi <= 0.0 || rho_val <= chol_cancel_eps {
		return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold')
	}
	mut p_new := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { p_new.free() }
	}
	alpha_dd := chol_dd_from_f64(alpha)
	for i := 0; i < n; i++ {
		vi_dd := chol_dd_from_f64(v[i])
		for j := i; j < n; j++ {
			mut sum_dd := CholDD{}
			for k := 0; k <= i; k++ {
				prod_dd := chol_dd_mul(chol_dd_from_f64(l_in[i * n + k]), chol_dd_from_f64(l_in[j * n + k]))
				sum_dd = chol_dd_add(sum_dd, prod_dd)
			}
			sub_dd := chol_dd_mul(alpha_dd, chol_dd_mul(vi_dd, chol_dd_from_f64(v[j])))
			entry_dd := chol_dd_add(sum_dd, chol_dd_neg(sub_dd))
			val := chol_dd_to_f64(entry_dd)
			if !math.is_finite(val) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky downdate fallback')
			}
			if i == j && val < 0.0 {
				return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate produces negative variance')
			}
			p_new[i * n + j] = val
			p_new[j * n + i] = val
		}
	}
	for idx := 0; idx < n * n; idx++ {
		l_out[idx] = 0.0
	}
	cholesky_factorize(p_new, n, 0.0, mut l_out) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == err_overflow {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky downdate fallback')
		}
		// dd_rho_sq > chol_cancel_eps already confirmed P_new is strictly PD, so failure
		// in cholesky_factorize reflects chol_cancel_eps singularity on a row of P_new.
		return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold')
	}
	for idx := 0; idx < n * n; idx++ {
		if l_out[idx] == 0.0 {
			l_out[idx] = 0.0
		}
	}
}

// 106-bit Double-Double O(d^2) dchdd downdate for ill-conditioned L or near-boundary rho_sq.
// Solves L q = v in 106-bit ScaledDD before scaling by alpha so rounding error in
// sqrt(alpha)*v[i] or L[i,k]*q[k] cannot invert the positive-definiteness decision.
fn compute_rank1_downdate_dd(l_in []f64, n int, alpha f64, v []f64, mut l_out []f64) ! {
	mut q := [max_covariance_dim]CholDD{}
	for i := 0; i < n; i++ {
		mut s := chol_dd_from_f64(v[i])
		row_off := i * n
		for k := 0; k < i; k++ {
			lik := l_in[row_off + k]
			if lik != 0.0 && q[k].hi != 0.0 {
				prod := chol_dd_mul(chol_dd_from_f64(lik), q[k])
				s = chol_dd_add(s, chol_dd_neg(prod))
			}
		}
		q[i] = chol_dd_div_f64(s, l_in[row_off + i])
	}
	mut q_sq := CholDD{}
	for i := 0; i < n; i++ {
		if q[i].hi != 0.0 {
			q_sq = chol_dd_add(q_sq, chol_dd_mul(q[i], q[i]))
		}
	}
	if q_sq.hi == 0.0 {
		for i := 0; i < n; i++ {
			row := i * n
			for j := 0; j <= i; j++ {
				l_out[row + j] = l_in[row + j]
			}
			for j := i + 1; j < n; j++ {
				l_out[row + j] = 0.0
			}
		}
		return
	}
	a_q_sq := chol_dd_mul(chol_dd_from_f64(alpha), q_sq)
	dd_rho_sq := chol_dd_add(chol_dd_from_f64(1.0), chol_dd_neg(a_q_sq))
	rho_val := chol_dd_to_f64(dd_rho_sq)
	if dd_rho_sq.hi < 0.0 && rho_val < -1e-26 {
		return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate is not positive semi-definite')
	}
	if dd_rho_sq.hi <= 0.0 || rho_val <= chol_cancel_eps {
		return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold')
	}

	// Build exact backward orthogonal Givens rotations from 106-bit sqrt(dd_rho_sq) and p = sqrt(alpha)*q.
	sa_dd := chol_dd_sqrt(chol_dd_from_f64(alpha))
	mut cs := [max_covariance_dim]f64{}
	mut ss := [max_covariance_dim]f64{}
	mut alpha_cur := chol_dd_sqrt(dd_rho_sq)
	for k := n - 1; k >= 0; k-- {
		pk_dd := chol_dd_mul(sa_dd, q[k])
		pk := chol_dd_to_f64(pk_dd)
		ac := chol_dd_to_f64(alpha_cur)
		if pk == 0.0 {
			cs[k] = 1.0
			ss[k] = 0.0
			continue
		}
		scale := chol_safe_hypot(ac, pk)
		cs[k] = ac / scale
		ss[k] = pk / scale
		// Keep alpha_cur in 106-bit DD: sqrt(alpha_cur^2 + pk^2)
		alpha_cur = chol_dd_sqrt(chol_dd_add(chol_dd_mul(alpha_cur, alpha_cur), chol_dd_mul(pk_dd,
			pk_dd)))
	}
	for i := 0; i < n; i++ {
		mut ti := 0.0
		mut max_abs := 0.0
		row_off := i * n
		for k := i; k >= 0; k-- {
			lik := l_in[row_off + k]
			ck := cs[k]
			sk := ss[k]
			new_lik := ck * lik - sk * ti
			ti = sk * lik + ck * ti
			if !math.is_finite(new_lik) || !math.is_finite(ti) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 downdate')
			}
			norm_lik := if new_lik == 0.0 { 0.0 } else { new_lik }
			l_out[row_off + k] = norm_lik
			al := if norm_lik < 0.0 { -norm_lik } else { norm_lik }
			if al > max_abs {
				max_abs = al
			}
		}
		for k := i + 1; k < n; k++ {
			l_out[row_off + k] = 0.0
		}
		if row_violates_cancel_eps(l_out, row_off, i, l_out[row_off + i], max_abs) {
			return cholesky_downdate_fallback(l_in, n, alpha, v, dd_rho_sq, mut l_out)
		}
	}
}

fn compute_rank1_downdate(l_in []f64, n int, alpha f64, v []f64, mut l_out []f64) ! {
	if alpha == 0.0 {
		for i := 0; i < n; i++ {
			row := i * n
			for j := 0; j <= i; j++ {
				l_out[row + j] = l_in[row + j]
			}
			for j := i + 1; j < n; j++ {
				l_out[row + j] = 0.0
			}
		}
		return
	}
	// Check alpha * v[i]^2 representability in square-root space (sqrt(alpha) * v[i]).
	sa := math.sqrt(alpha)
	for i := 0; i < n; i++ {
		if !math.is_finite(sa * v[i]) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow scaling rank-1 downdate vector')
		}
	}
	// Fast O(d^2) forward solve L q = v with cancellation and off-diagonal amplification monitor.
	// Any ill-conditioned solve, large cancellation, or near-boundary rho_sq automatically routes
	// to the 106-bit Double-Double O(d^2) solver (and O(d^3) DD fallback if a row hits chol_cancel_eps).
	mut q := [max_covariance_dim]f64{}
	mut cs := [max_covariance_dim]f64{}
	mut ss := [max_covariance_dim]f64{}
	mut max_q := 0.0
	mut needs_dd := false
	for i := 0; i < n; i++ {
		vi := v[i]
		mut s_hi := vi
		mut s_lo := 0.0
		mut row_mag := if vi < 0.0 { -vi } else { vi }
		row_off := i * n
		lii := l_in[row_off + i]
		mut max_off := 0.0
		for k := 0; k < i; k++ {
			lik := l_in[row_off + k]
			alik := if lik < 0.0 { -lik } else { lik }
			if alik > max_off {
				max_off = alik
			}
			prod := lik * q[k]
			if !math.is_finite(prod) {
				needs_dd = true
				break
			}
			aprod := if prod < 0.0 { -prod } else { prod }
			row_mag += aprod
			t_hi, t_lo := chol_two_sum(s_hi, -prod)
			s_hi = t_hi
			s_lo += t_lo
		}
		if needs_dd {
			break
		}
		rem := s_hi + s_lo
		if !math.is_finite(rem) || !math.is_finite(row_mag) {
			needs_dd = true
			break
		}
		arem := if rem < 0.0 { -rem } else { rem }
		if (row_mag > 0.0 && row_mag > 1e3 * arem) || max_off > 1e3 * lii {
			needs_dd = true
			break
		}
		qi := rem / lii
		if !math.is_finite(qi) {
			needs_dd = true
			break
		}
		q[i] = qi
		aq := if qi < 0.0 { -qi } else { qi }
		if aq > max_q {
			max_q = aq
		}
	}
	if needs_dd {
		return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
	}
	if max_q == 0.0 {
		for i := 0; i < n; i++ {
			row := i * n
			for j := 0; j <= i; j++ {
				l_out[row + j] = l_in[row + j]
			}
			for j := i + 1; j < n; j++ {
				l_out[row + j] = 0.0
			}
		}
		return
	}
	// Overflow/underflow-safe ||p||_2 = sqrt(alpha) * ||q||_2 using direct division q[i] / max_q
	// (never 1.0 / max_q, so subnormal vectors such as v = [1e-310] cannot overflow).
	mut p := [max_covariance_dim]f64{}
	mut max_p := 0.0
	for i := 0; i < n; i++ {
		pi := sa * q[i]
		if !math.is_finite(pi) {
			return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
		}
		p[i] = pi
		ap := if pi < 0.0 { -pi } else { pi }
		if ap > max_p {
			max_p = ap
		}
	}
	if max_p == 0.0 {
		// Subnormal sa * q[i] underflowed to 0; delegate to exact exponent-separated DD path.
		return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
	}
	mut norm_p := 0.0
	if max_p >= 1e-150 && max_p <= 1e150 {
		mut sq := 0.0
		for i := 0; i < n; i++ {
			sq += p[i] * p[i]
		}
		norm_p = math.sqrt(sq)
	} else {
		mut sq := 0.0
		for i := 0; i < n; i++ {
			sp := p[i] / max_p
			sq += sp * sp
		}
		norm_p = max_p * math.sqrt(sq)
	}
	if !math.is_finite(norm_p) || norm_p > 1.0 + 1e-3 {
		// Well-conditioned solve (max_off <= 1e3*lii, row_mag <= 1e3*arem) firmly proves ||p|| > 1.
		return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate is not positive semi-definite')
	}
	// Any near-boundary downdate (rho_sq <= 1e-3) delegates to 106-bit DD so 1 - alpha*||q||^2
	// avoids sqrt(alpha) rounding loss and preserves full <1e-13 residual accuracy.
	rho_sq := (1.0 - norm_p) * (1.0 + norm_p)
	if rho_sq <= 1e-3 {
		return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
	}
	// Backward orthogonal Givens rotations reducing [rho, p^T]^T -> [1, 0, ..., 0]^T.
	mut alpha_cur := math.sqrt(rho_sq)
	for k := n - 1; k >= 0; k-- {
		scale := chol_safe_hypot(alpha_cur, p[k])
		cs[k] = alpha_cur / scale
		ss[k] = p[k] / scale
		alpha_cur = scale
	}
	// Row-major cache-contiguous application with per-row chol_cancel_eps verification.
	for i := 0; i < n; i++ {
		mut ti := 0.0
		mut max_abs := 0.0
		row_off := i * n
		for k := i; k >= 0; k-- {
			lik := l_in[row_off + k]
			ck := cs[k]
			sk := ss[k]
			new_lik := ck * lik - sk * ti
			ti = sk * lik + ck * ti
			if !math.is_finite(new_lik) || !math.is_finite(ti) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 downdate')
			}
			norm_lik := if new_lik == 0.0 { 0.0 } else { new_lik }
			l_out[row_off + k] = norm_lik
			al := if norm_lik < 0.0 { -norm_lik } else { norm_lik }
			if al > max_abs {
				max_abs = al
			}
		}
		for k := i + 1; k < n; k++ {
			l_out[row_off + k] = 0.0
		}
		if row_violates_cancel_eps(l_out, row_off, i, l_out[row_off + i], max_abs) {
			return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
		}
	}
}

// cholesky_rank1_update computes a new CholeskyFactor L' satisfying
// L' * L'^T = factor * factor^T + alpha * v * v^T in O(d^2) time using
// unconditionally backward-stable orthogonal Givens rotations.
// Immutable: leaves factor untouched. Rejects alpha < 0, non-finite inputs,
// dimension mismatch, or finite overflow.
pub fn cholesky_rank1_update(factor CholeskyFactor, alpha f64, v []f64) !CholeskyFactor {
	validate_rank1_inputs(factor, alpha, v)!
	n := factor.n
	mut l_out := []f64{len: n * n, cap: n * n}
	mut ok := false
	defer {
		if !ok {
			unsafe { l_out.free() }
		}
	}
	compute_rank1_update(factor.data, n, alpha, v, mut l_out)!
	ok = true
	return CholeskyFactor{
		n:     n
		valid: true
		data:  l_out
	}
}

// cholesky_rank1_downdate computes a new CholeskyFactor L' satisfying
// L' * L'^T = factor * factor^T - alpha * v * v^T in O(d^2) time using
// orthogonal LINPACK dchdd rotations with explicit chol_cancel_eps enforcement
// and automatic compensated fallback on near-singular boundaries.
// Immutable: leaves factor untouched. Cleanly separates non-PSD rejection
// (err_not_psd), PSD-singular/cancellation rejection (err_singular_covariance),
// non-finite input (err_nan_or_inf), and numeric overflow (err_overflow).
pub fn cholesky_rank1_downdate(factor CholeskyFactor, alpha f64, v []f64) !CholeskyFactor {
	validate_rank1_inputs(factor, alpha, v)!
	n := factor.n
	mut l_out := []f64{len: n * n, cap: n * n}
	mut ok := false
	defer {
		if !ok {
			unsafe { l_out.free() }
		}
	}
	compute_rank1_downdate(factor.data, n, alpha, v, mut l_out)!
	ok = true
	return CholeskyFactor{
		n:     n
		valid: true
		data:  l_out
	}
}

// rank1_update_in_place updates f to L' with L' * L'^T = L * L^T + alpha * v * v^T in O(d^2) time.
// Error-atomic: computes into scratch first; any failure leaves f bit-for-bit untouched.
pub fn (mut f CholeskyFactor) rank1_update_in_place(alpha f64, v []f64) ! {
	validate_rank1_inputs(f, alpha, v)!
	if alpha == 0.0 {
		return
	}
	n := f.n
	mut scratch := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { scratch.free() }
	}
	compute_rank1_update(f.data, n, alpha, v, mut scratch)!
	for i := 0; i < f.data.len; i++ {
		f.data[i] = scratch[i]
	}
}

// rank1_downdate_in_place updates f to L' with L' * L'^T = L * L^T - alpha * v * v^T in O(d^2) time.
// Error-atomic: computes into scratch first; any non-SPD, singular, or overflow failure leaves f untouched.
pub fn (mut f CholeskyFactor) rank1_downdate_in_place(alpha f64, v []f64) ! {
	validate_rank1_inputs(f, alpha, v)!
	if alpha == 0.0 {
		return
	}
	n := f.n
	mut scratch := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { scratch.free() }
	}
	compute_rank1_downdate(f.data, n, alpha, v, mut scratch)!
	for i := 0; i < f.data.len; i++ {
		f.data[i] = scratch[i]
	}
}

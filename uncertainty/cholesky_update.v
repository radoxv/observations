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
	data        []f64
	exact_p_bi  []PsdBigInt // non-empty only when exact Bareiss was required for an ill-conditioned covariance
	exact_p_exp []int
}

struct ExactPbiMat {
mut:
	bi  []PsdBigInt
	exp []int
}

fn exact_pbi_from_f64_mat(mat []f64) ExactPbiMat {
	mut bi := []PsdBigInt{len: mat.len, cap: mat.len}
	mut exp := []int{len: mat.len, cap: mat.len}
	for i := 0; i < mat.len; i++ {
		neg, mant, e := f64_exact_dyadic(mat[i])
		if mant != 0 {
			bi[i] = psd_bi_from_u64(mant, neg)
			exp[i] = e
		}
	}
	return ExactPbiMat{
		bi:  bi
		exp: exp
	}
}

fn exact_pbi_clone(src_bi []PsdBigInt, src_exp []int) ExactPbiMat {
	if src_bi.len == 0 {
		return ExactPbiMat{}
	}
	mut bi := []PsdBigInt{len: src_bi.len, cap: src_bi.len}
	mut exp := []int{len: src_exp.len, cap: src_exp.len}
	for i := 0; i < src_bi.len; i++ {
		if src_bi[i].limbs.len > 0 {
			bi[i] = src_bi[i].clone()
		}
		exp[i] = src_exp[i]
	}
	return ExactPbiMat{
		bi:  bi
		exp: exp
	}
}

fn exact_pbi_free_slices(mut bi []PsdBigInt, mut exp []int) {
	for i := 0; i < bi.len; i++ {
		bi[i].destroy()
	}
	if bi.cap > 0 {
		unsafe { bi.free() }
	}
	if exp.cap > 0 {
		unsafe { exp.free() }
	}
	bi = []PsdBigInt{}
	exp = []int{}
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
	mode := cholesky_factorize_ex(cov.data, n, 0.0, mut l)!
	for i := 0; i < l.len; i++ {
		if l[i] == 0.0 {
			l[i] = 0.0
		}
	}
	mut ep := ExactPbiMat{}
	if mode == 1 {
		ep = exact_pbi_from_f64_mat(cov.data)
	}
	ok = true
	return CholeskyFactor{
		n:           n
		valid:       true
		data:        l
		exact_p_bi:  ep.bi
		exact_p_exp: ep.exp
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
// summation (with exponent-separated 106-bit CholDD fallback on subnormal/extreme products)
// and validates it under cfg. Does not mutate f.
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
	if f.exact_p_bi.len == n * n {
		for i := 0; i < n; i++ {
			for j := i; j < n; j++ {
				idx := i * n + j
				val := chol_dd_to_f64_exact(psd_bi_to_chol_dd(f.exact_p_bi[idx], f.exact_p_exp[idx]))
				if !math.is_finite(val) {
					return errors.new_literal(err_overflow, .invalid_input, 'overflow reconstructing covariance from Cholesky factor')
				}
				norm_val := if val == 0.0 { 0.0 } else { val }
				mat[idx] = norm_val
				mat[j * n + i] = norm_val
			}
		}
		return new_covariance(n, mat, cfg)
	}
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			mut acc := new_acc_wrapped()!
			mut needs_dd := false
			mut abs_sum := 0.0
			for k := 0; k <= i; k++ {
				lik := f.data[i * n + k]
				ljk := f.data[j * n + k]
				prod := lik * ljk
				if lik != 0.0 && ljk != 0.0 && (math.abs(prod) < 1e-290 || !math.is_finite(prod)) {
					needs_dd = true
					break
				}
				abs_sum += math.abs(prod)
				acc.add(prod) or {
					errors.destroy_error(err)
					needs_dd = true
					break
				}
				prod_err := math.fma(lik, ljk, -prod)
				if prod_err != 0.0 {
					if !math.is_finite(prod_err) {
						needs_dd = true
						break
					}
					acc.add(prod_err) or {
						errors.destroy_error(err)
						needs_dd = true
						break
					}
				}
			}
			mut val := 0.0
			if !needs_dd {
				val = acc.sum() or {
					errors.destroy_error(err)
					needs_dd = true
					0.0
				}
				if !needs_dd && (!math.is_finite(abs_sum)
					|| (abs_sum > 0.0 && math.abs(val) < 1e-6 * abs_sum)) {
					needs_dd = true
				}
			}
			if needs_dd {
				// Exact non-overlapping Shewchuk expansion preserves arbitrarily wide
				// exponent spans (>110 bits) across cancelling terms and subnormal products.
				mut buf := [chol_max_exp_buf]CholTerm{}
				mut bn := 0
				for k := 0; k <= i; k++ {
					lik := f.data[i * n + k]
					ljk := f.data[j * n + k]
					if lik == 0.0 || ljk == 0.0 {
						continue
					}
					p_hi, p_lo := chol_prod_terms(lik, ljk, 0)
					adds := [p_lo, p_hi]!
					for t in adds {
						if t.m == 0.0 {
							continue
						}
						mut cur := t
						mut out := 0
						for idx := 0; idx < bn; idx++ {
							hi, lo := chol_term_two_sum(cur, buf[idx])
							if lo.m != 0.0 {
								buf[out] = lo
								out++
							}
							cur = hi
						}
						if cur.m != 0.0 {
							buf[out] = cur
							out++
						}
						bn = out
						if bn >= chol_compress_trigger {
							mut cq := buf[bn - 1]
							mut bottom := bn - 1
							for idx := bn - 2; idx >= 0; idx-- {
								hi, lo := chol_term_two_sum(cq, buf[idx])
								if lo.m != 0.0 {
									buf[bottom] = hi
									bottom--
									cq = lo
								} else {
									cq = hi
								}
							}
							buf[bottom] = cq
							mut top := 0
							for idx := bottom + 1; idx < bn; idx++ {
								hi, lo := chol_term_two_sum(buf[idx], cq)
								if lo.m != 0.0 {
									buf[top] = lo
									top++
								}
								cq = hi
							}
							if cq.m != 0.0 {
								buf[top] = cq
								top++
							}
							bn = top
						}
					}
				}
				if bn > 1 {
					mut cq := buf[bn - 1]
					mut bottom := bn - 1
					for idx := bn - 2; idx >= 0; idx-- {
						hi, lo := chol_term_two_sum(cq, buf[idx])
						if lo.m != 0.0 {
							buf[bottom] = hi
							bottom--
							cq = lo
						} else {
							cq = hi
						}
					}
					buf[bottom] = cq
					mut top := 0
					for idx := bottom + 1; idx < bn; idx++ {
						hi, lo := chol_term_two_sum(buf[idx], cq)
						if lo.m != 0.0 {
							buf[top] = lo
							top++
						}
						cq = hi
					}
					if cq.m != 0.0 {
						buf[top] = cq
						top++
					}
					bn = top
				}
				val = 0.0
				if bn > 0 {
					mut sum_dd := CholDD{
						hi:  buf[bn - 1].m
						lo:  0.0
						exp: buf[bn - 1].exp
					}
					if bn >= 2 && sum_dd.exp - buf[bn - 2].exp <= 115 {
						sum_dd = chol_dd_add(sum_dd, CholDD{
							hi:  buf[bn - 2].m
							lo:  0.0
							exp: buf[bn - 2].exp
						})
					}
					if bn >= 3 && sum_dd.exp - buf[bn - 3].exp <= 115 {
						sum_dd = chol_dd_add(sum_dd, CholDD{
							hi:  buf[bn - 3].m
							lo:  0.0
							exp: buf[bn - 3].exp
						})
					}
					val = chol_dd_to_f64_exact(sum_dd)
				}
			}
			if !math.is_finite(val) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow reconstructing covariance from Cholesky factor')
			}
			norm_val := if val == 0.0 { 0.0 } else { val }
			mat[i * n + j] = norm_val
			mat[j * n + i] = norm_val
		}
	}
	return new_covariance(n, mat, cfg)
}

fn (f CholeskyFactor) forward_solve_into(residual []f64, mut y []f64) !bool {
	n := f.n
	mut err_y := [max_covariance_dim]f64{}
	mut norm_sq := 0.0
	mut err_sq := 0.0
	mut has_nz_res := false
	for i := 0; i < n; i++ {
		if residual[i] != 0.0 {
			has_nz_res = true
		}
		mut sum := residual[i]
		mut row_mag := math.abs(sum)
		mut row_err := 0.0
		row := i * n
		lii := f.data[row + i]
		for k := 0; k < i; k++ {
			lik := f.data[row + k]
			alik := if lik < 0.0 { -lik } else { lik }
			if alik > 0.0 && err_y[k] > 0.0 {
				row_err += alik * err_y[k]
			}
			yk := y[k]
			if lik != 0.0 && yk != 0.0 {
				prod := lik * yk
				if !math.is_finite(prod) || math.abs(prod) < 1e-290 {
					return false
				}
				row_mag += math.abs(prod)
				sum -= prod
			}
		}
		if !math.is_finite(sum) || !math.is_finite(row_mag) || !math.is_finite(row_err) {
			return false
		}
		val := sum / lii
		if !math.is_finite(val) || (sum != 0.0 && (math.abs(val) < 1e-145 || math.abs(val) > 1e145)) {
			return false
		}
		eq_i := (f64(i + 3) * 2.220446049250313e-16 * row_mag + row_err) / lii
		if !math.is_finite(eq_i) {
			return false
		}
		y[i] = val
		err_y[i] = eq_i
		av := if val < 0.0 { -val } else { val }
		norm_sq += av * av
		err_sq += 2.0 * av * eq_i + eq_i * eq_i
	}
	if !math.is_finite(norm_sq) || !math.is_finite(err_sq) {
		return false
	}
	if has_nz_res && norm_sq == 0.0 {
		return false
	}
	total_err := err_sq + f64(n + 2) * 2.220446049250313e-16 * norm_sq
	return total_err <= 1e-12 * norm_sq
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
	if f.exact_p_bi.len == n * n {
		q_sq := cholesky_bareiss_solve_pbi(f.exact_p_bi, f.exact_p_exp, n, residual)!
		d2 := chol_dd_to_f64_exact(q_sq)
		if !math.is_finite(d2) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis squared norm')
		}
		return if d2 < 0.0 { 0.0 } else { d2 }
	}
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	fast_ok := f.forward_solve_into(residual, mut y)!
	if !fast_ok {
		q_sq := cholesky_forward_solve_dd_norm_sq(f.data, n, residual)
		d2 := chol_dd_to_f64_exact(q_sq)
		if !math.is_finite(d2) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis squared norm')
		}
		return if d2 < 0.0 { 0.0 } else { d2 }
	}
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
	if f.exact_p_bi.len == n * n {
		q_sq := cholesky_bareiss_solve_pbi(f.exact_p_bi, f.exact_p_exp, n, residual)!
		d := chol_dd_to_f64_exact(chol_dd_sqrt(q_sq))
		if !math.is_finite(d) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis norm')
		}
		return if d < 0.0 { 0.0 } else { d }
	}
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	fast_ok := f.forward_solve_into(residual, mut y)!
	if !fast_ok {
		q_sq := cholesky_forward_solve_dd_norm_sq(f.data, n, residual)
		d := chol_dd_to_f64_exact(chol_dd_sqrt(q_sq))
		if !math.is_finite(d) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Mahalanobis norm')
		}
		return if d < 0.0 { 0.0 } else { d }
	}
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
	ep := exact_pbi_clone(f.exact_p_bi, f.exact_p_exp)
	return CholeskyFactor{
		n:           f.n
		valid:       true
		data:        out
		exact_p_bi:  ep.bi
		exact_p_exp: ep.exp
	}
}

// destroy releases owned factor storage idempotently under -gc none.
pub fn (mut f CholeskyFactor) destroy() {
	if f.data.cap > 0 {
		unsafe { f.data.free() }
	}
	exact_pbi_free_slices(mut f.exact_p_bi, mut f.exact_p_exp)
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
fn chol_dd_abs(a CholDD) CholDD {
	return if a.hi < 0.0 { chol_dd_neg(a) } else { a }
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
fn chol_dd_div(a CholDD, b CholDD) CholDD {
	if a.hi == 0.0 {
		return CholDD{}
	}
	q1 := a.hi / b.hi
	p := chol_dd_mul(chol_dd_from_f64(q1), CholDD{
		hi:  b.hi
		lo:  b.lo
		exp: 0
	})
	r := chol_dd_add(CholDD{
		hi:  a.hi
		lo:  a.lo
		exp: 0
	}, chol_dd_neg(p))
	q2 := chol_dd_to_f64(r) / b.hi
	return chol_dd_norm(q1, q2, a.exp - b.exp)
}

@[inline]
fn chol_dd_to_f64(a CholDD) f64 {
	if a.hi == 0.0 {
		return 0.0
	}
	return math.ldexp(a.hi + a.lo, a.exp)
}

// Single-rounded conversion from normalized 106-bit CholDD to IEEE-754 binary64,
// preserving sticky bits on subnormal halfway ties.
fn chol_dd_to_f64_exact(a CholDD) f64 {
	if a.hi == 0.0 {
		return 0.0
	}
	if a.exp >= -1021 {
		return math.ldexp(a.hi + a.lo, a.exp)
	}
	if a.exp < -1074 {
		return 0.0
	}
	shift := a.exp + 1074
	sign := if a.hi < 0.0 { -1.0 } else { 1.0 }
	sh := math.ldexp(if a.hi < 0.0 { -a.hi } else { a.hi }, shift)
	sl := math.ldexp(if a.hi < 0.0 { -a.lo } else { a.lo }, shift)
	mut whole := math.floor(sh)
	mut frac := sh - whole
	if frac == 0.0 && sl < 0.0 {
		whole -= 1.0
		frac = 1.0
	}
	mut inc := false
	if frac > 0.5 {
		inc = true
	} else if frac == 0.5 {
		if sl > 0.0 {
			inc = true
		} else if sl == 0.0 && (whole * 0.5 != math.floor(whole * 0.5)) {
			inc = true
		}
	}
	if inc {
		whole += 1.0
	}
	if whole == 0.0 {
		return 0.0
	}
	return sign * math.ldexp(whole, -1074)
}

struct CholTerm {
	m   f64
	exp int
}

const chol_max_exp_buf = 160
const chol_compress_trigger = 128

@[inline]
fn chol_term_from_scaled(val f64, exp int) CholTerm {
	if val == 0.0 {
		return CholTerm{}
	}
	m, e := math.frexp(val)
	return CholTerm{
		m:   m
		exp: exp + e
	}
}

@[inline]
fn chol_term_two_sum(a CholTerm, b CholTerm) (CholTerm, CholTerm) {
	if a.m == 0.0 {
		return b, CholTerm{}
	}
	if b.m == 0.0 {
		return a, CholTerm{}
	}
	x := if a.exp >= b.exp { a } else { b }
	y := if a.exp >= b.exp { b } else { a }
	diff := x.exp - y.exp
	if diff >= 55 {
		return x, y
	}
	ym := math.ldexp(y.m, -diff)
	s := x.m + ym
	ax := if x.m < 0.0 { -x.m } else { x.m }
	ay := if ym < 0.0 { -ym } else { ym }
	err := if ax >= ay { ym - (s - x.m) } else { x.m - (s - ym) }
	hi := if s == 0.0 { CholTerm{} } else { chol_term_from_scaled(s, x.exp) }
	lo := if err == 0.0 { CholTerm{} } else { chol_term_from_scaled(err, x.exp) }
	if hi.m == 0.0 {
		return lo, CholTerm{}
	}
	return hi, lo
}

@[inline]
fn chol_prod_terms(a f64, b f64, extra_exp int) (CholTerm, CholTerm) {
	if a == 0.0 || b == 0.0 {
		return CholTerm{}, CholTerm{}
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	p := ma * mb
	e := math.fma(ma, mb, -p)
	exp := ea + eb + extra_exp
	return chol_term_from_scaled(p, exp), chol_term_from_scaled(e, exp)
}

struct ExactTriSolveResult {
mut:
	rho_sign   int  // -1 if 1 - alpha*||q||^2 < 0, 0 if == 0, +1 if > 0
	rho_gt_eps bool // true iff 1 - alpha*||q||^2 > chol_cancel_eps (exact PsdBigInt check)
	rho_dd     CholDD
	q_sq_dd    CholDD
	q_dd       [max_covariance_dim]CholDD
}

// Exact arbitrary-precision rational lower-triangular solve L * q = v using PsdBigInt.
// Every q[i] == (Q[i] / D) * 2^{q_exp[i]} is computed with ZERO rounding error, yielding
// mathematically exact sign(1 - alpha * ||q||^2), 106-bit q[i], and 106-bit ||q||^2.
fn cholesky_solve_exact_bi(l []f64, n int, v []f64, alpha f64, compute_rho bool) ExactTriSolveResult {
	mut q_bi := []PsdBigInt{len: n, cap: n}
	defer {
		for i := 0; i < n; i++ {
			q_bi[i].destroy()
		}
		unsafe { q_bi.free() }
	}
	mut q_exp := [max_covariance_dim]int{}
	mut d_cur := psd_bi_from_u64(1, false)
	defer {
		d_cur.destroy()
	}
	mut terms_bi := []PsdBigInt{len: n + 1, cap: n + 1}
	defer {
		for i := 0; i < terms_bi.len; i++ {
			terms_bi[i].destroy()
		}
		unsafe { terms_bi.free() }
	}
	mut terms_exp := [max_covariance_dim + 1]int{}
	for i := 0; i < n; i++ {
		mut tn := 0
		v_neg, v_mant, v_exp := f64_exact_dyadic(v[i])
		if v_mant != 0 {
			mut vm := psd_bi_from_u64(v_mant, v_neg)
			terms_bi[tn] = psd_bi_mul(d_cur, vm)
			vm.destroy()
			terms_exp[tn] = v_exp
			tn++
		}
		row_off := i * n
		for k := 0; k < i; k++ {
			if q_bi[k].limbs.len == 0 {
				continue
			}
			l_neg, l_mant, l_exp := f64_exact_dyadic(l[row_off + k])
			if l_mant == 0 {
				continue
			}
			mut lm := psd_bi_from_u64(l_mant, !l_neg)
			terms_bi[tn] = psd_bi_mul(lm, q_bi[k])
			lm.destroy()
			terms_exp[tn] = l_exp + q_exp[k]
			tn++
		}
		mut row_sum := PsdBigInt{}
		mut row_exp := 0
		if tn > 0 {
			mut min_e := terms_exp[0]
			for t := 1; t < tn; t++ {
				if terms_exp[t] < min_e {
					min_e = terms_exp[t]
				}
			}
			row_exp = min_e
			for t := 0; t < tn; t++ {
				sh := terms_exp[t] - min_e
				mut next_s := PsdBigInt{}
				if sh > 0 {
					sl := psd_bi_shl_limbs(terms_bi[t].limbs, sh)
					mut shifted := PsdBigInt{
						neg:   terms_bi[t].neg
						limbs: sl
					}
					next_s = psd_bi_add(row_sum, shifted)
					shifted.destroy()
				} else {
					next_s = psd_bi_add(row_sum, terms_bi[t])
				}
				row_sum.destroy()
				row_sum = next_s
				terms_bi[t].destroy()
			}
		}
		_, d_mant, d_exp := f64_exact_dyadic(l[row_off + i])
		if row_sum.limbs.len > 0 {
			tz := psd_bi_strip_tz(mut row_sum)
			q_bi[i] = row_sum
			q_exp[i] = (row_exp + tz) - d_exp
		} else {
			row_sum.destroy()
		}
		if d_mant != 1 {
			mut dm := psd_bi_from_u64(d_mant, false)
			mut next_d := psd_bi_mul(d_cur, dm)
			d_cur.destroy()
			d_cur = next_d
			for k := 0; k < i; k++ {
				if q_bi[k].limbs.len > 0 {
					mut scaled_qk := psd_bi_mul(q_bi[k], dm)
					q_bi[k].destroy()
					q_bi[k] = scaled_qk
				}
			}
			dm.destroy()
		}
	}
	mut out := ExactTriSolveResult{}
	d_dd := psd_bi_to_chol_dd(d_cur, 0)
	mut q_sq_dd := CholDD{}
	for i := 0; i < n; i++ {
		if q_bi[i].limbs.len > 0 {
			qi_dd := chol_dd_div(psd_bi_to_chol_dd(q_bi[i], q_exp[i]), d_dd)
			out.q_dd[i] = qi_dd
			q_sq_dd = chol_dd_add(q_sq_dd, chol_dd_mul(qi_dd, qi_dd))
		}
	}
	out.q_sq_dd = q_sq_dd
	if !compute_rho {
		return out
	}
	// Exact sign and 106-bit value of 1 - alpha * ||q||^2 = (D^2 - alpha * sum Q[i]^2 * 2^{2*q_exp[i]}) / D^2.
	mut d2 := psd_bi_mul(d_cur, d_cur)
	defer {
		d2.destroy()
	}
	_, a_mant, a_exp := f64_exact_dyadic(alpha)
	mut a_bi := psd_bi_from_u64(a_mant, true) // negative -alpha
	defer {
		a_bi.destroy()
	}
	mut r_terms := []PsdBigInt{len: n + 1, cap: n + 1}
	defer {
		for i := 0; i < r_terms.len; i++ {
			r_terms[i].destroy()
		}
		unsafe { r_terms.free() }
	}
	mut r_exp := [max_covariance_dim + 1]int{}
	r_terms[0] = d2.clone()
	r_exp[0] = 0
	mut rn := 1
	for i := 0; i < n; i++ {
		if q_bi[i].limbs.len == 0 || a_mant == 0 {
			continue
		}
		mut qq := psd_bi_mul(q_bi[i], q_bi[i])
		mut term := psd_bi_mul(a_bi, qq)
		qq.destroy()
		r_terms[rn] = term
		r_exp[rn] = a_exp + 2 * q_exp[i]
		rn++
	}
	mut min_re := r_exp[0]
	for t := 1; t < rn; t++ {
		if r_exp[t] < min_re {
			min_re = r_exp[t]
		}
	}
	mut rho_num := PsdBigInt{}
	defer {
		rho_num.destroy()
	}
	for t := 0; t < rn; t++ {
		sh := r_exp[t] - min_re
		mut next_r := PsdBigInt{}
		if sh > 0 {
			sl := psd_bi_shl_limbs(r_terms[t].limbs, sh)
			mut shifted := PsdBigInt{
				neg:   r_terms[t].neg
				limbs: sl
			}
			next_r = psd_bi_add(rho_num, shifted)
			shifted.destroy()
		} else {
			next_r = psd_bi_add(rho_num, r_terms[t])
		}
		rho_num.destroy()
		rho_num = next_r
	}
	if rho_num.limbs.len == 0 {
		out.rho_sign = 0
		out.rho_gt_eps = false
		out.rho_dd = CholDD{}
	} else {
		out.rho_sign = if rho_num.neg { -1 } else { 1 }
		out.rho_dd = chol_dd_div(psd_bi_to_chol_dd(rho_num, min_re), psd_bi_to_chol_dd(d2,
			0))
		if !rho_num.neg {
			_, eps_mant, eps_exp := f64_exact_dyadic(chol_cancel_eps)
			mut eps_bi := psd_bi_from_u64(eps_mant, false)
			mut d2_eps := psd_bi_mul(d2, eps_bi)
			eps_bi.destroy()
			out.rho_gt_eps = psd_bi_cmp_scaled_pos(rho_num, min_re, d2_eps, eps_exp) > 0
			d2_eps.destroy()
		}
	}
	return out
}

// Compare |a| vs |b| in exponent-separated CholDD domain without binary64 underflow/overflow.
// Returns -1 if |a| < |b|, 0 if |a| == |b|, +1 if |a| > |b|.
@[inline]
fn chol_dd_cmp_abs(a CholDD, b CholDD) int {
	a_zero := a.hi == 0.0
	b_zero := b.hi == 0.0
	if a_zero && b_zero {
		return 0
	}
	if a_zero {
		return -1
	}
	if b_zero {
		return 1
	}
	if a.exp != b.exp {
		return if a.exp > b.exp { 1 } else { -1 }
	}
	aa := if a.hi < 0.0 { chol_dd_neg(a) } else { a }
	bb := if b.hi < 0.0 { chol_dd_neg(b) } else { b }
	diff := chol_dd_add(aa, chol_dd_neg(bb))
	if diff.hi > 0.0 {
		return 1
	}
	if diff.hi < 0.0 {
		return -1
	}
	return 0
}

// Multi-term exact expansion forward solve L * q = residual with Higham componentwise
// error monitoring and exact PsdBigInt fallback whenever truncation, buffer saturation,
// or amplified non-dyadic rounding could affect ||q||_2^2.
fn cholesky_forward_solve_dd_norm_sq(l []f64, n int, residual []f64) CholDD {
	max_terms_per_q := 16
	mut q_pool := []CholTerm{len: n * max_terms_per_q, cap: n * max_terms_per_q}
	defer {
		unsafe { q_pool.free() }
	}
	mut q_len := [max_covariance_dim]int{}
	mut err_q := [max_covariance_dim]CholDD{}
	mut row_buf := [chol_max_exp_buf]CholTerm{}
	mut needs_exact := false
	for i := 0; i < n; i++ {
		mut rn := 0
		vi := chol_term_from_scaled(residual[i], 0)
		mut has_row_term := vi.m != 0.0
		if vi.m != 0.0 {
			row_buf[0] = vi
			rn = 1
		}
		row_off := i * n
		mut row_err := CholDD{}
		for k := 0; k < i && !needs_exact; k++ {
			lik := l[row_off + k]
			ql := q_len[k]
			if lik == 0.0 || ql == 0 {
				continue
			}
			if err_q[k].hi > 0.0 {
				row_err = chol_dd_add(row_err, chol_dd_mul(chol_dd_from_f64(math.abs(lik)),
					err_q[k]))
			}
			q_base := k * max_terms_per_q
			for qi_idx := 0; qi_idx < ql && !needs_exact; qi_idx++ {
				qt := q_pool[q_base + qi_idx]
				h_hi, h_lo := chol_prod_terms(-lik, qt.m, qt.exp)
				if h_hi.m != 0.0 {
					has_row_term = true
				}
				adds := [h_lo, h_hi]!
				for t in adds {
					if t.m == 0.0 {
						continue
					}
					if rn >= chol_max_exp_buf - 1 {
						needs_exact = true
						break
					}
					mut cur := t
					mut out := 0
					for idx := 0; idx < rn; idx++ {
						hi, lo := chol_term_two_sum(cur, row_buf[idx])
						if lo.m != 0.0 {
							row_buf[out] = lo
							out++
						}
						cur = hi
					}
					if cur.m != 0.0 {
						if out >= chol_max_exp_buf {
							needs_exact = true
							break
						}
						row_buf[out] = cur
						out++
					}
					rn = out
					if rn >= chol_compress_trigger {
						mut cq := row_buf[rn - 1]
						mut bottom := rn - 1
						for idx := rn - 2; idx >= 0; idx-- {
							hi, lo := chol_term_two_sum(cq, row_buf[idx])
							if lo.m != 0.0 {
								row_buf[bottom] = hi
								bottom--
								cq = lo
							} else {
								cq = hi
							}
						}
						row_buf[bottom] = cq
						mut top := 0
						for idx := bottom + 1; idx < rn; idx++ {
							hi, lo := chol_term_two_sum(row_buf[idx], cq)
							if lo.m != 0.0 {
								row_buf[top] = lo
								top++
							}
							cq = hi
						}
						if cq.m != 0.0 {
							row_buf[top] = cq
							top++
						}
						rn = top
						if rn >= chol_max_exp_buf - 2 {
							needs_exact = true
							break
						}
					}
				}
			}
		}
		if needs_exact {
			break
		}
		if rn > 1 {
			mut cq := row_buf[rn - 1]
			mut bottom := rn - 1
			for idx := rn - 2; idx >= 0; idx-- {
				hi, lo := chol_term_two_sum(cq, row_buf[idx])
				if lo.m != 0.0 {
					row_buf[bottom] = hi
					bottom--
					cq = lo
				} else {
					cq = hi
				}
			}
			row_buf[bottom] = cq
			mut top := 0
			for idx := bottom + 1; idx < rn; idx++ {
				hi, lo := chol_term_two_sum(row_buf[idx], cq)
				if lo.m != 0.0 {
					row_buf[top] = lo
					top++
				}
				cq = hi
			}
			if cq.m != 0.0 {
				row_buf[top] = cq
				top++
			}
			rn = top
		}
		lii := l[row_off + i]
		ml, el := math.frexp(lii)
		q_base := i * max_terms_per_q
		mut q_cnt := 0
		mut div_inexact := false
		keep_min := if rn > max_terms_per_q / 2 { rn - (max_terms_per_q / 2) } else { 0 }
		for k_idx := 0; k_idx < keep_min; k_idx++ {
			row_err = chol_dd_add(row_err, CholDD{
				hi:  math.abs(row_buf[k_idx].m)
				lo:  0.0
				exp: row_buf[k_idx].exp
			})
		}
		for k_idx := rn - 1; k_idx >= keep_min; k_idx-- {
			src_t := row_buf[k_idx]
			td := chol_dd_div_f64(CholDD{
				hi:  src_t.m
				lo:  0.0
				exp: src_t.exp
			}, lii)
			if td.lo != 0.0 {
				div_inexact = true
			} else {
				chk := math.fma(math.ldexp(td.hi, td.exp + el - src_t.exp), ml, -src_t.m)
				if chk != 0.0 {
					div_inexact = true
				}
			}
			if td.hi != 0.0 && q_cnt < max_terms_per_q {
				q_pool[q_base + q_cnt] = CholTerm{
					m:   td.hi
					exp: td.exp
				}
				q_cnt++
			}
			if td.lo != 0.0 && q_cnt < max_terms_per_q {
				q_pool[q_base + q_cnt] = chol_term_from_scaled(td.lo, td.exp)
				q_cnt++
			}
		}
		q_len[i] = q_cnt
		if div_inexact && q_cnt > 0 {
			local_err := CholDD{
				hi:  0.5
				lo:  0.0
				exp: q_pool[q_base].exp - 99
			}
			row_err = chol_dd_add(row_err, chol_dd_mul(chol_dd_from_f64(lii), local_err))
		}
		if row_err.hi > 0.0 {
			err_q[i] = chol_dd_div_f64(row_err, lii)
		}
		if has_row_term && rn == 0 && row_err.hi > 0.0 {
			needs_exact = true
			break
		}
	}
	if !needs_exact {
		mut q_sq := CholDD{}
		mut err_sq := CholDD{}
		two_dd := chol_dd_from_f64(2.0)
		for i := 0; i < n; i++ {
			ql := q_len[i]
			mut qi_dd := CholDD{}
			if ql > 0 {
				q_base := i * max_terms_per_q
				qi_dd = CholDD{
					hi:  q_pool[q_base].m
					lo:  0.0
					exp: q_pool[q_base].exp
				}
				if ql >= 2 {
					qi_dd = chol_dd_add(qi_dd, CholDD{
						hi:  q_pool[q_base + 1].m
						lo:  0.0
						exp: q_pool[q_base + 1].exp
					})
				}
				q_sq = chol_dd_add(q_sq, chol_dd_mul(qi_dd, qi_dd))
			}
			if err_q[i].hi > 0.0 {
				aq := if qi_dd.hi < 0.0 { chol_dd_neg(qi_dd) } else { qi_dd }
				term_u := chol_dd_add(chol_dd_mul(two_dd, chol_dd_mul(aq, err_q[i])),
					chol_dd_mul(err_q[i], err_q[i]))
				err_sq = chol_dd_add(err_sq, term_u)
			}
		}
		// Require rigorous ||q||^2 forward error < 2^-65 * ||q||^2 to trust DD norm without exact solve.
		if err_sq.hi == 0.0 || (q_sq.hi > 0.0 && q_sq.exp - err_sq.exp >= 65) {
			return q_sq
		}
	}
	ex := cholesky_solve_exact_bi(l, n, residual, 1.0, false)
	return ex.q_sq_dd
}

// Overflow-safe row cancellation check matching cholesky_factorize's chol_cancel_eps
// with a 1% boundary guard so disputed rows escalate to exact PsdBigInt verification.
fn row_near_cancel_eps(l []f64, row_off int, i int, lii f64, max_abs f64) bool {
	if i == 0 || max_abs == 0.0 || lii <= 0.0 {
		return lii <= 0.0
	}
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
	return diag_sq <= (1.01 * chol_cancel_eps) * (off_sq + diag_sq)
}

struct ExactDetResult {
mut:
	det PsdBigInt
	exp int
}

fn (mut d ExactDetResult) destroy() {
	d.det.destroy()
	d.exp = 0
}

// Exact determinant of a known strictly PD dyadic matrix P[i,j] = p_bi[i,j] * 2^{p_exp[i,j]}
// via unpivoted Bareiss elimination: det(P) = p_{n-1} * 2^{n * min_exp - 2 * sum s_shift}.
fn cholesky_bareiss_det_pbi(p_bi []PsdBigInt, p_exp []int, n int) ExactDetResult {
	mut s_shift := [max_covariance_dim]int{}
	mut sum_s := 0
	for i := 0; i < n; i++ {
		d_dd := psd_bi_to_chol_dd(p_bi[i * n + i], p_exp[i * n + i])
		half_e := if d_dd.exp >= 0 { d_dd.exp / 2 } else { (d_dd.exp - 1) / 2 }
		s_shift[i] = -half_e
		sum_s += s_shift[i]
	}
	mut has_min := false
	mut min_exp := 0
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if p_bi[i * n + j].limbs.len > 0 {
				ex_s := p_exp[i * n + j] + s_shift[i] + s_shift[j]
				if !has_min || ex_s < min_exp {
					min_exp = ex_s
					has_min = true
				}
			}
		}
	}
	if !has_min {
		return ExactDetResult{}
	}
	mut w := []PsdBigInt{len: n * n, cap: n * n}
	defer {
		for idx := 0; idx < w.len; idx++ {
			w[idx].destroy()
		}
		unsafe { w.free() }
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if p_bi[i * n + j].limbs.len > 0 {
				sh := (p_exp[i * n + j] + s_shift[i] + s_shift[j]) - min_exp
				if sh > 0 {
					sl := psd_bi_shl_limbs(p_bi[i * n + j].limbs, sh)
					w[i * n + j] = PsdBigInt{
						neg:   p_bi[i * n + j].neg
						limbs: sl
					}
				} else {
					w[i * n + j] = p_bi[i * n + j].clone()
				}
			}
		}
	}
	mut p_prev := psd_bi_from_u64(1, false)
	for k := 0; k < n; k++ {
		p_k := w[k * n + k]
		if p_k.neg || p_k.limbs.len == 0 {
			p_prev.destroy()
			return ExactDetResult{}
		}
		for i := k + 1; i < n; i++ {
			wik := w[i * n + k]
			for j := i; j < n; j++ {
				wjk := w[j * n + k]
				if wik.limbs.len == 0 && wjk.limbs.len == 0 && w[i * n + j].limbs.len == 0 {
					continue
				}
				mut num := PsdBigInt{}
				if wik.limbs.len == 0 || wjk.limbs.len == 0 {
					num = psd_bi_mul(p_k, w[i * n + j])
				} else {
					mut t1 := psd_bi_mul(p_k, w[i * n + j])
					mut t2 := psd_bi_mul(wik, wjk)
					num = psd_bi_sub(t1, t2)
					t1.destroy()
					t2.destroy()
				}
				mut val := PsdBigInt{}
				if k > 0 {
					val = psd_bi_div_exact(num, p_prev)
					num.destroy()
				} else {
					val = num
				}
				w[i * n + j].destroy()
				w[i * n + j] = val
				if j != i {
					w[j * n + i].destroy()
					w[j * n + i] = val.clone()
				}
			}
		}
		p_prev.destroy()
		p_prev = w[k * n + k]
		w[k * n + k] = PsdBigInt{}
	}
	return ExactDetResult{
		det: p_prev
		exp: n * min_exp - 2 * sum_s
	}
}

// Shared exact unpivoted PsdBigInt Bareiss LDL^T engine for exact rank-1 updates/downdates.
// Extracts L_out to 0.5 ULP with exact chol_cancel_eps and strict-PD classification, and
// returns exact det(P) = det * 2^exp for global rho^2 = det(P_new) / det(P_old) checks.
fn cholesky_bareiss_from_pbi(p_bi []PsdBigInt, p_exp []int, n int, is_downdate bool, mut l_out []f64) !ExactDetResult {
	msg_not_psd := if is_downdate {
		'Cholesky rank-1 downdate is not positive semi-definite'
	} else {
		'Cholesky rank-1 update is not positive semi-definite'
	}
	msg_sing := if is_downdate {
		'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold'
	} else {
		'Cholesky rank-1 update violates positive-definiteness threshold'
	}
	msg_ovf := if is_downdate {
		'overflow during Cholesky rank-1 downdate'
	} else {
		'overflow during Cholesky rank-1 update'
	}
	// Pre-check diagonals & Cauchy-Schwarz before returning singular so a zero diagonal
	// with a nonzero off-diagonal (e.g. leading [[0, -1], [-1, 1]]) classifies as non-PSD (200307).
	mut has_zero_diag := false
	for i := 0; i < n; i++ {
		d := p_bi[i * n + i]
		if d.neg && d.limbs.len > 0 {
			return errors.new_literal(err_not_psd, .invalid_input, msg_not_psd)
		}
		if d.limbs.len == 0 {
			has_zero_diag = true
			for j := 0; j < n; j++ {
				if j != i && p_bi[i * n + j].limbs.len > 0 {
					return errors.new_literal(err_not_psd, .invalid_input, msg_not_psd)
				}
			}
		}
	}
	if has_zero_diag {
		return errors.new_literal(err_singular_covariance, .invalid_input, msg_sing)
	}
	mut s_shift := [max_covariance_dim]int{}
	mut sum_s := 0
	for i := 0; i < n; i++ {
		d_dd := psd_bi_to_chol_dd(p_bi[i * n + i], p_exp[i * n + i])
		half_e := if d_dd.exp >= 0 { d_dd.exp / 2 } else { (d_dd.exp - 1) / 2 }
		s_shift[i] = -half_e
		sum_s += s_shift[i]
	}
	mut has_min := false
	mut min_exp := 0
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if p_bi[i * n + j].limbs.len > 0 {
				ex_s := p_exp[i * n + j] + s_shift[i] + s_shift[j]
				if !has_min || ex_s < min_exp {
					min_exp = ex_s
					has_min = true
				}
			}
		}
	}
	if !has_min {
		return errors.new_literal(err_singular_covariance, .invalid_input, msg_sing)
	}
	if (min_exp & 1) != 0 {
		min_exp--
	}
	half_min_exp := min_exp / 2
	mut w := []PsdBigInt{len: n * n, cap: n * n}
	defer {
		for idx := 0; idx < w.len; idx++ {
			w[idx].destroy()
		}
		unsafe { w.free() }
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if p_bi[i * n + j].limbs.len > 0 {
				sh := (p_exp[i * n + j] + s_shift[i] + s_shift[j]) - min_exp
				if sh > 0 {
					sl := psd_bi_shl_limbs(p_bi[i * n + j].limbs, sh)
					w[i * n + j] = PsdBigInt{
						neg:   p_bi[i * n + j].neg
						limbs: sl
					}
				} else {
					w[i * n + j] = p_bi[i * n + j].clone()
				}
			}
		}
	}
	mut p_prev := psd_bi_from_u64(1, false)
	mut det_ok := false
	defer {
		if !det_ok {
			p_prev.destroy()
		}
	}
	_, eps_mant, eps_exp := f64_exact_dyadic(chol_cancel_eps)
	mut eps_bi := psd_bi_from_u64(eps_mant, false)
	defer {
		eps_bi.destroy()
	}
	for k := 0; k < n; k++ {
		p_k := w[k * n + k]
		if p_k.neg && p_k.limbs.len > 0 {
			return errors.new_literal(err_not_psd, .invalid_input, msg_not_psd)
		}
		if p_k.limbs.len == 0 {
			for r := k; r < n; r++ {
				if w[r * n + r].neg && w[r * n + r].limbs.len > 0 {
					return errors.new_literal(err_not_psd, .invalid_input, msg_not_psd)
				}
				if r > k && w[r * n + k].limbs.len > 0 {
					return errors.new_literal(err_not_psd, .invalid_input, msg_not_psd)
				}
			}
			return errors.new_literal(err_singular_covariance, .invalid_input, msg_sing)
		}
		rem_exp := min_exp - 2 * s_shift[k]
		mut p_akk := psd_bi_mul(p_prev, p_bi[k * n + k])
		has_sum_sq := psd_bi_cmp_scaled_pos(p_k, rem_exp, p_akk, p_exp[k * n + k]) < 0
		if has_sum_sq {
			mut rhs_eps := psd_bi_mul(p_akk, eps_bi)
			violates_eps := psd_bi_cmp_scaled_pos(p_k, rem_exp, rhs_eps, p_exp[k * n + k] + eps_exp) <= 0
			rhs_eps.destroy()
			if violates_eps {
				p_akk.destroy()
				return errors.new_literal(err_singular_covariance, .invalid_input, msg_sing)
			}
		}
		p_akk.destroy()
		p_prev_dd := psd_bi_to_chol_dd(p_prev, 0)
		p_k_dd := psd_bi_to_chol_dd(p_k, 0)
		denom_dd := chol_dd_sqrt(chol_dd_mul(p_prev_dd, p_k_dd))
		for i := k; i < n; i++ {
			if w[i * n + k].limbs.len == 0 {
				l_out[i * n + k] = 0.0
				continue
			}
			num_dd := psd_bi_to_chol_dd(w[i * n + k], half_min_exp - s_shift[i])
			val_f := chol_dd_to_f64_exact(chol_dd_div(num_dd, denom_dd))
			if !math.is_finite(val_f) {
				return errors.new_literal(err_overflow, .invalid_input, msg_ovf)
			}
			if i == k && val_f <= 0.0 {
				return errors.new_literal(err_singular_covariance, .invalid_input, msg_sing)
			}
			l_out[i * n + k] = if val_f == 0.0 { 0.0 } else { val_f }
		}
		for j := k + 1; j < n; j++ {
			l_out[k * n + j] = 0.0
		}
		for i := k + 1; i < n; i++ {
			wik := w[i * n + k]
			for j := i; j < n; j++ {
				wjk := w[j * n + k]
				if wik.limbs.len == 0 && wjk.limbs.len == 0 && w[i * n + j].limbs.len == 0 {
					continue
				}
				mut num := PsdBigInt{}
				if wik.limbs.len == 0 || wjk.limbs.len == 0 {
					num = psd_bi_mul(p_k, w[i * n + j])
				} else {
					mut t1 := psd_bi_mul(p_k, w[i * n + j])
					mut t2 := psd_bi_mul(wik, wjk)
					num = psd_bi_sub(t1, t2)
					t1.destroy()
					t2.destroy()
				}
				mut val := PsdBigInt{}
				if k > 0 {
					val = psd_bi_div_exact(num, p_prev)
					num.destroy()
				} else {
					val = num
				}
				w[i * n + j].destroy()
				w[i * n + j] = val
				if j != i {
					w[j * n + i].destroy()
					w[j * n + i] = val.clone()
				}
			}
		}
		p_prev.destroy()
		p_prev = w[k * n + k]
		w[k * n + k] = PsdBigInt{}
	}
	det_ok = true
	return ExactDetResult{
		det: p_prev
		exp: n * min_exp - 2 * sum_s
	}
}

// Exact arbitrary-precision PsdBigInt rank-1 update/downdate reconstruction:
// computes P_new = L_in * L_in^T +- alpha * v * v^T with zero intermediate rounding error
// and extracts L_out to 0.5 ULP via unpivoted exact Bareiss LDL^T with exact chol_cancel_eps
// enforcement.
fn cholesky_rank1_exact_bi(l_in []f64, n int, alpha f64, v []f64, is_downdate bool, mut l_out []f64) ! {
	mut p_bi := []PsdBigInt{len: n * n, cap: n * n}
	mut p_exp := []int{len: n * n, cap: n * n}
	defer {
		for idx := 0; idx < p_bi.len; idx++ {
			p_bi[idx].destroy()
		}
		unsafe {
			p_bi.free()
			p_exp.free()
		}
	}
	_, a_mant, a_exp := f64_exact_dyadic(alpha)
	mut a_bi := if a_mant != 0 { psd_bi_from_u64(a_mant, false) } else { PsdBigInt{} }
	defer {
		a_bi.destroy()
	}
	mut terms_bi := []PsdBigInt{len: n + 1, cap: n + 1}
	mut terms_exp := [max_covariance_dim + 1]int{}
	defer {
		for idx := 0; idx < terms_bi.len; idx++ {
			terms_bi[idx].destroy()
		}
		unsafe { terms_bi.free() }
	}
	for i := 0; i < n; i++ {
		vi_neg, vi_mant, vi_exp := f64_exact_dyadic(v[i])
		for j := i; j < n; j++ {
			mut tn := 0
			for k := 0; k <= i; k++ {
				lik_neg, lik_mant, lik_exp := f64_exact_dyadic(l_in[i * n + k])
				ljk_neg, ljk_mant, ljk_exp := f64_exact_dyadic(l_in[j * n + k])
				if lik_mant == 0 || ljk_mant == 0 {
					continue
				}
				mut b1 := psd_bi_from_u64(lik_mant, lik_neg != ljk_neg)
				mut b2 := psd_bi_from_u64(ljk_mant, false)
				terms_bi[tn] = psd_bi_mul(b1, b2)
				b1.destroy()
				b2.destroy()
				terms_exp[tn] = lik_exp + ljk_exp
				tn++
			}
			vj_neg, vj_mant, vj_exp := f64_exact_dyadic(v[j])
			if a_mant != 0 && vi_mant != 0 && vj_mant != 0 {
				sign_v := (vi_neg != vj_neg) != is_downdate
				mut b1 := psd_bi_from_u64(vi_mant, sign_v)
				mut b2 := psd_bi_from_u64(vj_mant, false)
				mut vv := psd_bi_mul(b1, b2)
				b1.destroy()
				b2.destroy()
				terms_bi[tn] = psd_bi_mul(a_bi, vv)
				vv.destroy()
				terms_exp[tn] = a_exp + vi_exp + vj_exp
				tn++
			}
			mut acc := PsdBigInt{}
			mut acc_e := 0
			if tn > 0 {
				mut min_te := terms_exp[0]
				for t := 1; t < tn; t++ {
					if terms_exp[t] < min_te {
						min_te = terms_exp[t]
					}
				}
				acc_e = min_te
				for t := 0; t < tn; t++ {
					sh := terms_exp[t] - min_te
					mut next_a := PsdBigInt{}
					if sh > 0 {
						sl := psd_bi_shl_limbs(terms_bi[t].limbs, sh)
						mut shifted := PsdBigInt{
							neg:   terms_bi[t].neg
							limbs: sl
						}
						next_a = psd_bi_add(acc, shifted)
						shifted.destroy()
					} else {
						next_a = psd_bi_add(acc, terms_bi[t])
					}
					acc.destroy()
					acc = next_a
					terms_bi[t].destroy()
				}
			}
			if acc.limbs.len > 0 {
				tz := psd_bi_strip_tz(mut acc)
				acc_e += tz
			}
			p_bi[i * n + j] = acc
			p_exp[i * n + j] = acc_e
			if j != i {
				p_bi[j * n + i] = acc.clone()
				p_exp[j * n + i] = acc_e
			}
		}
	}
	mut det_res := cholesky_bareiss_from_pbi(p_bi, p_exp, n, is_downdate, mut l_out)!
	det_res.destroy()
}

// Exact rank-1 update/downdate directly from an exact arbitrary-precision dyadic covariance
// P_old[i,j] = old_bi[i,j] * 2^{old_exp[i,j]}. Preserves exact dyadic backing across arbitrary
// update/downdate chains (even when entries exceed 53 bits) and enforces the exact global
// determinant ratio rho^2 = det(P_new) / det(P_old) > chol_cancel_eps on downdates.
fn cholesky_rank1_from_pbi_exact(old_bi []PsdBigInt, old_exp []int, n int, alpha f64, v []f64, is_downdate bool, mut l_out []f64) !ExactPbiMat {
	mut p_bi := []PsdBigInt{len: n * n, cap: n * n}
	mut p_exp := []int{len: n * n, cap: n * n}
	mut ok := false
	defer {
		if !ok {
			for idx := 0; idx < p_bi.len; idx++ {
				p_bi[idx].destroy()
			}
			unsafe {
				p_bi.free()
				p_exp.free()
			}
		}
	}
	_, a_mant, a_exp := f64_exact_dyadic(alpha)
	mut a_bi := if a_mant != 0 { psd_bi_from_u64(a_mant, false) } else { PsdBigInt{} }
	defer {
		a_bi.destroy()
	}
	for i := 0; i < n; i++ {
		vi_neg, vi_mant, vi_exp := f64_exact_dyadic(v[i])
		for j := i; j < n; j++ {
			idx := i * n + j
			vj_neg, vj_mant, vj_exp := f64_exact_dyadic(v[j])
			has_c := old_bi[idx].limbs.len > 0
			has_v := a_mant != 0 && vi_mant != 0 && vj_mant != 0
			mut acc := PsdBigInt{}
			mut acc_e := 0
			if has_c && !has_v {
				acc = old_bi[idx].clone()
				acc_e = old_exp[idx]
			} else if !has_c && has_v {
				sign_v := (vi_neg != vj_neg) != is_downdate
				mut b1 := psd_bi_from_u64(vi_mant, sign_v)
				mut b2 := psd_bi_from_u64(vj_mant, false)
				mut vv := psd_bi_mul(b1, b2)
				b1.destroy()
				b2.destroy()
				acc = psd_bi_mul(a_bi, vv)
				vv.destroy()
				acc_e = a_exp + vi_exp + vj_exp
			} else if has_c && has_v {
				c_e := old_exp[idx]
				sign_v := (vi_neg != vj_neg) != is_downdate
				mut b1 := psd_bi_from_u64(vi_mant, sign_v)
				mut b2 := psd_bi_from_u64(vj_mant, false)
				mut vv := psd_bi_mul(b1, b2)
				b1.destroy()
				b2.destroy()
				mut v_bi := psd_bi_mul(a_bi, vv)
				vv.destroy()
				v_e := a_exp + vi_exp + vj_exp
				min_te := if c_e <= v_e { c_e } else { v_e }
				acc_e = min_te
				if c_e == v_e {
					acc = psd_bi_add(old_bi[idx], v_bi)
				} else if c_e > v_e {
					sl := psd_bi_shl_limbs(old_bi[idx].limbs, c_e - v_e)
					mut sc := PsdBigInt{
						neg:   old_bi[idx].neg
						limbs: sl
					}
					acc = psd_bi_add(sc, v_bi)
					sc.destroy()
				} else {
					sl := psd_bi_shl_limbs(v_bi.limbs, v_e - c_e)
					mut sv := PsdBigInt{
						neg:   v_bi.neg
						limbs: sl
					}
					acc = psd_bi_add(old_bi[idx], sv)
					sv.destroy()
				}
				v_bi.destroy()
			}
			if acc.limbs.len > 0 {
				tz := psd_bi_strip_tz(mut acc)
				acc_e += tz
			}
			p_bi[idx] = acc
			p_exp[idx] = acc_e
			if j != i {
				p_bi[j * n + i] = acc.clone()
				p_exp[j * n + i] = acc_e
			}
		}
	}
	mut det_new := cholesky_bareiss_from_pbi(p_bi, p_exp, n, is_downdate, mut l_out)!
	defer {
		det_new.destroy()
	}
	if is_downdate {
		// Enforce exact global Matrix Determinant Lemma rho^2 = det(P_new)/det(P_old) > chol_cancel_eps.
		mut det_old := cholesky_bareiss_det_pbi(old_bi, old_exp, n)
		defer {
			det_old.destroy()
		}
		_, eps_mant, eps_exp := f64_exact_dyadic(chol_cancel_eps)
		mut eps_bi := psd_bi_from_u64(eps_mant, false)
		mut rhs := psd_bi_mul(det_old.det, eps_bi)
		eps_bi.destroy()
		violates_rho := psd_bi_cmp_scaled_pos(det_new.det, det_new.exp, rhs, det_old.exp + eps_exp) <= 0
		rhs.destroy()
		if violates_rho {
			return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold')
		}
	}
	ok = true
	return ExactPbiMat{
		bi:  p_bi
		exp: p_exp
	}
}

fn compute_rank1_update_dd(l_in []f64, n int, alpha f64, v []f64, mut l_out []f64) ! {
	sa_dd := chol_dd_sqrt(chol_dd_from_f64(alpha))
	mut w := [max_covariance_dim]CholDD{}
	for i := 0; i < n; i++ {
		w[i] = chol_dd_mul(sa_dd, chol_dd_from_f64(v[i]))
		wf := chol_dd_to_f64(w[i])
		if !math.is_finite(wf) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow scaling rank-1 update vector')
		}
	}
	for k := 0; k < n; k++ {
		wk := w[k]
		if wk.hi == 0.0 {
			continue
		}
		lkk := chol_dd_from_f64(l_out[k * n + k])
		r := chol_dd_sqrt(chol_dd_add(chol_dd_mul(lkk, lkk), chol_dd_mul(wk, wk)))
		rf := chol_dd_to_f64_exact(r)
		if !math.is_finite(rf) || rf <= 0.0 {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 update')
		}
		c := chol_dd_div(lkk, r)
		s := chol_dd_div(wk, r)
		l_out[k * n + k] = rf
		for i := k + 1; i < n; i++ {
			idx := i * n + k
			lik := chol_dd_from_f64(l_out[idx])
			wi := w[i]
			p1 := chol_dd_mul(c, lik)
			p2 := chol_dd_mul(s, wi)
			new_lik_dd := chol_dd_add(p1, p2)
			q1 := chol_dd_neg(chol_dd_mul(s, lik))
			q2 := chol_dd_mul(c, wi)
			new_wi_dd := chol_dd_add(q1, q2)
			if p1.hi != 0.0 && p2.hi != 0.0 {
				mp := if p1.exp >= p2.exp { p1.exp } else { p2.exp }
				if new_lik_dd.hi == 0.0 || mp - new_lik_dd.exp >= 80 {
					return cholesky_rank1_exact_bi(l_in, n, alpha, v, false, mut l_out)
				}
			}
			if q1.hi != 0.0 && q2.hi != 0.0 {
				mq := if q1.exp >= q2.exp { q1.exp } else { q2.exp }
				if new_wi_dd.hi == 0.0 || mq - new_wi_dd.exp >= 80 {
					return cholesky_rank1_exact_bi(l_in, n, alpha, v, false, mut l_out)
				}
			}
			new_lik := chol_dd_to_f64_exact(new_lik_dd)
			if !math.is_finite(new_lik) || !math.is_finite(chol_dd_to_f64(new_wi_dd)) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 update')
			}
			l_out[idx] = if new_lik == 0.0 { 0.0 } else { new_lik }
			w[i] = new_wi_dd
		}
	}
	for i := 1; i < n; i++ {
		row_off := i * n
		mut max_abs := 0.0
		for k := 0; k <= i; k++ {
			al := if l_out[row_off + k] < 0.0 { -l_out[row_off + k] } else { l_out[row_off + k] }
			if al > max_abs {
				max_abs = al
			}
		}
		if row_near_cancel_eps(l_out, row_off, i, l_out[row_off + i], max_abs) {
			return cholesky_rank1_exact_bi(l_in, n, alpha, v, false, mut l_out)
		}
	}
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
	mut needs_dd := false
	for i := 0; i < n; i++ {
		wi := sa * v[i]
		if !math.is_finite(wi) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow scaling rank-1 update vector')
		}
		if v[i] != 0.0 && math.abs(wi) < 1e-290 {
			needs_dd = true
		}
		w[i] = wi
	}
	if needs_dd {
		return compute_rank1_update_dd(l_in, n, alpha, v, mut l_out)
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
		if math.abs(s) < 1e-290 || math.abs(c) < 1e-290 {
			for ri := 0; ri < n; ri++ {
				rrow := ri * n
				for rj := 0; rj <= ri; rj++ {
					l_out[rrow + rj] = l_in[rrow + rj]
				}
				for rj := ri + 1; rj < n; rj++ {
					l_out[rrow + rj] = 0.0
				}
			}
			return compute_rank1_update_dd(l_in, n, alpha, v, mut l_out)
		}
		for i := k + 1; i < n; i++ {
			idx := i * n + k
			lik := l_out[idx]
			wi := w[i]
			new_lik := c * lik + s * wi
			new_wi := -s * lik + c * wi
			if !math.is_finite(new_lik) || !math.is_finite(new_wi) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 update')
			}
			// Guard against intermediate Givens cancellation, underflow, or subnormalization
			// losing representable entries on either new_lik or new_wi.
			lik_scale := math.abs(c * lik) + math.abs(s * wi)
			wi_scale := math.abs(s * lik) + math.abs(c * wi)
			if (new_wi == 0.0 && (lik != 0.0 || wi != 0.0))
				|| (new_lik == 0.0 && (lik != 0.0 || wi != 0.0))
				|| (lik_scale > 0.0 && math.abs(new_lik) < 1e-6 * lik_scale)
				|| (wi_scale > 0.0 && math.abs(new_wi) < 1e-6 * wi_scale)
				|| (new_wi != 0.0 && math.abs(new_wi) < 1e-290)
				|| (new_lik != 0.0 && math.abs(new_lik) < 1e-290) {
				for ri := 0; ri < n; ri++ {
					rrow := ri * n
					for rj := 0; rj <= ri; rj++ {
						l_out[rrow + rj] = l_in[rrow + rj]
					}
					for rj := ri + 1; rj < n; rj++ {
						l_out[rrow + rj] = 0.0
					}
				}
				return compute_rank1_update_dd(l_in, n, alpha, v, mut l_out)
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
		if row_near_cancel_eps(l_out, row_off, i, l_out[row_off + i], max_abs) {
			for ri := 0; ri < n; ri++ {
				rrow := ri * n
				for rj := 0; rj <= ri; rj++ {
					l_out[rrow + rj] = l_in[rrow + rj]
				}
				for rj := ri + 1; rj < n; rj++ {
					l_out[rrow + rj] = 0.0
				}
			}
			return compute_rank1_update_dd(l_in, n, alpha, v, mut l_out)
		}
	}
}

// Exact arbitrary-precision PsdBigInt fallback on P_new = L L^T - alpha v v^T whenever
// a downdated row violates or lies within 1% of chol_cancel_eps (avoids binary64 rounding
// distortion of P_new overturning a true singular verdict).
fn cholesky_downdate_fallback(l_in []f64, n int, alpha f64, v []f64, dd_rho_sq CholDD, rho_certified_gt_eps bool, mut l_out []f64) ! {
	eps_dd := chol_dd_from_f64(chol_cancel_eps)
	if !rho_certified_gt_eps {
		if dd_rho_sq.hi < 0.0 {
			return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate is not positive semi-definite')
		}
		if dd_rho_sq.hi == 0.0 || chol_dd_add(dd_rho_sq, chol_dd_neg(eps_dd)).hi <= 0.0 {
			return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold')
		}
	}
	cholesky_rank1_exact_bi(l_in, n, alpha, v, true, mut l_out)!
}

// 106-bit Double-Double O(d^2) dchdd downdate for ill-conditioned L or near-boundary rho_sq.
const downdate_terms_per_q = 16

struct DowndateExpansion {
mut:
	terms [chol_max_exp_buf]CholTerm
}

struct DowndateSolve {
mut:
	q_len [max_covariance_dim]int
	q     [max_covariance_dim]CholDD
	err_q [max_covariance_dim]CholDD
}

fn (mut row_buf DowndateExpansion) compress(rn int) int {
	mut cq := row_buf.terms[rn - 1]
	mut bottom := rn - 1
	for idx := rn - 2; idx >= 0; idx-- {
		hi, lo := chol_term_two_sum(cq, row_buf.terms[idx])
		if lo.m != 0.0 {
			row_buf.terms[bottom] = hi
			bottom--
			cq = lo
		} else {
			cq = hi
		}
	}
	row_buf.terms[bottom] = cq
	mut top := 0
	for idx := bottom + 1; idx < rn; idx++ {
		hi, lo := chol_term_two_sum(row_buf.terms[idx], cq)
		if lo.m != 0.0 {
			row_buf.terms[top] = lo
			top++
		}
		cq = hi
	}
	if cq.m != 0.0 {
		row_buf.terms[top] = cq
		top++
	}
	return top
}

fn (mut row_buf DowndateExpansion) add_term(rn int, t CholTerm) int {
	if t.m == 0.0 {
		return rn
	}
	if rn >= chol_max_exp_buf - 1 {
		return -1
	}
	mut cur := t
	mut out := 0
	for idx := 0; idx < rn; idx++ {
		hi, lo := chol_term_two_sum(cur, row_buf.terms[idx])
		if lo.m != 0.0 {
			row_buf.terms[out] = lo
			out++
		}
		cur = hi
	}
	if cur.m != 0.0 {
		if out >= chol_max_exp_buf {
			return -1
		}
		row_buf.terms[out] = cur
		out++
	}
	if out >= chol_compress_trigger {
		out = row_buf.compress(out)
		if out >= chol_max_exp_buf - 2 {
			return -1
		}
	}
	return out
}

fn accumulate_downdate_row(l_in []f64, n int, vi_f64 f64, i int, solve &DowndateSolve, q_pool []CholTerm, mut row_buf DowndateExpansion) (int, CholDD, bool) {
	mut rn := 0
	vi := chol_term_from_scaled(vi_f64, 0)
	mut has_term := vi.m != 0.0
	if vi.m != 0.0 {
		row_buf.terms[0] = vi
		rn = 1
	}
	row_off := i * n
	mut row_err := CholDD{}
	for k := 0; k < i; k++ {
		lik := l_in[row_off + k]
		ql := solve.q_len[k]
		if lik == 0.0 || ql == 0 {
			continue
		}
		if solve.err_q[k].hi > 0.0 {
			row_err = chol_dd_add(row_err, chol_dd_mul(chol_dd_from_f64(math.abs(lik)),
				solve.err_q[k]))
		}
		q_base := k * downdate_terms_per_q
		for qi_idx := 0; qi_idx < ql; qi_idx++ {
			qt := q_pool[q_base + qi_idx]
			h_hi, h_lo := chol_prod_terms(-lik, qt.m, qt.exp)
			if h_hi.m != 0.0 {
				has_term = true
			}
			adds := [h_lo, h_hi]!
			for t in adds {
				rn = row_buf.add_term(rn, t)
				if rn < 0 {
					return rn, row_err, has_term
				}
			}
		}
	}
	if rn > 1 {
		rn = row_buf.compress(rn)
	}
	return rn, row_err, has_term
}

fn divide_downdate_row(lii f64, i int, rn int, has_term bool, initial_err CholDD, row_buf &DowndateExpansion, mut solve DowndateSolve, mut q_pool []CholTerm) bool {
	mut row_err := initial_err
	ml, el := math.frexp(lii)
	q_base := i * downdate_terms_per_q
	mut q_cnt := 0
	mut div_inexact := false
	keep_min := if rn > downdate_terms_per_q / 2 { rn - (downdate_terms_per_q / 2) } else { 0 }
	for k_idx := 0; k_idx < keep_min; k_idx++ {
		row_err = chol_dd_add(row_err, CholDD{
			hi:  math.abs(row_buf.terms[k_idx].m)
			lo:  0.0
			exp: row_buf.terms[k_idx].exp
		})
	}
	for k_idx := rn - 1; k_idx >= keep_min; k_idx-- {
		src_t := row_buf.terms[k_idx]
		td := chol_dd_div_f64(CholDD{
			hi:  src_t.m
			lo:  0.0
			exp: src_t.exp
		}, lii)
		if td.lo != 0.0 {
			div_inexact = true
		} else {
			chk := math.fma(math.ldexp(td.hi, td.exp + el - src_t.exp), ml, -src_t.m)
			if chk != 0.0 {
				div_inexact = true
			}
		}
		if td.hi != 0.0 && q_cnt < downdate_terms_per_q {
			q_pool[q_base + q_cnt] = CholTerm{
				m:   td.hi
				exp: td.exp
			}
			q_cnt++
		}
		if td.lo != 0.0 && q_cnt < downdate_terms_per_q {
			q_pool[q_base + q_cnt] = chol_term_from_scaled(td.lo, td.exp)
			q_cnt++
		}
	}
	solve.q_len[i] = q_cnt
	mut qi := CholDD{}
	if q_cnt >= 1 {
		qi = CholDD{
			hi:  q_pool[q_base].m
			lo:  0.0
			exp: q_pool[q_base].exp
		}
		if q_cnt >= 2 {
			qi = chol_dd_add(qi, CholDD{
				hi:  q_pool[q_base + 1].m
				lo:  0.0
				exp: q_pool[q_base + 1].exp
			})
		}
	}
	solve.q[i] = qi
	if div_inexact && q_cnt > 0 {
		local_err := CholDD{
			hi:  0.5
			lo:  0.0
			exp: q_pool[q_base].exp - 99
		}
		row_err = chol_dd_add(row_err, chol_dd_mul(chol_dd_from_f64(lii), local_err))
	}
	if row_err.hi > 0.0 {
		solve.err_q[i] = chol_dd_div_f64(row_err, lii)
	}
	if has_term && rn == 0 && row_err.hi > 0.0 {
		return true
	}
	// Escalate to exact PsdBigInt triangular solve whenever componentwise uncertainty
	// leaves fewer than 64 bits of relative accuracy on solve.q[i] (which can corrupt downstream
	// Givens rotations even when rho_unc is tiny, e.g. Adv-R3 #5).
	if solve.err_q[i].hi > 0.0 && (solve.q[i].hi == 0.0 || solve.q[i].exp - solve.err_q[i].exp < 64) {
		return true
	}
	return false
}

fn downdate_solve_needs_exact(l_in []f64, n int, v []f64, mut solve DowndateSolve, mut q_pool []CholTerm) bool {
	// Solve L q = v before scaling by alpha so cancellation cannot invert PSD classification.
	mut row_buf := DowndateExpansion{}
	mut row := unsafe { __addr(row_buf) }
	for i := 0; i < n; i++ {
		rn, row_err, has_term := accumulate_downdate_row(l_in, n, v[i], i, solve, q_pool, mut row)
		if rn < 0 || divide_downdate_row(l_in[i * n + i], i, rn, has_term, row_err, row, mut solve, mut q_pool) {
			return true
		}
	}
	return false
}

fn downdate_rotation_needs_exact(l_in []f64, n int, alpha f64, solve &DowndateSolve) bool {
	// Also escalate if sqrt(alpha) * solve.err_q[i] * max|L| could perturb a rotation entry above 2^-64 * min_diag(L).
	sa_chk := chol_dd_sqrt(chol_dd_from_f64(alpha))
	mut max_l_exp := -10000
	mut min_d_exp := 10000
	for i := 0; i < n; i++ {
		d_dd := chol_dd_from_f64(l_in[i * n + i])
		if d_dd.hi > 0.0 && d_dd.exp < min_d_exp {
			min_d_exp = d_dd.exp
		}
		for k := 0; k <= i; k++ {
			e_dd := chol_dd_from_f64(l_in[i * n + k])
			if e_dd.hi != 0.0 && e_dd.exp > max_l_exp {
				max_l_exp = e_dd.exp
			}
		}
	}
	for i := 0; i < n; i++ {
		if solve.err_q[i].hi > 0.0 && sa_chk.exp + solve.err_q[i].exp + max_l_exp >= min_d_exp - 64 {
			return true
		}
	}
	return false
}

fn downdate_rho_uncertainty(n int, alpha f64, solve &DowndateSolve) CholDD {
	// Check whether propagated DD solve error could affect rho classification.
	alpha_dd := chol_dd_from_f64(alpha)
	mut rho_unc := CholDD{}
	for i := 0; i < n; i++ {
		if solve.err_q[i].hi > 0.0 {
			aq := if solve.q[i].hi < 0.0 { chol_dd_neg(solve.q[i]) } else { solve.q[i] }
			// |(q + e)^2 - q^2| <= 2|q|e + e^2
			term_u := chol_dd_add(chol_dd_mul(chol_dd_from_f64(2.0), chol_dd_mul(aq,
				solve.err_q[i])), chol_dd_mul(solve.err_q[i], solve.err_q[i]))
			rho_unc = chol_dd_add(rho_unc, chol_dd_mul(alpha_dd, term_u))
		}
	}
	return rho_unc
}

fn certify_downdate_rho(n int, alpha f64, eps_dd CholDD, solve &DowndateSolve, q_pool []CholTerm) (CholDD, bool) {
	rho_unc := downdate_rho_uncertainty(n, alpha, solve)
	// Compute rho_sq via exact Shewchuk sum of 1.0 - alpha * sum (q_i)^2 (using q_pool terms),
	// escalating cleanly to exact PsdBigInt if compression cannot keep rho_buf within capacity.
	mut rho_buf := DowndateExpansion{}
	mut rho := unsafe { __addr(rho_buf) }
	rho.terms[0] = chol_term_from_scaled(1.0, 0)
	mut rho_n := 1
	for i := 0; i < n; i++ {
		ql := solve.q_len[i]
		if ql == 0 {
			continue
		}
		q_base := i * downdate_terms_per_q
		for a_idx := 0; a_idx < ql; a_idx++ {
			ta := q_pool[q_base + a_idx]
			for b_idx := a_idx; b_idx < ql; b_idx++ {
				tb := q_pool[q_base + b_idx]
				extra_e := ta.exp + tb.exp + if a_idx == b_idx { 0 } else { 1 }
				qq_hi, qq_lo := chol_prod_terms(ta.m, tb.m, extra_e)
				p1_hi, p1_lo := chol_prod_terms(-alpha, qq_hi.m, qq_hi.exp)
				p2_hi, p2_lo := chol_prod_terms(-alpha, qq_lo.m, qq_lo.exp)
				adds := [p1_lo, p1_hi, p2_lo, p2_hi]!
				for t in adds {
					rho_n = rho.add_term(rho_n, t)
					if rho_n < 0 {
						return CholDD{}, true
					}
				}
			}
		}
	}
	if rho_n > 1 {
		rho_n = rho.compress(rho_n)
	}
	mut dd_rho_sq := CholDD{}
	if rho_n >= 1 {
		dd_rho_sq = CholDD{
			hi:  rho.terms[rho_n - 1].m
			lo:  0.0
			exp: rho.terms[rho_n - 1].exp
		}
		if rho_n >= 2 {
			dd_rho_sq = chol_dd_add(dd_rho_sq, CholDD{
				hi:  rho.terms[rho_n - 2].m
				lo:  0.0
				exp: rho.terms[rho_n - 2].exp
			})
		}
	}
	// Compare purely in exponent-separated CholDD domain (no premature f64 narrowing/underflow).
	// Escalate to exact PsdBigInt solve whenever uncertainty band straddles 0 or chol_cancel_eps,
	// or when dd_rho_sq lies within 2^-80 relative of chol_cancel_eps (where truncated expansion
	// terms below 106 bits can decide strict inequality).
	diff_eps := chol_dd_add(dd_rho_sq, chol_dd_neg(eps_dd))
	if dd_rho_sq.hi > 0.0 && (diff_eps.hi == 0.0 || dd_rho_sq.exp - diff_eps.exp >= 80) {
		return dd_rho_sq, true
	} else if rho_unc.hi != 0.0 {
		ten_unc := chol_dd_mul(chol_dd_from_f64(10.0), rho_unc)
		if rho_unc.exp >= -52 || chol_dd_cmp_abs(dd_rho_sq, ten_unc) <= 0
			|| chol_dd_cmp_abs(diff_eps, ten_unc) <= 0 {
			return dd_rho_sq, true
		}
	}
	return dd_rho_sq, false
}

fn solve_downdate_exact(l_in []f64, n int, v []f64, alpha f64, mut solve DowndateSolve) !CholDD {
	ex := cholesky_solve_exact_bi(l_in, n, v, alpha, true)
	if ex.rho_sign < 0 {
		return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate is not positive semi-definite')
	}
	if !ex.rho_gt_eps {
		return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold')
	}
	for i := 0; i < n; i++ {
		solve.q[i] = ex.q_dd[i]
	}
	return ex.rho_dd
}

fn downdate_has_nonzero_q(n int, solve &DowndateSolve) bool {
	for i := 0; i < n; i++ {
		if solve.q[i].hi != 0.0 {
			return true
		}
	}
	return false
}

fn copy_downdate_lower_triangle(l_in []f64, n int, mut l_out []f64) {
	for i := 0; i < n; i++ {
		row := i * n
		for j := 0; j <= i; j++ {
			l_out[row + j] = l_in[row + j]
		}
		for j := i + 1; j < n; j++ {
			l_out[row + j] = 0.0
		}
	}
}

fn validate_downdate_rho(dd_rho_sq CholDD, eps_dd CholDD) ! {
	if dd_rho_sq.hi < 0.0 {
		return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate is not positive semi-definite')
	}
	if dd_rho_sq.hi == 0.0 || chol_dd_add(dd_rho_sq, chol_dd_neg(eps_dd)).hi <= 0.0 {
		return errors.new_literal(err_singular_covariance, .invalid_input, 'Cholesky rank-1 downdate is singular or violates positive-definiteness threshold')
	}
}

struct DowndateRotations {
mut:
	cs         [max_covariance_dim]CholDD
	ss         [max_covariance_dim]CholDD
	first_nz_s int
}

fn build_downdate_rotations(n int, alpha f64, dd_rho_sq CholDD, solve &DowndateSolve, mut rotations DowndateRotations) {
	// Build exact backward orthogonal Givens rotations in 106-bit CholDD from sqrt(dd_rho_sq) and p = sqrt(alpha)*q.
	sa_dd := chol_dd_sqrt(chol_dd_from_f64(alpha))
	mut alpha_cur := chol_dd_sqrt(dd_rho_sq)
	rotations.first_nz_s = n
	for k := n - 1; k >= 0; k-- {
		pk_dd := chol_dd_mul(sa_dd, solve.q[k])
		if pk_dd.hi == 0.0 {
			rotations.cs[k] = chol_dd_from_f64(1.0)
			continue
		}
		scale_dd := chol_dd_sqrt(chol_dd_add(chol_dd_mul(alpha_cur, alpha_cur), chol_dd_mul(pk_dd,
			pk_dd)))
		rotations.cs[k] = chol_dd_div(alpha_cur, scale_dd)
		rotations.ss[k] = chol_dd_div(pk_dd, scale_dd)
		rotations.first_nz_s = k
		alpha_cur = scale_dd
	}
}

fn apply_downdate_rotations(l_in []f64, n int, alpha f64, v []f64, dd_rho_sq CholDD, rho_certified_gt_eps bool, rotations &DowndateRotations, mut l_out []f64) ! {
	for i := 0; i < n; i++ {
		mut ti_dd := CholDD{}
		mut max_abs := 0.0
		row_off := i * n
		// Exact structural-zero theorem for LINPACK dchdd: if v[i] == 0 and L[i, 0..j0-1] == 0,
		// then P'[i, 0..j0-1] == 0 identically, so L'[i, 0..j0-1] == 0 and ti vanishes after k == j0.
		mut k_stop := 0
		if v[i] == 0.0 {
			for k_stop < i && l_in[row_off + k_stop] == 0.0 {
				l_out[row_off + k_stop] = 0.0
				k_stop++
			}
		}
		ti_stop := if k_stop > rotations.first_nz_s { k_stop } else { rotations.first_nz_s }
		for k := i; k >= k_stop; k-- {
			lik_dd := chol_dd_from_f64(l_in[row_off + k])
			ck := rotations.cs[k]
			sk := rotations.ss[k]
			if sk.hi == 0.0 {
				norm_lik := if l_in[row_off + k] == 0.0 { 0.0 } else { l_in[row_off + k] }
				l_out[row_off + k] = norm_lik
				al := if norm_lik < 0.0 { -norm_lik } else { norm_lik }
				if al > max_abs {
					max_abs = al
				}
				continue
			}
			p1 := chol_dd_mul(ck, lik_dd)
			p2 := chol_dd_mul(sk, ti_dd)
			new_lik_dd := chol_dd_add(p1, chol_dd_neg(p2))
			q1 := chol_dd_mul(sk, lik_dd)
			q2 := chol_dd_mul(ck, ti_dd)
			next_ti_dd := chol_dd_add(q1, q2)
			if p1.hi != 0.0 && p2.hi != 0.0 {
				mp := if p1.exp >= p2.exp { p1.exp } else { p2.exp }
				if new_lik_dd.hi == 0.0 || mp - new_lik_dd.exp >= 80 {
					return cholesky_rank1_exact_bi(l_in, n, alpha, v, true, mut l_out)
				}
			}
			if k > ti_stop && q1.hi != 0.0 && q2.hi != 0.0 {
				mq := if q1.exp >= q2.exp { q1.exp } else { q2.exp }
				if next_ti_dd.hi == 0.0 || mq - next_ti_dd.exp >= 80 {
					return cholesky_rank1_exact_bi(l_in, n, alpha, v, true, mut l_out)
				}
			}
			ti_dd = next_ti_dd
			new_lik := chol_dd_to_f64_exact(new_lik_dd)
			if !math.is_finite(new_lik) || !math.is_finite(chol_dd_to_f64(ti_dd)) {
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
		if row_near_cancel_eps(l_out, row_off, i, l_out[row_off + i], max_abs) {
			return cholesky_downdate_fallback(l_in, n, alpha, v, dd_rho_sq, rho_certified_gt_eps, mut
				l_out)
		}
	}
}

fn compute_rank1_downdate_dd(l_in []f64, n int, alpha f64, v []f64, mut l_out []f64) ! {
	mut q_pool := []CholTerm{len: n * downdate_terms_per_q, cap: n * downdate_terms_per_q}
	defer {
		unsafe { q_pool.free() }
	}
	// The helpers do not retain these stack borrows. Prevent V from heap-promoting
	// fixed-array scratch when its address is taken under -gc none.
	mut solve_scratch := DowndateSolve{}
	mut solve := unsafe { __addr(solve_scratch) }
	mut needs_exact_bi := downdate_solve_needs_exact(l_in, n, v, mut solve, mut q_pool)
	if !needs_exact_bi {
		needs_exact_bi = downdate_rotation_needs_exact(l_in, n, alpha, solve)
	}
	eps_dd := chol_dd_from_f64(chol_cancel_eps)
	mut dd_rho_sq := CholDD{}
	if !needs_exact_bi {
		dd_rho_sq, needs_exact_bi = certify_downdate_rho(n, alpha, eps_dd, solve, q_pool)
	}
	if needs_exact_bi {
		dd_rho_sq = solve_downdate_exact(l_in, n, v, alpha, mut solve)!
	} else {
		if !downdate_has_nonzero_q(n, solve) {
			copy_downdate_lower_triangle(l_in, n, mut l_out)
			return
		}
		validate_downdate_rho(dd_rho_sq, eps_dd)!
	}

	mut rotation_scratch := DowndateRotations{}
	mut rotations := unsafe { __addr(rotation_scratch) }
	build_downdate_rotations(n, alpha, dd_rho_sq, solve, mut rotations)
	apply_downdate_rotations(l_in, n, alpha, v, dd_rho_sq, needs_exact_bi, rotations, mut l_out)!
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
	mut all_v_zero := true
	for i := 0; i < n; i++ {
		if v[i] != 0.0 {
			all_v_zero = false
		}
		if !math.is_finite(sa * v[i]) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow scaling rank-1 downdate vector')
		}
	}
	if all_v_zero {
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
	// Fast O(d^2) forward solve L q = v with rigorous Higham componentwise forward error bound
	// err_q[i] = (eps * row_mag + sum_{k<i} |L[i,k]| * err_q[k]) / L[i,i].
	// Any underflow/subnormal, amplified error, or near-boundary rho_sq automatically routes
	// to the multi-term Shewchuk / exact PsdBigInt solver.
	mut q := [max_covariance_dim]f64{}
	mut err_q := [max_covariance_dim]f64{}
	mut cs := [max_covariance_dim]f64{}
	mut ss := [max_covariance_dim]f64{}
	mut max_q := 0.0
	mut needs_dd := false
	eps_f64 := math.ldexp(1.0, -51)
	for i := 0; i < n; i++ {
		vi := v[i]
		mut s_hi := vi
		mut s_lo := 0.0
		mut row_mag := if vi < 0.0 { -vi } else { vi }
		mut row_err := 0.0
		row_off := i * n
		lii := l_in[row_off + i]
		for k := 0; k < i; k++ {
			lik := l_in[row_off + k]
			alik := if lik < 0.0 { -lik } else { lik }
			if err_q[k] > 0.0 && alik > 0.0 {
				row_err += alik * err_q[k]
			}
			if lik == 0.0 || q[k] == 0.0 {
				continue
			}
			prod := lik * q[k]
			if !math.is_finite(prod) || math.abs(prod) < 1e-290 {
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
		if !math.is_finite(rem) || !math.is_finite(row_mag) || !math.is_finite(row_err) {
			needs_dd = true
			break
		}
		// Escalate whenever cancellation in L*q = v could mask a small nonzero rotation
		// (e.g. rem == 0 from subtracting rounded non-dyadic terms such as binary64(1/3)).
		if (rem == 0.0 && (row_mag > 0.0 || row_err > 0.0))
			|| (row_mag > 0.0 && math.abs(rem) < 1e-6 * row_mag) {
			needs_dd = true
			break
		}
		qi := rem / lii
		if !math.is_finite(qi) || (rem != 0.0 && math.abs(qi) < 1e-290) {
			needs_dd = true
			break
		}
		eq_i := (f64(i + 3) * eps_f64 * row_mag + row_err) / lii
		if !math.is_finite(eq_i) {
			needs_dd = true
			break
		}
		q[i] = qi
		err_q[i] = eq_i
		aq := if qi < 0.0 { -qi } else { qi }
		if aq > max_q {
			max_q = aq
		}
	}
	if needs_dd || max_q == 0.0 {
		return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
	}
	mut max_l_abs := 0.0
	mut min_l_diag := math.inf(1)
	for i := 0; i < n; i++ {
		d := l_in[i * n + i]
		if d < min_l_diag {
			min_l_diag = d
		}
		row_off := i * n
		for k := 0; k <= i; k++ {
			a := math.abs(l_in[row_off + k])
			if a > max_l_abs {
				max_l_abs = a
			}
		}
	}
	// Overflow/underflow-safe ||p||_2 = sqrt(alpha) * ||q||_2 plus rigorous Higham ||err_p||_2 bound.
	mut p := [max_covariance_dim]f64{}
	mut max_p := 0.0
	mut err_p_sum := 0.0
	for i := 0; i < n; i++ {
		pi := sa * q[i]
		ep := sa * err_q[i]
		if !math.is_finite(pi) || !math.is_finite(ep) || (q[i] != 0.0 && math.abs(pi) < 1e-290) {
			return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
		}
		err_p_sum += ep
		p[i] = pi
		ap := if pi < 0.0 { -pi } else { pi }
		if ap > max_p {
			max_p = ap
		}
	}
	if max_p == 0.0 || !math.is_finite(err_p_sum) {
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
	if !math.is_finite(norm_p) {
		return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
	}
	if norm_p - err_p_sum > 1.0 + 1e-3 {
		// Rigorous Higham lower bound certifies true ||p||_2 > 1 -> strictly non-PSD.
		return errors.new_literal(err_not_psd, .invalid_input, 'Cholesky rank-1 downdate is not positive semi-definite')
	}
	if err_p_sum > 1e-9 * math.max(1.0, norm_p) || norm_p + err_p_sum >= 1.0 - 5e-4
		|| err_p_sum * max_l_abs > 1e-12 * min_l_diag {
		return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
	}
	rho_sq := (1.0 - norm_p) * (1.0 + norm_p)
	if rho_sq <= 1e-3 {
		return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
	}
	// Backward orthogonal Givens rotations reducing [rho, p^T]^T -> [1, 0, ..., 0]^T.
	mut alpha_cur := math.sqrt(rho_sq)
	mut first_nz_s := n
	for k := n - 1; k >= 0; k-- {
		scale := chol_safe_hypot(alpha_cur, p[k])
		cs[k] = alpha_cur / scale
		ss[k] = p[k] / scale
		if ss[k] != 0.0 {
			first_nz_s = k
		}
		if math.abs(cs[k]) < 1e-290 || (p[k] != 0.0 && math.abs(ss[k]) < 1e-290) {
			return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
		}
		alpha_cur = scale
	}
	// Row-major cache-contiguous application with cancellation guard and per-row chol_cancel_eps verification.
	for i := 0; i < n; i++ {
		mut ti := 0.0
		mut max_abs := 0.0
		row_off := i * n
		mut k_stop := 0
		if v[i] == 0.0 {
			for k_stop < i && l_in[row_off + k_stop] == 0.0 {
				l_out[row_off + k_stop] = 0.0
				k_stop++
			}
		}
		ti_stop := if k_stop > first_nz_s { k_stop } else { first_nz_s }
		for k := i; k >= k_stop; k-- {
			lik := l_in[row_off + k]
			ck := cs[k]
			sk := ss[k]
			if sk == 0.0 {
				norm_lik := if lik == 0.0 { 0.0 } else { lik }
				l_out[row_off + k] = norm_lik
				al := if norm_lik < 0.0 { -norm_lik } else { norm_lik }
				if al > max_abs {
					max_abs = al
				}
				continue
			}
			new_lik := ck * lik - sk * ti
			new_ti := sk * lik + ck * ti
			if !math.is_finite(new_lik) || !math.is_finite(new_ti) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky rank-1 downdate')
			}
			lik_scale := math.abs(ck * lik) + math.abs(sk * ti)
			ti_scale := math.abs(sk * lik) + math.abs(ck * ti)
			if (new_lik == 0.0 && (lik != 0.0 || ti != 0.0))
				|| (lik_scale > 0.0 && math.abs(new_lik) < 1e-6 * lik_scale)
				|| (new_lik != 0.0 && math.abs(new_lik) < 1e-290)
				|| (k > ti_stop && ((new_ti == 0.0 && (lik != 0.0 || ti != 0.0))
					|| (ti_scale > 0.0 && math.abs(new_ti) < 1e-6 * ti_scale)
					|| (new_ti != 0.0 && math.abs(new_ti) < 1e-290))) {
				return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
			}
			ti = new_ti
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
		if row_near_cancel_eps(l_out, row_off, i, l_out[row_off + i], max_abs) {
			return compute_rank1_downdate_dd(l_in, n, alpha, v, mut l_out)
		}
	}
}

fn chol_vec_all_zero(v []f64) bool {
	for x in v {
		if x != 0.0 {
			return false
		}
	}
	return true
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
	mut ep := ExactPbiMat{}
	if factor.exact_p_bi.len == n * n {
		if alpha == 0.0 || chol_vec_all_zero(v) {
			for i := 0; i < factor.data.len; i++ {
				l_out[i] = factor.data[i]
			}
			ep = exact_pbi_clone(factor.exact_p_bi, factor.exact_p_exp)
		} else {
			ep = cholesky_rank1_from_pbi_exact(factor.exact_p_bi, factor.exact_p_exp,
				n, alpha, v, false, mut l_out)!
		}
	} else {
		compute_rank1_update(factor.data, n, alpha, v, mut l_out)!
	}
	ok = true
	return CholeskyFactor{
		n:           n
		valid:       true
		data:        l_out
		exact_p_bi:  ep.bi
		exact_p_exp: ep.exp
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
	mut ep := ExactPbiMat{}
	if factor.exact_p_bi.len == n * n {
		if alpha == 0.0 || chol_vec_all_zero(v) {
			for i := 0; i < factor.data.len; i++ {
				l_out[i] = factor.data[i]
			}
			ep = exact_pbi_clone(factor.exact_p_bi, factor.exact_p_exp)
		} else {
			ep = cholesky_rank1_from_pbi_exact(factor.exact_p_bi, factor.exact_p_exp,
				n, alpha, v, true, mut l_out)!
		}
	} else {
		compute_rank1_downdate(factor.data, n, alpha, v, mut l_out)!
	}
	ok = true
	return CholeskyFactor{
		n:           n
		valid:       true
		data:        l_out
		exact_p_bi:  ep.bi
		exact_p_exp: ep.exp
	}
}

// rank1_update_in_place updates f to L' with L' * L'^T = L * L^T + alpha * v * v^T in O(d^2) time.
// Error-atomic: computes into scratch first; any failure leaves f bit-for-bit untouched.
pub fn (mut f CholeskyFactor) rank1_update_in_place(alpha f64, v []f64) ! {
	validate_rank1_inputs(f, alpha, v)!
	if alpha == 0.0 || chol_vec_all_zero(v) {
		return
	}
	n := f.n
	mut scratch := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { scratch.free() }
	}
	if f.exact_p_bi.len == n * n {
		new_ep := cholesky_rank1_from_pbi_exact(f.exact_p_bi, f.exact_p_exp, n, alpha,
			v, false, mut scratch)!
		for i := 0; i < f.data.len; i++ {
			f.data[i] = scratch[i]
		}
		exact_pbi_free_slices(mut f.exact_p_bi, mut f.exact_p_exp)
		f.exact_p_bi = new_ep.bi
		f.exact_p_exp = new_ep.exp
		return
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
	if alpha == 0.0 || chol_vec_all_zero(v) {
		return
	}
	n := f.n
	mut scratch := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { scratch.free() }
	}
	if f.exact_p_bi.len == n * n {
		new_ep := cholesky_rank1_from_pbi_exact(f.exact_p_bi, f.exact_p_exp, n, alpha,
			v, true, mut scratch)!
		for i := 0; i < f.data.len; i++ {
			f.data[i] = scratch[i]
		}
		exact_pbi_free_slices(mut f.exact_p_bi, mut f.exact_p_exp)
		f.exact_p_bi = new_ep.bi
		f.exact_p_exp = new_ep.exp
		return
	}
	compute_rank1_downdate(f.data, n, alpha, v, mut scratch)!
	for i := 0; i < f.data.len; i++ {
		f.data[i] = scratch[i]
	}
}

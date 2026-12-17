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

// Exact 4-term Shewchuk product a * b * c (up to 159 bits, 0 rounding error) reduced to
// normalized 106-bit CholDD + exact sticky sign for true single-rounded binary64 conversion.
fn mul3_exact_terms(a f64, b f64, c f64) (CholDD, int) {
	if a == 0.0 || b == 0.0 || c == 0.0 {
		return CholDD{}, 0
	}
	bc_hi, bc_lo := chol_prod_terms(b, c, 0)
	t1_hi, t1_lo := chol_prod_terms(a, bc_hi.m, bc_hi.exp)
	t2_hi, t2_lo := chol_prod_terms(a, bc_lo.m, bc_lo.exp)
	adds := [t1_lo, t1_hi, t2_lo, t2_hi]!
	mut buf := [8]CholTerm{}
	mut n := 0
	for t in adds {
		if t.m == 0.0 {
			continue
		}
		mut cur := t
		mut out := 0
		for i := 0; i < n; i++ {
			hi, lo := chol_term_two_sum(cur, buf[i])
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
		n = out
	}
	if n > 1 {
		mut cq := buf[n - 1]
		mut bottom := n - 1
		for i := n - 2; i >= 0; i-- {
			hi, lo := chol_term_two_sum(cq, buf[i])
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
		for i := bottom + 1; i < n; i++ {
			hi, lo := chol_term_two_sum(buf[i], cq)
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
		n = top
	}
	if n == 0 {
		return CholDD{}, 0
	}
	mut dd := CholDD{
		hi:  buf[n - 1].m
		lo:  0.0
		exp: buf[n - 1].exp
	}
	if n >= 2 {
		dd = chol_dd_add(dd, CholDD{
			hi:  buf[n - 2].m
			lo:  0.0
			exp: buf[n - 2].exp
		})
	}
	tail_sgn := if n >= 3 {
		if buf[n - 3].m > 0.0 { 1 } else { -1 }
	} else {
		0
	}
	return dd, tail_sgn
}

fn mul3_scaled(a f64, b f64, c f64) f64 {
	if a == 0.0 || b == 0.0 || c == 0.0 {
		return 0.0
	}
	dd, tail_sgn := mul3_exact_terms(a, b, c)
	mut r := chol_dd_to_f64_exact(dd)
	if !math.is_finite(r) || tail_sgn == 0 || r == 0.0 {
		return r
	}
	// If dd fell on an exact halfway tie (|dd - r| == 0.5*ULP(r)), break tie using tail_sgn.
	r_dd := chol_dd_from_f64(r)
	rem := chol_dd_add(dd, chol_dd_neg(r_dd))
	if rem.hi != 0.0 {
		nxt := math.nextafter(r, if rem.hi > 0.0 { math.inf(1) } else { math.inf(-1) })
		if math.is_finite(nxt) {
			half := chol_dd_mul(chol_dd_add(chol_dd_from_f64(nxt), chol_dd_neg(r_dd)),
				chol_dd_from_f64(0.5))
			cmp := chol_dd_add(rem, chol_dd_neg(half))
			if cmp.hi == 0.0 && ((rem.hi > 0.0 && tail_sgn > 0) || (rem.hi < 0.0 && tail_sgn < 0)) {
				r = nxt
			}
		}
	}
	return r
}

fn mul3_scaled_up(a f64, b f64, c f64) f64 {
	if a == 0.0 || b == 0.0 || c == 0.0 {
		return 0.0
	}
	dd, tail_sgn := mul3_exact_terms(a, b, c)
	r := chol_dd_to_f64_exact(dd)
	if !math.is_finite(r) {
		return r
	}
	if r == 0.0 {
		return if dd.hi > 0.0 { math.nextafter(0.0, math.inf(1)) } else { 0.0 }
	}
	rem := chol_dd_add(dd, chol_dd_neg(chol_dd_from_f64(r)))
	if rem.hi > 0.0 || (rem.hi == 0.0 && tail_sgn > 0) {
		return math.nextafter(r, math.inf(1))
	}
	return r
}

fn two_sum_ordered(a f64, b f64) (f64, f64) {
	s := a + b
	if !math.is_finite(s) {
		return s, 0.0
	}
	if math.abs(a) >= math.abs(b) {
		return s, b - (s - a)
	}
	return s, a - (s - b)
}

fn add_down(a f64, b f64) f64 {
	s, err := two_sum_ordered(a, b)
	if !math.is_finite(s) {
		return s
	}
	return if err < 0.0 { math.nextafter(s, math.inf(-1)) } else { s }
}

fn add_up(a f64, b f64) f64 {
	s, err := two_sum_ordered(a, b)
	if !math.is_finite(s) {
		return s
	}
	return if err > 0.0 { math.nextafter(s, math.inf(1)) } else { s }
}

fn sub_down(a f64, b f64) f64 {
	return add_down(a, -b)
}

fn sub_up(a f64, b f64) f64 {
	return add_up(a, -b)
}

fn mul_err_sign(a f64, b f64, p f64) int {
	if a == 0.0 || b == 0.0 {
		return 0
	}
	if p == 0.0 {
		same_sign := (a > 0.0) == (b > 0.0)
		return if same_sign { 1 } else { -1 }
	}
	if math.abs(p) >= 1e-290 {
		err := math.fma(a, b, -p)
		if err < 0.0 {
			return -1
		}
		if err > 0.0 {
			return 1
		}
		return 0
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	mp, ep := math.frexp(p)
	p_scaled := math.ldexp(mp, ep - (ea + eb))
	err := math.fma(ma, mb, -p_scaled)
	if err < 0.0 {
		return -1
	}
	if err > 0.0 {
		return 1
	}
	return 0
}

fn mul_down(a f64, b f64) f64 {
	p := a * b
	if !math.is_finite(p) {
		return p
	}
	if mul_err_sign(a, b, p) < 0 {
		return math.nextafter(if p == 0.0 { 0.0 } else { p }, math.inf(-1))
	}
	return p
}

fn mul_up(a f64, b f64) f64 {
	p := a * b
	if !math.is_finite(p) {
		return p
	}
	if mul_err_sign(a, b, p) > 0 {
		return math.nextafter(if p == 0.0 { 0.0 } else { p }, math.inf(1))
	}
	return p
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
	n       int
	valid   bool
	psd_tol f64
mut:
	data []f64
}

struct PsdBigInt {
mut:
	neg   bool
	limbs []u32
}

fn (mut b PsdBigInt) destroy() {
	if b.limbs.cap > 0 {
		unsafe { b.limbs.free() }
	}
	b = PsdBigInt{}
}

fn (b PsdBigInt) clone() PsdBigInt {
	if b.limbs.len == 0 {
		return PsdBigInt{}
	}
	mut cp := []u32{len: b.limbs.len, cap: b.limbs.len}
	for i := 0; i < b.limbs.len; i++ {
		cp[i] = b.limbs[i]
	}
	return PsdBigInt{
		neg:   b.neg
		limbs: cp
	}
}

fn psd_bi_from_u64(v u64, neg bool) PsdBigInt {
	if v == 0 {
		return PsdBigInt{}
	}
	lo := u32(v & u64(0xffffffff))
	hi := u32(v >> 32)
	if hi != 0 {
		mut l := []u32{len: 2, cap: 2}
		l[0] = lo
		l[1] = hi
		return PsdBigInt{
			neg:   neg
			limbs: l
		}
	}
	mut l := []u32{len: 1, cap: 1}
	l[0] = lo
	return PsdBigInt{
		neg:   neg
		limbs: l
	}
}

fn psd_bi_trim(mut limbs []u32) {
	mut n := limbs.len
	for n > 0 && limbs[n - 1] == 0 {
		n--
	}
	limbs.trim(n)
}

fn psd_bi_cmp_abs(a []u32, b []u32) int {
	if a.len != b.len {
		return if a.len > b.len { 1 } else { -1 }
	}
	for i := a.len - 1; i >= 0; i-- {
		if a[i] != b[i] {
			return if a[i] > b[i] { 1 } else { -1 }
		}
	}
	return 0
}

fn psd_bi_cmp(a PsdBigInt, b PsdBigInt) int {
	if a.limbs.len == 0 && b.limbs.len == 0 {
		return 0
	}
	if a.limbs.len == 0 {
		return if b.neg { 1 } else { -1 }
	}
	if b.limbs.len == 0 {
		return if a.neg { -1 } else { 1 }
	}
	if a.neg != b.neg {
		return if a.neg { -1 } else { 1 }
	}
	c := psd_bi_cmp_abs(a.limbs, b.limbs)
	return if a.neg { -c } else { c }
}

fn psd_bi_add_abs(a []u32, b []u32) []u32 {
	n := if a.len >= b.len { a.len } else { b.len }
	mut out := []u32{len: n + 1, cap: n + 1}
	mut carry := u64(0)
	for i := 0; i < n; i++ {
		av := if i < a.len { u64(a[i]) } else { u64(0) }
		bv := if i < b.len { u64(b[i]) } else { u64(0) }
		s := carry + av + bv
		out[i] = u32(s & u64(0xffffffff))
		carry = s >> 32
	}
	out[n] = u32(carry)
	psd_bi_trim(mut out)
	return out
}

fn psd_bi_sub_abs(a []u32, b []u32) []u32 {
	// Precondition: |a| >= |b|.
	mut out := []u32{len: a.len, cap: a.len}
	mut borrow := u64(0)
	for i := 0; i < a.len; i++ {
		av := u64(a[i])
		bv := if i < b.len { u64(b[i]) } else { u64(0) }
		need := bv + borrow
		if av < need {
			out[i] = u32(((u64(1) << 32) + av) - need)
			borrow = 1
		} else {
			out[i] = u32(av - need)
			borrow = 0
		}
	}
	psd_bi_trim(mut out)
	return out
}

fn psd_bi_add(a PsdBigInt, b PsdBigInt) PsdBigInt {
	if a.limbs.len == 0 {
		return b.clone()
	}
	if b.limbs.len == 0 {
		return a.clone()
	}
	if a.neg == b.neg {
		mut l := psd_bi_add_abs(a.limbs, b.limbs)
		if l.len == 0 {
			unsafe { l.free() }
			return PsdBigInt{}
		}
		return PsdBigInt{
			neg:   a.neg
			limbs: l
		}
	}
	c := psd_bi_cmp_abs(a.limbs, b.limbs)
	if c == 0 {
		return PsdBigInt{}
	}
	if c > 0 {
		mut l := psd_bi_sub_abs(a.limbs, b.limbs)
		if l.len == 0 {
			unsafe { l.free() }
			return PsdBigInt{}
		}
		return PsdBigInt{
			neg:   a.neg
			limbs: l
		}
	}
	mut l := psd_bi_sub_abs(b.limbs, a.limbs)
	if l.len == 0 {
		unsafe { l.free() }
		return PsdBigInt{}
	}
	return PsdBigInt{
		neg:   b.neg
		limbs: l
	}
}

fn psd_bi_strip_tz(mut b PsdBigInt) int {
	if b.limbs.len == 0 {
		return 0
	}
	mut z_words := 0
	for z_words < b.limbs.len && b.limbs[z_words] == 0 {
		z_words++
	}
	if z_words == b.limbs.len {
		b.destroy()
		return 0
	}
	mut w0 := b.limbs[z_words]
	mut z_bits := 0
	for (w0 & u32(1)) == 0 {
		w0 >>= 1
		z_bits++
	}
	total := z_words * 32 + z_bits
	if total == 0 {
		return 0
	}
	new_len := b.limbs.len - z_words
	mut out := []u32{len: new_len, cap: new_len}
	if z_bits == 0 {
		for i := 0; i < new_len; i++ {
			out[i] = b.limbs[i + z_words]
		}
	} else {
		lshift := u32(32 - z_bits)
		rshift := u32(z_bits)
		for i := 0; i < new_len; i++ {
			lo := b.limbs[i + z_words] >> rshift
			hi := if i + z_words + 1 < b.limbs.len {
				b.limbs[i + z_words + 1] << lshift
			} else {
				u32(0)
			}
			out[i] = lo | hi
		}
	}
	psd_bi_trim(mut out)
	neg := b.neg
	b.destroy()
	if out.len == 0 {
		unsafe { out.free() }
		return total
	}
	b = PsdBigInt{
		neg:   neg
		limbs: out
	}
	return total
}

// Convert PsdBigInt * 2^exp to normalized 106-bit CholDD (extracting top 128 bits).
fn psd_bi_to_chol_dd(b PsdBigInt, exp int) CholDD {
	if b.limbs.len == 0 {
		return CholDD{}
	}
	n := b.limbs.len
	sign := if b.neg { -1.0 } else { 1.0 }
	mut res := CholDD{}
	start := if n > 5 { n - 5 } else { 0 }
	for i := n - 1; i >= start; i-- {
		v := f64(b.limbs[i])
		if v != 0.0 {
			m, e := math.frexp(v)
			term := CholDD{
				hi:  sign * m
				lo:  0.0
				exp: exp + i * 32 + e
			}
			res = chol_dd_add(res, term)
		}
	}
	return res
}

fn psd_bi_sub(a PsdBigInt, b PsdBigInt) PsdBigInt {
	if b.limbs.len == 0 {
		return a.clone()
	}
	b_neg := !b.neg
	if a.limbs.len == 0 {
		mut cp := b.clone()
		cp.neg = b_neg
		return cp
	}
	if a.neg == b_neg {
		mut l := psd_bi_add_abs(a.limbs, b.limbs)
		if l.len == 0 {
			unsafe { l.free() }
			return PsdBigInt{}
		}
		return PsdBigInt{
			neg:   a.neg
			limbs: l
		}
	}
	c := psd_bi_cmp_abs(a.limbs, b.limbs)
	if c == 0 {
		return PsdBigInt{}
	}
	if c > 0 {
		mut l := psd_bi_sub_abs(a.limbs, b.limbs)
		if l.len == 0 {
			unsafe { l.free() }
			return PsdBigInt{}
		}
		return PsdBigInt{
			neg:   a.neg
			limbs: l
		}
	}
	mut l := psd_bi_sub_abs(b.limbs, a.limbs)
	if l.len == 0 {
		unsafe { l.free() }
		return PsdBigInt{}
	}
	return PsdBigInt{
		neg:   b_neg
		limbs: l
	}
}

fn psd_bi_mul(a PsdBigInt, b PsdBigInt) PsdBigInt {
	if a.limbs.len == 0 || b.limbs.len == 0 {
		return PsdBigInt{}
	}
	n := a.limbs.len
	m := b.limbs.len
	mut out := []u32{len: n + m, cap: n + m}
	for i := 0; i < n; i++ {
		av := u64(a.limbs[i])
		mut carry := u64(0)
		for j := 0; j < m; j++ {
			cur := u64(out[i + j]) + av * u64(b.limbs[j]) + carry
			out[i + j] = u32(cur & u64(0xffffffff))
			carry = cur >> 32
		}
		out[i + m] = u32(u64(out[i + m]) + carry)
	}
	psd_bi_trim(mut out)
	if out.len == 0 {
		unsafe { out.free() }
		return PsdBigInt{}
	}
	return PsdBigInt{
		neg:   a.neg != b.neg
		limbs: out
	}
}

fn psd_bi_shl_limbs(src []u32, bits int) []u32 {
	if src.len == 0 {
		return []u32{}
	}
	if bits <= 0 {
		mut cp := []u32{len: src.len, cap: src.len}
		for i := 0; i < src.len; i++ {
			cp[i] = src[i]
		}
		return cp
	}
	ws := bits / 32
	bs := u32(bits % 32)
	out_len := src.len + ws + if bs > 0 { 1 } else { 0 }
	mut out := []u32{len: out_len, cap: out_len}
	if bs == 0 {
		for i := 0; i < src.len; i++ {
			out[i + ws] = src[i]
		}
	} else {
		mut carry := u64(0)
		rshift := u32(32) - bs
		for i := 0; i < src.len; i++ {
			v := u64(src[i])
			out[i + ws] = u32(((v << bs) & u64(0xffffffff)) | carry)
			carry = v >> rshift
		}
		out[src.len + ws] = u32(carry)
	}
	psd_bi_trim(mut out)
	return out
}

fn psd_bi_div_exact(a PsdBigInt, b PsdBigInt) PsdBigInt {
	// Precondition: b != 0 and |a| is an exact multiple of |b| (guaranteed by Bareiss's theorem).
	if a.limbs.len == 0 {
		return PsdBigInt{}
	}
	neg := a.neg != b.neg
	n := b.limbs.len
	if n == 1 {
		d := u64(b.limbs[0])
		mut q := []u32{len: a.limbs.len, cap: a.limbs.len}
		mut rem := u64(0)
		for i := a.limbs.len - 1; i >= 0; i-- {
			cur := (rem << 32) | u64(a.limbs[i])
			q[i] = u32(cur / d)
			rem = cur % d
		}
		psd_bi_trim(mut q)
		if q.len == 0 {
			unsafe { q.free() }
			return PsdBigInt{}
		}
		return PsdBigInt{
			neg:   neg
			limbs: q
		}
	}
	m := a.limbs.len - n
	if m < 0 {
		return PsdBigInt{}
	}
	mut top := b.limbs[n - 1]
	mut shift := 0
	for (top & u32(0x80000000)) == 0 {
		top <<= 1
		shift++
	}
	mut vn := psd_bi_shl_limbs(b.limbs, shift)
	defer {
		if vn.cap > 0 {
			unsafe { vn.free() }
		}
	}
	mut un_raw := psd_bi_shl_limbs(a.limbs, shift)
	mut un := []u32{len: m + n + 1, cap: m + n + 1}
	defer {
		unsafe { un.free() }
	}
	for i := 0; i < un_raw.len && i < un.len; i++ {
		un[i] = un_raw[i]
	}
	if un_raw.cap > 0 {
		unsafe { un_raw.free() }
	}
	mut q := []u32{len: m + 1, cap: m + 1}
	vn_hi := u64(vn[n - 1])
	vn_lo := u64(vn[n - 2])
	base := u64(1) << 32
	for j := m; j >= 0; j-- {
		num := (u64(un[j + n]) << 32) | u64(un[j + n - 1])
		mut qhat := num / vn_hi
		mut rhat := num % vn_hi
		if qhat >= base {
			qhat = base - 1
			rhat = num - qhat * vn_hi
		}
		for rhat < base && qhat * vn_lo > ((rhat << 32) | u64(un[j + n - 2])) {
			qhat--
			rhat += vn_hi
		}
		mut borrow := u64(0)
		mut carry := u64(0)
		for i := 0; i < n; i++ {
			p := qhat * u64(vn[i]) + carry
			carry = p >> 32
			p_lo := p & u64(0xffffffff)
			need := p_lo + borrow
			uv := u64(un[j + i])
			if uv < need {
				un[j + i] = u32((base + uv) - need)
				borrow = 1
			} else {
				un[j + i] = u32(uv - need)
				borrow = 0
			}
		}
		top_need := carry + borrow
		top_uv := u64(un[j + n])
		if top_uv < top_need {
			qhat--
			un[j + n] = u32((base + top_uv) - top_need)
			mut c2 := u64(0)
			for i := 0; i < n; i++ {
				s := u64(un[j + i]) + u64(vn[i]) + c2
				un[j + i] = u32(s & u64(0xffffffff))
				c2 = s >> 32
			}
			un[j + n] = u32((u64(un[j + n]) + c2) & u64(0xffffffff))
		} else {
			un[j + n] = u32(top_uv - top_need)
		}
		q[j] = u32(qhat)
	}
	psd_bi_trim(mut q)
	if q.len == 0 {
		unsafe { q.free() }
		return PsdBigInt{}
	}
	return PsdBigInt{
		neg:   neg
		limbs: q
	}
}

@[inline]
fn f64_exact_dyadic(x f64) (bool, u64, int) {
	if x == 0.0 {
		return false, u64(0), 0
	}
	bits := math.f64_bits(x)
	neg := (bits >> 63) != 0
	raw_exp := int((bits >> 52) & u64(0x7ff))
	frac := bits & ((u64(1) << 52) - 1)
	mut mant := u64(0)
	mut exp := 0
	if raw_exp == 0 {
		mant = frac
		exp = -1074
	} else {
		mant = (u64(1) << 52) | frac
		exp = raw_exp - 1075
	}
	for mant != 0 && (mant & u64(1)) == 0 {
		mant >>= 1
		exp++
	}
	return neg, mant, exp
}

// Certified 53-bit Rump PD test on congruence-scaled B = D*A*D (B[i,i] in [0.5, 2.0)).
// Shifts diagonal by gamma = 2^-36 and verifies ||(B - gamma*I) - L*L^T||_1 < 0.25*gamma.
// Since rounding error of B (<= 2^-1022) plus L*L^T evaluation error (<= n^2 * 2^-51 <= 2^-39)
// is strictly below 0.25*gamma, passing this check mathematically proves A is strictly PD.
fn rump_certify_pd_f64(data []f64, dim int) bool {
	mut s_shift := [max_covariance_dim]int{}
	for i := 0; i < dim; i++ {
		d := data[i * dim + i]
		if d <= 0.0 {
			return false
		}
		_, e := math.frexp(d)
		half_e := if e >= 0 { e / 2 } else { (e - 1) / 2 }
		s_shift[i] = -half_e
	}
	mut b := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { b.free() }
	}
	for i := 0; i < dim; i++ {
		si := s_shift[i]
		for j := i; j < dim; j++ {
			v := math.ldexp(data[i * dim + j], si + s_shift[j])
			if !math.is_finite(v) {
				return false
			}
			b[i * dim + j] = v
			b[j * dim + i] = v
		}
	}
	gamma := math.ldexp(1.0, -36)
	mut l := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { l.free() }
	}
	for i := 0; i < dim; i++ {
		for j := 0; j < i; j++ {
			mut acc := 0.0
			for k := 0; k < j; k++ {
				acc += l[i * dim + k] * l[j * dim + k]
			}
			val := (b[i * dim + j] - acc) / l[j * dim + j]
			if !math.is_finite(val) {
				return false
			}
			l[i * dim + j] = val
		}
		mut acc_d := 0.0
		for k := 0; k < i; k++ {
			lik := l[i * dim + k]
			acc_d += lik * lik
		}
		rem := (b[i * dim + i] - gamma) - acc_d
		if !math.is_finite(rem) || rem <= 0.0 {
			return false
		}
		l[i * dim + i] = math.sqrt(rem)
	}
	limit := 0.25 * gamma
	for i := 0; i < dim; i++ {
		mut row_sum := 0.0
		for j := 0; j < dim; j++ {
			lim := if i < j { i } else { j }
			mut dot := 0.0
			for k := 0; k <= lim; k++ {
				dot += l[i * dim + k] * l[j * dim + k]
			}
			tgt := if i == j { b[i * dim + i] - gamma } else { b[i * dim + j] }
			res := math.abs(tgt - dot)
			if !math.is_finite(res) {
				return false
			}
			row_sum += res
			if row_sum >= limit {
				return false
			}
		}
	}
	return true
}

// Certified 106-bit CholDD Rump PD test: factors A - G with G_ii = 2^-86 * A_ii and
// checks Gershgorin bound ||G^{-1/2}((A - G) - L*L^T)G^{-1/2}||_1 < 0.25.
// Because DD evaluation error per row is <= n^2 * 2^-102 * 2^86 <= 0.0625, true norm < 0.32 < 1.0,
// mathematically proving A is strictly PD for condition numbers up to ~10^24.
fn rump_certify_pd_dd(data []f64, dim int) bool {
	mut g := [max_covariance_dim]CholDD{}
	mut sg := [max_covariance_dim]CholDD{}
	for i := 0; i < dim; i++ {
		d := data[i * dim + i]
		if d <= 0.0 {
			return false
		}
		ai := chol_dd_from_f64(d)
		gi := CholDD{
			hi:  ai.hi
			lo:  ai.lo
			exp: ai.exp - 86
		}
		g[i] = gi
		sg[i] = chol_dd_sqrt(gi)
	}
	mut l := []CholDD{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { l.free() }
	}
	for i := 0; i < dim; i++ {
		for j := 0; j < i; j++ {
			mut sum := CholDD{}
			for k := 0; k < j; k++ {
				sum = chol_dd_add(sum, chol_dd_mul(l[i * dim + k], l[j * dim + k]))
			}
			diff := chol_dd_add(chol_dd_from_f64(data[i * dim + j]), chol_dd_neg(sum))
			l[i * dim + j] = chol_dd_div(diff, l[j * dim + j])
		}
		mut sum_sq := CholDD{}
		for k := 0; k < i; k++ {
			lik := l[i * dim + k]
			sum_sq = chol_dd_add(sum_sq, chol_dd_mul(lik, lik))
		}
		a_sh := chol_dd_add(chol_dd_from_f64(data[i * dim + i]), chol_dd_neg(g[i]))
		rem := chol_dd_add(a_sh, chol_dd_neg(sum_sq))
		if rem.hi <= 0.0 {
			return false
		}
		l[i * dim + i] = chol_dd_sqrt(rem)
	}
	for i := 0; i < dim; i++ {
		mut row_sum := 0.0
		for j := 0; j < dim; j++ {
			lim := if i < j { i } else { j }
			mut dot := CholDD{}
			for k := 0; k <= lim; k++ {
				dot = chol_dd_add(dot, chol_dd_mul(l[i * dim + k], l[j * dim + k]))
			}
			tgt := if i == j {
				chol_dd_add(chol_dd_from_f64(data[i * dim + i]), chol_dd_neg(g[i]))
			} else {
				chol_dd_from_f64(data[i * dim + j])
			}
			res := chol_dd_add(tgt, chol_dd_neg(dot))
			if res.hi != 0.0 {
				abs_res := if res.hi < 0.0 { chol_dd_neg(res) } else { res }
				scaled := chol_dd_to_f64(chol_dd_div(abs_res, chol_dd_mul(sg[i], sg[j])))
				if !math.is_finite(scaled) {
					return false
				}
				row_sum += scaled
				if row_sum >= 0.25 {
					return false
				}
			}
		}
	}
	return true
}

// Exact zero-residual Cholesky check: certifies A == L*L^T identically in R when all
// L[i,i] > 0 (handles exact dyadic ill-conditioned matrices like 59x59 bidiagonal cov59).
fn check_exact_cholesky_f64(data []f64, dim int) bool {
	mut l := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { l.free() }
	}
	for i := 0; i < dim; i++ {
		for j := 0; j < i; j++ {
			mut acc := 0.0
			for k := 0; k < j; k++ {
				acc += l[i * dim + k] * l[j * dim + k]
			}
			val := (data[i * dim + j] - acc) / l[j * dim + j]
			if !math.is_finite(val) {
				return false
			}
			l[i * dim + j] = val
		}
		mut acc_d := 0.0
		for k := 0; k < i; k++ {
			lik := l[i * dim + k]
			acc_d += lik * lik
		}
		rem := data[i * dim + i] - acc_d
		if !math.is_finite(rem) || rem <= 0.0 {
			return false
		}
		l[i * dim + i] = math.sqrt(rem)
	}
	mut buf := [chol_max_exp_buf]CholTerm{}
	for i := 0; i < dim; i++ {
		for j := i; j < dim; j++ {
			mut bn := 0
			neg_a := chol_term_from_scaled(-data[i * dim + j], 0)
			if neg_a.m != 0.0 {
				buf[0] = neg_a
				bn = 1
			}
			for k := 0; k <= i; k++ {
				p_hi, p_lo := chol_prod_terms(l[i * dim + k], l[j * dim + k], 0)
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
			if bn != 0 {
				return false
			}
		}
	}
	return true
}

// Evaluates exact sign of x^T A x using exact Shewchuk expansion (-1, 0, +1).
fn exact_quad_form_sign(data []f64, dim int, x [max_covariance_dim]f64) int {
	mut qbuf := [chol_max_exp_buf]CholTerm{}
	mut qn := 0
	for i := 0; i < dim; i++ {
		xi := x[i]
		if xi == 0.0 {
			continue
		}
		for j := i; j < dim; j++ {
			xj := x[j]
			aij := data[i * dim + j]
			if xj == 0.0 || aij == 0.0 {
				continue
			}
			mul_exp := if i == j { 0 } else { 1 }
			xx_hi, xx_lo := chol_prod_terms(xi, xj, mul_exp)
			t1_hi, t1_lo := chol_prod_terms(aij, xx_hi.m, xx_hi.exp)
			t2_hi, t2_lo := chol_prod_terms(aij, xx_lo.m, xx_lo.exp)
			adds := [t1_lo, t1_hi, t2_lo, t2_hi]!
			for t in adds {
				if t.m == 0.0 {
					continue
				}
				mut cur := t
				mut out := 0
				for idx := 0; idx < qn; idx++ {
					hi, lo := chol_term_two_sum(cur, qbuf[idx])
					if lo.m != 0.0 {
						qbuf[out] = lo
						out++
					}
					cur = hi
				}
				if cur.m != 0.0 {
					qbuf[out] = cur
					out++
				}
				qn = out
				if qn >= chol_compress_trigger {
					mut cq := qbuf[qn - 1]
					mut bottom := qn - 1
					for idx := qn - 2; idx >= 0; idx-- {
						hi, lo := chol_term_two_sum(cq, qbuf[idx])
						if lo.m != 0.0 {
							qbuf[bottom] = hi
							bottom--
							cq = lo
						} else {
							cq = hi
						}
					}
					qbuf[bottom] = cq
					mut top := 0
					for idx := bottom + 1; idx < qn; idx++ {
						hi, lo := chol_term_two_sum(qbuf[idx], cq)
						if lo.m != 0.0 {
							qbuf[top] = lo
							top++
						}
						cq = hi
					}
					if cq.m != 0.0 {
						qbuf[top] = cq
						top++
					}
					qn = top
				}
			}
		}
	}
	if qn > 1 {
		mut cq := qbuf[qn - 1]
		mut bottom := qn - 1
		for idx := qn - 2; idx >= 0; idx-- {
			hi, lo := chol_term_two_sum(cq, qbuf[idx])
			if lo.m != 0.0 {
				qbuf[bottom] = hi
				bottom--
				cq = lo
			} else {
				cq = hi
			}
		}
		qbuf[bottom] = cq
		mut top := 0
		for idx := bottom + 1; idx < qn; idx++ {
			hi, lo := chol_term_two_sum(qbuf[idx], cq)
			if lo.m != 0.0 {
				qbuf[top] = lo
				top++
			}
			cq = hi
		}
		if cq.m != 0.0 {
			qbuf[top] = cq
			top++
		}
		qn = top
	}
	if qn == 0 {
		return 0
	}
	return if qbuf[qn - 1].m > 0.0 { 1 } else { -1 }
}

// Evaluates exact (A * x)[row] leading term via Shewchuk expansion (returns CholTerm{} iff exact 0).
fn exact_matvec_row(data []f64, dim int, row int, x [max_covariance_dim]f64) CholTerm {
	mut buf := [chol_max_exp_buf]CholTerm{}
	mut bn := 0
	for j := 0; j < dim; j++ {
		xj := x[j]
		aij := data[row * dim + j]
		if xj == 0.0 || aij == 0.0 {
			continue
		}
		p_hi, p_lo := chol_prod_terms(aij, xj, 0)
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
	if bn == 0 {
		return CholTerm{}
	}
	return buf[bn - 1]
}

fn cf_gcd_u64(a_in u64, b_in u64) u64 {
	mut a := a_in
	mut b := b_in
	for b != 0 {
		t := a % b
		a = b
		b = t
	}
	return a
}

// Pure-integer continued-fraction rational approximant for finite v with |v| <= 1.0.
// Returns (num, den, ok) with 1 <= den <= max_den and |v - num/den| <= 1e-11 * |v|.
fn cf_rationalize_unit(v f64, max_den u64) (i64, u64, bool) {
	if v == 0.0 {
		return 0, 1, true
	}
	neg, mant, exp := f64_exact_dyadic(v)
	if mant == 0 {
		return 0, 1, true
	}
	if exp > 0 {
		return 0, 1, false
	}
	shift := -exp
	if shift > 73 {
		return 0, 1, false
	}
	mut a := u64(0)
	mut b := u64(0)
	if shift <= 62 {
		a = mant
		b = u64(1) << u64(shift)
	} else {
		a = mant >> u64(shift - 62)
		b = u64(1) << 62
	}
	if a == 0 {
		return 0, 1, false
	}
	av := math.abs(v)
	mut p_prev := u64(0)
	mut p_cur := u64(1)
	mut q_prev := u64(1)
	mut q_cur := u64(0)
	for step := 0; step < 32 && b != 0; step++ {
		qi := a / b
		rem := a % b
		if q_cur > 0 && qi > (max_den - q_prev) / q_cur {
			break
		}
		p_next := qi * p_cur + p_prev
		q_next := qi * q_cur + q_prev
		if q_next > 0 && p_next <= (u64(1) << 52) {
			approx := f64(p_next) / f64(q_next)
			if math.abs(av - approx) <= 1e-11 * av {
				return if neg { -i64(p_next) } else { i64(p_next) }, q_next, true
			}
		}
		p_prev = p_cur
		p_cur = p_next
		q_prev = q_cur
		q_cur = q_next
		a = b
		b = rem
	}
	return 0, 1, false
}

// Exact PsdBigInt nullspace / negative-witness check on a small candidate support (m <= 12).
// Avoids global 64x64 Bareiss when a small singular core is weakly coupled (e.g. 2^-1074) to
// the remaining nodes. Returns (-1, -1) if certified non-PSD, (1, drop_row) if certified
// exact A*u == 0 with u[drop_row] != 0, or (0, -1) if inconclusive.
fn exact_nullspace_support_bi(data []f64, dim int, supp [max_covariance_dim]int, m int) (int, int) {
	if m < 2 || m > 12 {
		return 0, -1
	}
	mut s_shift := [12]int{}
	for i := 0; i < m; i++ {
		d := data[supp[i] * dim + supp[i]]
		if d < 0.0 {
			return -1, -1
		}
		if d == 0.0 {
			for r := 0; r < dim; r++ {
				if data[r * dim + supp[i]] != 0.0 {
					return -1, -1
				}
			}
			return 1, supp[i]
		}
		_, e := math.frexp(d)
		half_e := if e >= 0 { e / 2 } else { (e - 1) / 2 }
		s_shift[i] = -half_e
	}
	mut has_min := false
	mut min_exp := 0
	for i := 0; i < m; i++ {
		for j := 0; j < m; j++ {
			_, mant, exp := f64_exact_dyadic(data[supp[i] * dim + supp[j]])
			if mant != 0 {
				ex_s := exp + s_shift[i] + s_shift[j]
				if !has_min || ex_s < min_exp {
					min_exp = ex_s
					has_min = true
				}
			}
		}
	}
	if !has_min {
		return 1, supp[0]
	}
	mut w := []PsdBigInt{len: m * m, cap: m * m}
	defer {
		for idx := 0; idx < w.len; idx++ {
			w[idx].destroy()
		}
		unsafe { w.free() }
	}
	for i := 0; i < m; i++ {
		for j := 0; j < m; j++ {
			neg, mant, exp := f64_exact_dyadic(data[supp[i] * dim + supp[j]])
			if mant != 0 {
				mut base_bi := psd_bi_from_u64(mant, neg)
				sh := (exp + s_shift[i] + s_shift[j]) - min_exp
				if sh > 0 {
					shifted := psd_bi_shl_limbs(base_bi.limbs, sh)
					base_bi.destroy()
					w[i * m + j] = PsdBigInt{
						neg:   neg
						limbs: shifted
					}
				} else {
					w[i * m + j] = base_bi
				}
			}
		}
	}
	mut perm := [12]int{}
	for i := 0; i < m; i++ {
		perm[i] = i
	}
	mut prev_p := psd_bi_from_u64(1, false)
	defer {
		prev_p.destroy()
	}
	for k := 0; k < m; k++ {
		mut piv := -1
		for i := k; i < m; i++ {
			d := w[i * m + i]
			if d.neg && d.limbs.len > 0 {
				return -1, -1
			}
			if d.limbs.len > 0 && (piv < 0 || psd_bi_cmp_abs(d.limbs, w[piv * m + piv].limbs) > 0) {
				piv = i
			}
		}
		if piv < 0 {
			for i := k; i < m; i++ {
				for j := k; j < m; j++ {
					if w[i * m + j].limbs.len > 0 {
						return -1, -1
					}
				}
			}
			if k == 0 {
				return 1, supp[perm[0]]
			}
			// Exact integer back-substitution on upper-triangular Bareiss rows 0..k-1:
			// sum_{c=r..k} w[r, c] * u_sc[c] == 0 with u_sc[k] != 0.
			mut u_sc := []PsdBigInt{len: k + 1, cap: k + 1}
			defer {
				for idx := 0; idx < u_sc.len; idx++ {
					u_sc[idx].destroy()
				}
				unsafe { u_sc.free() }
			}
			u_sc[k] = psd_bi_from_u64(1, false)
			for r := k - 1; r >= 0; r-- {
				mut rhs := PsdBigInt{}
				for c := r + 1; c <= k; c++ {
					if w[r * m + c].limbs.len == 0 || u_sc[c].limbs.len == 0 {
						continue
					}
					mut prod := psd_bi_mul(w[r * m + c], u_sc[c])
					mut next_rhs := psd_bi_sub(rhs, prod)
					rhs.destroy()
					prod.destroy()
					rhs = next_rhs
				}
				piv_r := w[r * m + r]
				u_sc[r] = rhs
				for c := r + 1; c <= k; c++ {
					if u_sc[c].limbs.len > 0 {
						mut scaled := psd_bi_mul(u_sc[c], piv_r)
						u_sc[c].destroy()
						u_sc[c] = scaled
					}
				}
			}
			mut u_exp := [12]int{}
			for c := 0; c <= k; c++ {
				if u_sc[c].limbs.len > 0 {
					tz := psd_bi_strip_tz(mut u_sc[c])
					u_exp[c] = s_shift[perm[c]] + tz
				}
			}
			// Verify exact A * u_orig == 0 across all dim rows (only k+1 <= 12 terms per row).
			// Since sub_m * u_orig == 0 implies u_orig^T A u_orig == 0 identically, any non-zero
			// row in A * u_orig mathematically certifies A is NOT PSD.
			mut row_terms := []PsdBigInt{len: k + 1, cap: k + 1}
			defer {
				for idx := 0; idx < row_terms.len; idx++ {
					row_terms[idx].destroy()
				}
				unsafe { row_terms.free() }
			}
			mut row_exps := [12]int{}
			for r := 0; r < dim; r++ {
				mut tn := 0
				for c := 0; c <= k; c++ {
					if u_sc[c].limbs.len == 0 {
						continue
					}
					col := supp[perm[c]]
					neg, mant, exp := f64_exact_dyadic(data[r * dim + col])
					if mant == 0 {
						continue
					}
					mut ab := psd_bi_from_u64(mant, neg)
					row_terms[tn] = psd_bi_mul(ab, u_sc[c])
					ab.destroy()
					row_exps[tn] = exp + u_exp[c]
					tn++
				}
				if tn == 0 {
					continue
				}
				mut rmin := row_exps[0]
				for t := 1; t < tn; t++ {
					if row_exps[t] < rmin {
						rmin = row_exps[t]
					}
				}
				mut rsum := PsdBigInt{}
				for t := 0; t < tn; t++ {
					sh := row_exps[t] - rmin
					mut next_s := PsdBigInt{}
					if sh > 0 {
						sl := psd_bi_shl_limbs(row_terms[t].limbs, sh)
						mut shifted := PsdBigInt{
							neg:   row_terms[t].neg
							limbs: sl
						}
						next_s = psd_bi_add(rsum, shifted)
						shifted.destroy()
					} else {
						next_s = psd_bi_add(rsum, row_terms[t])
					}
					rsum.destroy()
					rsum = next_s
					row_terms[t].destroy()
				}
				is_nz := rsum.limbs.len > 0
				rsum.destroy()
				if is_nz {
					return -1, -1
				}
			}
			return 1, supp[perm[k]]
		}
		if piv != k {
			for c := 0; c < m; c++ {
				tmp := w[k * m + c]
				w[k * m + c] = w[piv * m + c]
				w[piv * m + c] = tmp
			}
			for r := 0; r < m; r++ {
				tmp := w[r * m + k]
				w[r * m + k] = w[r * m + piv]
				w[r * m + piv] = tmp
			}
			pt := perm[k]
			perm[k] = perm[piv]
			perm[piv] = pt
		}
		p_ref := w[k * m + k]
		for i := k + 1; i < m; i++ {
			wik := w[i * m + k]
			for j := i; j < m; j++ {
				wjk := w[j * m + k]
				mut num := PsdBigInt{}
				if wik.limbs.len == 0 || wjk.limbs.len == 0 {
					num = psd_bi_mul(p_ref, w[i * m + j])
				} else {
					mut t1 := psd_bi_mul(p_ref, w[i * m + j])
					mut t2 := psd_bi_mul(wik, wjk)
					num = psd_bi_sub(t1, t2)
					t1.destroy()
					t2.destroy()
				}
				mut val := PsdBigInt{}
				if k > 0 {
					val = psd_bi_div_exact(num, prev_p)
					num.destroy()
				} else {
					val = num
				}
				w[i * m + j].destroy()
				w[i * m + j] = val
				if j != i {
					w[j * m + i].destroy()
					w[j * m + i] = val.clone()
				}
			}
		}
		prev_p.destroy()
		if k + 1 < m {
			prev_p = w[k * m + k].clone()
		}
	}
	return 0, -1
}

// Certified negative-witness & exact nullspace-deflation probe:
// runs pivoted 106-bit CholDD Cholesky and, at the first negative or near-zero pivot,
// back-solves candidate vector x:
// - returns (-1, -1) if exact x^T A x < 0 (or exact x^T A x == 0 with A*x != 0) -> PROVEN NOT PSD;
// - returns (1, drop_row) if exact A*x == 0 identically for all rows -> PROVEN NULLSPACE VECTOR
//   allowing exact deflation of drop_row by Sylvester's law of inertia;
// - returns (0, -1) if inconclusive (fall through to exact BigInt Bareiss).
fn probe_witness_or_nullspace_dd(data []f64, dim int) (int, int) {
	mut w := []CholDD{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { w.free() }
	}
	mut l := []CholDD{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { l.free() }
	}
	mut perm := [max_covariance_dim]int{}
	mut max_init_exp := -10000
	for i := 0; i < dim; i++ {
		perm[i] = i
		d := chol_dd_from_f64(data[i * dim + i])
		if d.hi > 0.0 && d.exp > max_init_exp {
			max_init_exp = d.exp
		}
		for j := 0; j < dim; j++ {
			w[i * dim + j] = chol_dd_from_f64(data[i * dim + j])
		}
	}
	for k := 0; k < dim; k++ {
		mut piv_idx := k
		mut max_diag := w[k * dim + k]
		for i := k + 1; i < dim; i++ {
			d := w[i * dim + i]
			diff := chol_dd_add(d, chol_dd_neg(max_diag))
			if diff.hi > 0.0 {
				max_diag = d
				piv_idx = i
			}
		}
		is_candidate := max_diag.hi <= 0.0 || (max_init_exp - max_diag.exp >= 85)
		if is_candidate {
			mut xp := [max_covariance_dim]CholDD{}
			xp[k] = chol_dd_from_f64(1.0)
			for i := k - 1; i >= 0; i-- {
				mut s := l[k * dim + i]
				for j := i + 1; j < k; j++ {
					s = chol_dd_add(s, chol_dd_mul(l[j * dim + i], xp[j]))
				}
				xp[i] = chol_dd_div(chol_dd_neg(s), l[i * dim + i])
			}
			mut x := [max_covariance_dim]f64{}
			mut has_x := false
			mut max_exp := 0
			for i := 0; i <= k; i++ {
				if xp[i].hi != 0.0 && (!has_x || xp[i].exp > max_exp) {
					max_exp = xp[i].exp
					has_x = true
				}
			}
			if !has_x {
				return 0, -1
			}
			mut supp := [max_covariance_dim]int{}
			mut supp_n := 0
			for i := 0; i <= k; i++ {
				if xp[i].hi != 0.0 {
					x[perm[i]] = math.ldexp(xp[i].hi + xp[i].lo, xp[i].exp - max_exp)
					if max_exp - xp[i].exp <= 90 {
						supp[supp_n] = perm[i]
						supp_n++
					}
				}
			}
			qs := exact_quad_form_sign(data, dim, x)
			if qs < 0 {
				return -1, -1
			}
			// 1. Continued-fraction integer rationalization on candidate support:
			// recovers exact small-denominator rational nullvectors such as (3, 1, -1) or (-3, -3, 1)
			// when pivot normalization yields non-dyadic fractions like 1/3.
			if supp_n >= 2 {
				mut cf_num := [max_covariance_dim]i64{}
				mut cf_den := [max_covariance_dim]u64{}
				mut cf_ok := true
				mut lcm_d := u64(1)
				for si := 0; si < supp_n; si++ {
					pn, qn, ok := cf_rationalize_unit(x[supp[si]], u64(1_000_000))
					if !ok || qn == 0 {
						cf_ok = false
						break
					}
					cf_num[si] = pn
					cf_den[si] = qn
					g := cf_gcd_u64(lcm_d, qn)
					factor := qn / g
					if factor > (u64(1) << 40) / lcm_d {
						cf_ok = false
						break
					}
					lcm_d *= factor
				}
				if cf_ok {
					mut x_cf := [max_covariance_dim]f64{}
					mut any_nz := false
					for si := 0; si < supp_n; si++ {
						mul := lcm_d / cf_den[si]
						an := if cf_num[si] < 0 { u64(-cf_num[si]) } else { u64(cf_num[si]) }
						if an > (u64(1) << 52) / mul {
							cf_ok = false
							break
						}
						val := f64(cf_num[si]) * f64(mul)
						x_cf[supp[si]] = val
						if val != 0.0 {
							any_nz = true
						}
					}
					if cf_ok && any_nz {
						qs_cf := exact_quad_form_sign(data, dim, x_cf)
						if qs_cf < 0 {
							return -1, -1
						}
						mut cf_zero := true
						for r := 0; r < dim; r++ {
							if exact_matvec_row(data, dim, r, x_cf).m != 0.0 {
								cf_zero = false
								break
							}
						}
						if cf_zero {
							mut drop_r := -1
							if x_cf[perm[k]] != 0.0 {
								drop_r = perm[k]
							} else {
								for si := supp_n - 1; si >= 0; si-- {
									if x_cf[supp[si]] != 0.0 {
										drop_r = supp[si]
										break
									}
								}
							}
							if drop_r >= 0 {
								return 1, drop_r
							}
						}
						if qs_cf == 0 {
							return -1, -1
						}
					}
				}
			}
			// 2. Dyadic snapping check for power-of-2 nullvectors.
			mut x_snap := [max_covariance_dim]f64{}
			for i := 0; i < dim; i++ {
				ax := math.abs(x[i])
				if ax >= math.ldexp(1.0, -90) {
					r_int := math.round(x[i] * 1024.0) / 1024.0
					if math.abs(x[i] - r_int) < math.ldexp(1.0, -45) {
						x_snap[i] = r_int
					} else {
						x_snap[i] = x[i]
					}
				}
			}
			qs_snap := exact_quad_form_sign(data, dim, x_snap)
			if qs_snap < 0 {
				return -1, -1
			}
			mut all_zero := true
			mut nz_row := -1
			for r := 0; r < dim; r++ {
				if exact_matvec_row(data, dim, r, x_snap).m != 0.0 {
					all_zero = false
					nz_row = r
					break
				}
			}
			if all_zero {
				mut drop_r := -1
				if x_snap[perm[k]] != 0.0 {
					drop_r = perm[k]
				} else {
					for r := 0; r < dim; r++ {
						if x_snap[r] != 0.0 {
							drop_r = r
							break
						}
					}
				}
				if drop_r >= 0 {
					return 1, drop_r
				}
			}
			if qs_snap == 0 && nz_row >= 0 {
				return -1, -1
			}
			// 3. Retry exact nullspace check on unsnapped x with strict nonzero-coordinate check.
			mut raw_all_zero := true
			for r := 0; r < dim; r++ {
				if exact_matvec_row(data, dim, r, x).m != 0.0 {
					raw_all_zero = false
					break
				}
			}
			if raw_all_zero {
				mut drop_r := -1
				if x[perm[k]] != 0.0 {
					drop_r = perm[k]
				} else {
					for r := 0; r < dim; r++ {
						if x[r] != 0.0 {
							drop_r = r
							break
						}
					}
				}
				if drop_r >= 0 {
					return 1, drop_r
				}
			}
			if qs == 0 {
				return -1, -1
			}
			// 4. Exact PsdBigInt solve on small candidate support (<= 12) for arbitrary 53-bit cores.
			if supp_n >= 2 && supp_n <= 12 {
				bi_v, bi_drop := exact_nullspace_support_bi(data, dim, supp, supp_n)
				if bi_v != 0 {
					return bi_v, bi_drop
				}
			}
			return 0, -1
		}
		if piv_idx != k {
			for c := 0; c < dim; c++ {
				tmp := w[k * dim + c]
				w[k * dim + c] = w[piv_idx * dim + c]
				w[piv_idx * dim + c] = tmp
			}
			for r := 0; r < dim; r++ {
				tmp := w[r * dim + k]
				w[r * dim + k] = w[r * dim + piv_idx]
				w[r * dim + piv_idx] = tmp
			}
			for c := 0; c < k; c++ {
				tmp := l[k * dim + c]
				l[k * dim + c] = l[piv_idx * dim + c]
				l[piv_idx * dim + c] = tmp
			}
			pt := perm[k]
			perm[k] = perm[piv_idx]
			perm[piv_idx] = pt
		}
		p := w[k * dim + k]
		sp := chol_dd_sqrt(p)
		l[k * dim + k] = sp
		for i := k + 1; i < dim; i++ {
			wik := w[i * dim + k]
			l[i * dim + k] = chol_dd_div(wik, sp)
			ratio := chol_dd_div(wik, p)
			for j := i; j < dim; j++ {
				upd := chol_dd_add(w[i * dim + j], chol_dd_neg(chol_dd_mul(ratio, w[j * dim + k])))
				w[i * dim + j] = upd
				w[j * dim + i] = upd
			}
		}
	}
	return 0, -1
}

// Exact arbitrary-precision integer Bareiss elimination on a single connected component
// after power-of-2 congruence scaling D * M * D (Sylvester's law of inertia).
// When require_strict_pd is true, any zero pivot is also rejected (exact strict-PD test).
fn validate_psd_exact_bareiss_component(data []f64, dim int, require_strict_pd bool) ! {
	mut s_shift := [max_covariance_dim]int{}
	for i := 0; i < dim; i++ {
		d := data[i * dim + i]
		_, e := math.frexp(d)
		half_e := if e >= 0 { e / 2 } else { (e - 1) / 2 }
		s_shift[i] = -half_e
	}
	mut has_min := false
	mut min_exp := 0
	for i := 0; i < dim; i++ {
		for j := 0; j < dim; j++ {
			_, mant, exp := f64_exact_dyadic(data[i * dim + j])
			if mant != 0 {
				ex_s := exp + s_shift[i] + s_shift[j]
				if !has_min || ex_s < min_exp {
					min_exp = ex_s
					has_min = true
				}
			}
		}
	}
	if !has_min {
		return
	}
	mut w := []PsdBigInt{len: dim * dim, cap: dim * dim}
	defer {
		for idx := 0; idx < w.len; idx++ {
			w[idx].destroy()
		}
		unsafe { w.free() }
	}
	for i := 0; i < dim; i++ {
		for j := 0; j < dim; j++ {
			neg, mant, exp := f64_exact_dyadic(data[i * dim + j])
			if mant != 0 {
				mut base_bi := psd_bi_from_u64(mant, neg)
				sh := (exp + s_shift[i] + s_shift[j]) - min_exp
				if sh > 0 {
					shifted := psd_bi_shl_limbs(base_bi.limbs, sh)
					base_bi.destroy()
					w[i * dim + j] = PsdBigInt{
						neg:   neg
						limbs: shifted
					}
				} else {
					w[i * dim + j] = base_bi
				}
			}
		}
	}
	mut prev_p := psd_bi_from_u64(1, false)
	defer {
		prev_p.destroy()
	}
	for k := 0; k < dim; k++ {
		mut piv_idx := k
		for i := k + 1; i < dim; i++ {
			if psd_bi_cmp(w[i * dim + i], w[piv_idx * dim + piv_idx]) > 0 {
				piv_idx = i
			}
		}
		if w[piv_idx * dim + piv_idx].neg {
			return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
		}
		if w[piv_idx * dim + piv_idx].limbs.len == 0 {
			if require_strict_pd {
				return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
			}
			for r := k; r < dim; r++ {
				for c := k; c < dim; c++ {
					if w[r * dim + c].limbs.len != 0 {
						return errors.new_literal(err_not_psd, .invalid_input, 'covariance residual block is not positive semi-definite')
					}
				}
			}
			return
		}
		if piv_idx != k {
			for c := 0; c < dim; c++ {
				tmp := w[k * dim + c]
				w[k * dim + c] = w[piv_idx * dim + c]
				w[piv_idx * dim + c] = tmp
			}
			for r := 0; r < dim; r++ {
				tmp := w[r * dim + k]
				w[r * dim + k] = w[r * dim + piv_idx]
				w[r * dim + piv_idx] = tmp
			}
		}
		p_ref := w[k * dim + k]
		for i := k + 1; i < dim; i++ {
			wik := w[i * dim + k]
			for j := i; j < dim; j++ {
				wjk := w[j * dim + k]
				mut num := PsdBigInt{}
				if wik.limbs.len == 0 || wjk.limbs.len == 0 {
					num = psd_bi_mul(p_ref, w[i * dim + j])
				} else {
					mut t1 := psd_bi_mul(p_ref, w[i * dim + j])
					mut t2 := psd_bi_mul(wik, wjk)
					num = psd_bi_sub(t1, t2)
					t1.destroy()
					t2.destroy()
				}
				mut val := PsdBigInt{}
				if k > 0 {
					val = psd_bi_div_exact(num, prev_p)
					num.destroy()
				} else {
					val = num
				}
				w[i * dim + j].destroy()
				w[i * dim + j] = val
				if j != i {
					w[j * dim + i].destroy()
					w[j * dim + i] = val.clone()
				}
			}
		}
		prev_p.destroy()
		prev_p = w[k * dim + k]
		w[k * dim + k] = PsdBigInt{}
	}
}

// Fully certified exact PSD verification for psd_tol == 0.0:
// decomposes active rows into connected components, deduplicates identical rows,
// and applies: (1a) Rump 53-bit PD certificate, (1b) Rump 106-bit DD PD certificate,
// (1c) exact zero-residual L*L^T == A check, (2) exact x^T A x < 0 negative witness,
// and (3) exact arbitrary-precision BigInt Bareiss elimination. Zero false accepts/rejects.
fn validate_psd_exact(data []f64, dim int) ! {
	mut visited := [max_covariance_dim]bool{}
	mut queue := [max_covariance_dim]int{}
	mut comp := [max_covariance_dim]int{}
	mut dedup := [max_covariance_dim]int{}
	for start := 0; start < dim; start++ {
		if visited[start] || data[start * dim + start] == 0.0 {
			visited[start] = true
			continue
		}
		mut qh := 0
		mut qt := 0
		mut cn := 0
		visited[start] = true
		queue[qt] = start
		qt++
		for qh < qt {
			u := queue[qh]
			qh++
			comp[cn] = u
			cn++
			for v := 0; v < dim; v++ {
				if !visited[v] && data[v * dim + v] > 0.0 && data[u * dim + v] != 0.0 {
					visited[v] = true
					queue[qt] = v
					qt++
				}
			}
		}
		if cn <= 2 {
			continue
		}
		// Deduplicate exact identical OR sign-opposite rows within component (preserves PSD identically).
		mut dn := 0
		for a := 0; a < cn; a++ {
			ra := comp[a]
			mut is_dup := false
			for b := 0; b < dn; b++ {
				rb := dedup[b]
				mut same_pos := true
				mut same_neg := data[ra * dim + ra] == data[rb * dim + rb]
					&& data[ra * dim + rb] == -data[ra * dim + ra]
				for c := 0; c < cn; c++ {
					col := comp[c]
					va := data[ra * dim + col]
					vb := data[rb * dim + col]
					if va != vb {
						same_pos = false
					}
					if col != ra && col != rb && va != -vb {
						same_neg = false
					}
					if !same_pos && !same_neg {
						break
					}
				}
				if same_pos || same_neg {
					is_dup = true
					break
				}
			}
			if !is_dup {
				dedup[dn] = ra
				dn++
			}
		}
		if dn <= 2 {
			continue
		}
		// Iteratively deflate certified exact nullspace vectors (A*u == 0) before exact Bareiss.
		mut cur_n := dn
		for cur_n > 2 {
			mut sub := []f64{len: cur_n * cur_n, cap: cur_n * cur_n}
			for i := 0; i < cur_n; i++ {
				ri := dedup[i]
				for j := 0; j < cur_n; j++ {
					sub[i * cur_n + j] = data[ri * dim + dedup[j]]
				}
			}
			if rump_certify_pd_f64(sub, cur_n) || rump_certify_pd_dd(sub, cur_n)
				|| check_exact_cholesky_f64(sub, cur_n) {
				unsafe { sub.free() }
				break
			}
			verdict, drop_row := probe_witness_or_nullspace_dd(sub, cur_n)
			if verdict < 0 {
				unsafe { sub.free() }
				return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
			}
			if verdict > 0 && drop_row >= 0 && drop_row < cur_n {
				unsafe { sub.free() }
				for m := drop_row; m + 1 < cur_n; m++ {
					dedup[m] = dedup[m + 1]
				}
				cur_n--
				continue
			}
			validate_psd_exact_bareiss_component(sub, cur_n, false) or {
				unsafe { sub.free() }
				return err
			}
			unsafe { sub.free() }
			break
		}
	}
}

// Certified exact strict-PD check (all eigenvalues strictly > 0): never accepts a
// mathematically singular or indefinite matrix regardless of binary64/DD pivot noise.
fn validate_strict_pd_exact(mat []f64, dim int) bool {
	for i := 0; i < dim; i++ {
		if mat[i * dim + i] <= 0.0 {
			return false
		}
	}
	if dim <= 1 {
		return true
	}
	if rump_certify_pd_f64(mat, dim) || rump_certify_pd_dd(mat, dim) {
		return true
	}
	verdict, _ := probe_witness_or_nullspace_dd(mat, dim)
	if verdict != 0 {
		return false
	}
	validate_psd_exact_bareiss_component(mat, dim, true) or {
		errors.destroy_error(err)
		return false
	}
	return true
}

fn validate_psd_matrix(data []f64, dim int, psd_tol f64) ! {
	mut max_init_diag := 0.0
	// Cauchy-Schwarz pre-check (exact 106-bit 2x2 principal minor when psd_tol == 0.0).
	for i := 0; i < dim; i++ {
		di := data[i * dim + i]
		if di < 0.0 {
			return errors.new_literal(err_not_psd, .invalid_input, 'covariance diagonal variance must be non-negative')
		}
		if di > max_init_diag {
			max_init_diag = di
		}
		for j := i + 1; j < dim; j++ {
			dj := data[j * dim + j]
			off := math.abs(data[i * dim + j])
			if (di == 0.0 || dj == 0.0) && off > psd_tol {
				return errors.new_literal(err_not_psd, .invalid_input, 'covariance violates Cauchy-Schwarz with zero diagonal')
			}
			if psd_tol == 0.0 && off > 0.0 {
				det_dd := chol_dd_add(chol_dd_mul(chol_dd_from_f64(di), chol_dd_from_f64(dj)),
					chol_dd_neg(chol_dd_mul(chol_dd_from_f64(off), chol_dd_from_f64(off))))
				if det_dd.hi < 0.0 {
					return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
				}
			}
		}
	}
	if psd_tol == 0.0 {
		if dim <= 2 {
			return
		}
		return validate_psd_exact(data, dim)
	}
	// Tolerant pivoted Cholesky (psd_tol > 0.0). Never down-shift (down-shifting flushes subnormals);
	// only up-shift subnormal-dominated matrices.
	mut work := []f64{len: dim * dim, cap: dim * dim}
	defer {
		unsafe { work.free() }
	}
	mut tol := psd_tol
	mut scale_shift := 0
	if max_init_diag > psd_tol {
		_, e_max := math.frexp(max_init_diag)
		if -e_max > 0 {
			scale_shift = -e_max
		}
	}
	if scale_shift > 0 {
		tol = math.ldexp(psd_tol, scale_shift)
		for idx := 0; idx < data.len; idx++ {
			sv := math.ldexp(data[idx], scale_shift)
			if !math.is_finite(sv) {
				return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
			}
			work[idx] = sv
		}
	} else {
		for idx := 0; idx < data.len; idx++ {
			work[idx] = data[idx]
		}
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
		if max_diag < -tol {
			return errors.new_literal(err_not_psd, .invalid_input, 'covariance matrix is not positive semi-definite')
		}
		if max_diag <= tol {
			for r := k; r < dim; r++ {
				for c := k; c < dim; c++ {
					rem := work[r * dim + c]
					if !math.is_finite(rem) {
						return errors.new_literal(err_overflow, .invalid_input, 'overflow in pivoted Cholesky residual')
					}
					if math.abs(rem) > tol {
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
	validate_psd_matrix(data, dim, cfg.psd_tol)!
	ok = true
	return Covariance{
		n:       dim
		valid:   true
		psd_tol: if dim == 1 { 0.0 } else { cfg.psd_tol }
		data:    data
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

// 106-bit CholDD Cholesky factorization with certified exact strict-PD verification.
// Invoked automatically when binary64 Cholesky encounters cancellation or fails Rump's
// fast strict-PD certificate (e.g. rank-deficient matrices with ghost binary64 pivots).
fn cholesky_factorize_dd(mat []f64, n int, tol f64, mut l []f64) ! {
	mut l_dd := []CholDD{len: n * n, cap: n * n}
	defer {
		unsafe { l_dd.free() }
	}
	tol_dd := chol_dd_from_f64(tol)
	eps_dd := chol_dd_from_f64(chol_cancel_eps)
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			mut sum_prod := CholDD{}
			for k := 0; k < j; k++ {
				sum_prod = chol_dd_add(sum_prod, chol_dd_mul(l_dd[i * n + k], l_dd[j * n + k]))
			}
			diff := chol_dd_add(chol_dd_from_f64(mat[i * n + j]), chol_dd_neg(sum_prod))
			val_dd := chol_dd_div(diff, l_dd[j * n + j])
			val_f := chol_dd_to_f64_exact(val_dd)
			if !math.is_finite(val_f) {
				return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
			}
			l_dd[i * n + j] = val_dd
			l[i * n + j] = if val_f == 0.0 { 0.0 } else { val_f }
		}
		mut sum_sq := CholDD{}
		for k := 0; k < i; k++ {
			lik := l_dd[i * n + k]
			sum_sq = chol_dd_add(sum_sq, chol_dd_mul(lik, lik))
		}
		a_ii := mat[i * n + i]
		a_dd := chol_dd_from_f64(a_ii)
		diag_rem := chol_dd_add(a_dd, chol_dd_neg(sum_sq))
		if diag_rem.hi <= 0.0 {
			return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
		}
		if tol > 0.0 && chol_dd_add(diag_rem, chol_dd_neg(tol_dd)).hi <= 0.0 {
			return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
		}
		if sum_sq.hi > 0.0 {
			thresh := chol_dd_mul(eps_dd, a_dd)
			if chol_dd_add(diag_rem, chol_dd_neg(thresh)).hi <= 0.0 {
				return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
			}
		}
		lii_dd := chol_dd_sqrt(diag_rem)
		lii_f := chol_dd_to_f64_exact(lii_dd)
		if !math.is_finite(lii_f) {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during Cholesky factorization')
		}
		if lii_f <= 0.0 {
			return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
		}
		l_dd[i * n + i] = lii_dd
		l[i * n + i] = lii_f
	}
	if !validate_strict_pd_exact(mat, n) {
		return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
	}
}

fn cholesky_factorize(mat []f64, n int, tol f64, mut l []f64) ! {
	mut needs_dd := false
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
			if a_ii <= tol || sum_sq <= 0.0 {
				return errors.new_literal(err_singular_covariance, .invalid_input, 'covariance matrix is singular or not positive definite')
			}
			needs_dd = true
			break
		}
		if sum_sq > 0.0 && diag_rem <= 1e-8 * a_ii {
			needs_dd = true
		}
		l[i * n + i] = math.sqrt(diag_rem)
	}
	if needs_dd || (n >= 2 && !rump_certify_pd_f64(mat, n)) {
		cholesky_factorize_dd(mat, n, tol, mut l)!
	}
}

fn cholesky_forward_solve_with_l(l []f64, n int, residual []f64, mut y []f64) bool {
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
		lii := l[row + i]
		for k := 0; k < i; k++ {
			lik := l[row + k]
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
		// Higham componentwise forward error bound: catches amplified recurrence error
		// (e.g. bidiagonal subdiag 254 across 12 rows) while staying O(d^2) on ordinary PD inputs.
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
	raw_tol := if c.n == 1 { 0.0 } else { add_up(c.psd_tol, other.psd_tol) }
	tol_out := if math.is_finite(raw_tol) { raw_tol } else { math.max_f64 }
	if c.n > 1 {
		mut psd_ok := true
		validate_psd_matrix(data, c.n, tol_out) or {
			errors.destroy_error(err)
			psd_ok = false
		}
		if !psd_ok {
			// Apply conservative Cauchy-Schwarz diagonal rounding ONLY to normal-range correlated
			// rows (preserving exact subnormal diagonals and failing closed on subnormal PSD loss).
			min_normal := 2.2250738585072014e-308
			rel_bump := 0.5 * f64(c.n) * math.ldexp(1.0, -52)
			for i := 0; i < c.n; i++ {
				idx := i * c.n + i
				mut has_off := false
				mut row_has_subnormal := data[idx] != 0.0 && data[idx] < min_normal
				for j := 0; j < c.n; j++ {
					if j != i {
						o := math.abs(data[i * c.n + j])
						if o > 0.0 {
							has_off = true
							if o < min_normal {
								row_has_subnormal = true
							}
						}
					}
				}
				if has_off && !row_has_subnormal {
					du := add_up(c.data[idx], other.data[idx])
					bumped := if du == 0.0 { 0.0 } else { add_up(du, mul_up(du, rel_bump)) }
					if !math.is_finite(bumped) {
						return errors.new_literal(err_overflow, .invalid_input, 'covariance addition overflow')
					}
					data[idx] = if bumped == 0.0 { 0.0 } else { bumped }
				}
			}
			validate_psd_matrix(data, c.n, tol_out) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'covariance addition violated positive semi-definiteness')
			}
		}
	}
	ok = true
	return Covariance{
		n:       c.n
		valid:   true
		psd_tol: tol_out
		data:    data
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
			n:       c.n
			valid:   true
			psd_tol: 0.0
			data:    data
		}
	}
	min_normal := 2.2250738585072014e-308
	for i := 0; i < c.data.len; i++ {
		src := c.data[i]
		v := mul3_scaled(src, factor, factor)
		if !math.is_finite(v) {
			return errors.new_literal(err_overflow, .invalid_input, 'covariance scaling overflow')
		}
		nv := if v == 0.0 { 0.0 } else { v }
		if src > 0.0 && nv == 0.0 && (i / c.n) == (i % c.n) {
			return errors.new_literal(err_overflow, .invalid_input, 'covariance scaling diagonal underflowed to zero')
		}
		data[i] = nv
	}
	raw_tol := if c.n == 1 || c.psd_tol == 0.0 {
		0.0
	} else {
		mul3_scaled_up(c.psd_tol, factor, factor)
	}
	tol_out := if math.is_finite(raw_tol) { raw_tol } else { math.max_f64 }
	if c.n > 1 {
		mut psd_ok := true
		validate_psd_matrix(data, c.n, tol_out) or {
			errors.destroy_error(err)
			psd_ok = false
		}
		if !psd_ok {
			// Apply conservative Cauchy-Schwarz diagonal rounding ONLY to normal-range correlated
			// diagonals; correlated subnormal blocks that lose PSD must fail closed.
			rel_bump := 0.5 * f64(c.n) * math.ldexp(1.0, -52)
			for i := 0; i < c.n; i++ {
				idx := i * c.n + i
				mut has_off := false
				mut row_has_subnormal := data[idx] != 0.0 && data[idx] < min_normal
				for j := 0; j < c.n; j++ {
					if j != i {
						o := math.abs(data[i * c.n + j])
						if o > 0.0 {
							has_off = true
							if o < min_normal {
								row_has_subnormal = true
							}
						}
					}
				}
				if has_off && !row_has_subnormal {
					du := mul3_scaled_up(c.data[idx], factor, factor)
					bumped := if du == 0.0 { 0.0 } else { add_up(du, mul_up(du, rel_bump)) }
					if !math.is_finite(bumped) {
						return errors.new_literal(err_overflow, .invalid_input, 'covariance scaling overflow')
					}
					data[idx] = if bumped == 0.0 { 0.0 } else { bumped }
				}
			}
			validate_psd_matrix(data, c.n, tol_out) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'covariance scaling underflow violated positive semi-definiteness')
			}
		}
	}
	ok = true
	return Covariance{
		n:       c.n
		valid:   true
		psd_tol: tol_out
		data:    data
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
	mut l := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { l.free() }
	}
	cholesky_factorize(c.data, n, 0.0, mut l)!
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	if !cholesky_forward_solve_with_l(l, n, residual, mut y) {
		q_sq := cholesky_forward_solve_dd_norm_sq(l, n, residual)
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
	mut l := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { l.free() }
	}
	cholesky_factorize(c.data, n, 0.0, mut l)!
	mut y := []f64{len: n, cap: n}
	defer {
		unsafe { y.free() }
	}
	if !cholesky_forward_solve_with_l(l, n, residual, mut y) {
		q_sq := cholesky_forward_solve_dd_norm_sq(l, n, residual)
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
		n:       c.n
		valid:   true
		psd_tol: c.psd_tol
		data:    out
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
			if u.sigma > 0.0 && factor != 0.0 && s == 0.0 {
				return errors.new_literal(err_overflow, .invalid_input, 'scaled std_dev underflowed to zero')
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
	mut fused_mean := if mean_a == 0.0 { 0.0 } else { mean_a }
	if mean_a != mean_b {
		if std_a == std_b {
			s := mean_a + mean_b
			fused_mean = if math.is_finite(s) { s * 0.5 } else { mean_a * 0.5 + mean_b * 0.5 }
		} else {
			// Canonical ordering by std guarantees bit-exact commutativity; exact 8-term
			// Shewchuk expansion of m1*s2^2 + m2*s1^2 (full 159-bit triple products)
			// prevents deep cancellation, overflow, and weight-sum > 1 convexity violations.
			m1 := if std_a < std_b { mean_a } else { mean_b }
			s1 := if std_a < std_b { std_a } else { std_b }
			m2 := if std_a < std_b { mean_b } else { mean_a }
			s2 := if std_a < std_b { std_b } else { std_a }
			s1_hi, s1_lo := chol_prod_terms(s1, s1, 0)
			s2_hi, s2_lo := chol_prod_terms(s2, s2, 0)
			a1_hi, a1_lo := chol_prod_terms(m1, s2_hi.m, s2_hi.exp)
			a2_hi, a2_lo := chol_prod_terms(m1, s2_lo.m, s2_lo.exp)
			b1_hi, b1_lo := chol_prod_terms(m2, s1_hi.m, s1_hi.exp)
			b2_hi, b2_lo := chol_prod_terms(m2, s1_lo.m, s1_lo.exp)
			adds := [a1_lo, a1_hi, a2_lo, a2_hi, b1_lo, b1_hi, b2_lo, b2_hi]!
			mut nbuf := [12]CholTerm{}
			mut nn := 0
			for t in adds {
				if t.m == 0.0 {
					continue
				}
				mut cur := t
				mut out := 0
				for idx := 0; idx < nn; idx++ {
					hi, lo := chol_term_two_sum(cur, nbuf[idx])
					if lo.m != 0.0 {
						nbuf[out] = lo
						out++
					}
					cur = hi
				}
				if cur.m != 0.0 {
					nbuf[out] = cur
					out++
				}
				nn = out
			}
			if nn > 1 {
				mut cq := nbuf[nn - 1]
				mut bottom := nn - 1
				for idx := nn - 2; idx >= 0; idx-- {
					hi, lo := chol_term_two_sum(cq, nbuf[idx])
					if lo.m != 0.0 {
						nbuf[bottom] = hi
						bottom--
						cq = lo
					} else {
						cq = hi
					}
				}
				nbuf[bottom] = cq
				mut top := 0
				for idx := bottom + 1; idx < nn; idx++ {
					hi, lo := chol_term_two_sum(nbuf[idx], cq)
					if lo.m != 0.0 {
						nbuf[top] = lo
						top++
					}
					cq = hi
				}
				if cq.m != 0.0 {
					nbuf[top] = cq
					top++
				}
				nn = top
			}
			if nn == 0 {
				fused_mean = 0.0
			} else {
				mut num := CholDD{
					hi:  nbuf[nn - 1].m
					lo:  0.0
					exp: nbuf[nn - 1].exp
				}
				if nn >= 2 {
					num = chol_dd_add(num, CholDD{
						hi:  nbuf[nn - 2].m
						lo:  0.0
						exp: nbuf[nn - 2].exp
					})
				}
				v1 := chol_dd_mul(chol_dd_from_f64(s1), chol_dd_from_f64(s1))
				v2 := chol_dd_mul(chol_dd_from_f64(s2), chol_dd_from_f64(s2))
				den := chol_dd_add(v1, v2)
				mut r_cand := chol_dd_to_f64_exact(chol_dd_div(num, den))
				if math.is_finite(r_cand) {
					// Certify 0.5-ULP nearest-even rounding via exact 2*num - (r + adj)*den sign check.
					r_norm := if r_cand == 0.0 { 0.0 } else { r_cand }
					mut s0 := 0
					{
						mut rbuf := [24]CholTerm{}
						mut rn := 0
						for k := 0; k < nn; k++ {
							rbuf[rn] = nbuf[k]
							rn++
						}
						d1_hi, d1_lo := chol_prod_terms(-r_norm, s1_hi.m, s1_hi.exp)
						d2_hi, d2_lo := chol_prod_terms(-r_norm, s1_lo.m, s1_lo.exp)
						d3_hi, d3_lo := chol_prod_terms(-r_norm, s2_hi.m, s2_hi.exp)
						d4_hi, d4_lo := chol_prod_terms(-r_norm, s2_lo.m, s2_lo.exp)
						d_adds := [d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi, d4_lo, d4_hi]!
						for t in d_adds {
							if t.m == 0.0 {
								continue
							}
							mut cur := t
							mut out := 0
							for idx := 0; idx < rn; idx++ {
								hi, lo := chol_term_two_sum(cur, rbuf[idx])
								if lo.m != 0.0 {
									rbuf[out] = lo
									out++
								}
								cur = hi
							}
							if cur.m != 0.0 {
								rbuf[out] = cur
								out++
							}
							rn = out
						}
						if rn > 1 {
							mut cq := rbuf[rn - 1]
							mut bottom := rn - 1
							for idx := rn - 2; idx >= 0; idx-- {
								hi, lo := chol_term_two_sum(cq, rbuf[idx])
								if lo.m != 0.0 {
									rbuf[bottom] = hi
									bottom--
									cq = lo
								} else {
									cq = hi
								}
							}
							rbuf[bottom] = cq
							mut top := 0
							for idx := bottom + 1; idx < rn; idx++ {
								hi, lo := chol_term_two_sum(rbuf[idx], cq)
								if lo.m != 0.0 {
									rbuf[top] = lo
									top++
								}
								cq = hi
							}
							if cq.m != 0.0 {
								rbuf[top] = cq
								top++
							}
							rn = top
						}
						if rn > 0 {
							s0 = if rbuf[rn - 1].m > 0.0 { 1 } else { -1 }
						}
					}
					if s0 != 0 {
						adj := math.nextafter(r_norm, if s0 > 0 {
							math.inf(1)
						} else {
							math.inf(-1)
						})
						if math.is_finite(adj) {
							mut rbuf := [32]CholTerm{}
							mut rn := 0
							for k := 0; k < nn; k++ {
								rbuf[rn] = CholTerm{
									m:   nbuf[k].m
									exp: nbuf[k].exp + 1
								}
								rn++
							}
							d1_hi, d1_lo := chol_prod_terms(-r_norm, s1_hi.m, s1_hi.exp)
							d2_hi, d2_lo := chol_prod_terms(-r_norm, s1_lo.m, s1_lo.exp)
							d3_hi, d3_lo := chol_prod_terms(-r_norm, s2_hi.m, s2_hi.exp)
							d4_hi, d4_lo := chol_prod_terms(-r_norm, s2_lo.m, s2_lo.exp)
							e1_hi, e1_lo := chol_prod_terms(-adj, s1_hi.m, s1_hi.exp)
							e2_hi, e2_lo := chol_prod_terms(-adj, s1_lo.m, s1_lo.exp)
							e3_hi, e3_lo := chol_prod_terms(-adj, s2_hi.m, s2_hi.exp)
							e4_hi, e4_lo := chol_prod_terms(-adj, s2_lo.m, s2_lo.exp)
							m_adds := [d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi, d4_lo, d4_hi,
								e1_lo, e1_hi, e2_lo, e2_hi, e3_lo, e3_hi, e4_lo, e4_hi]!
							for t in m_adds {
								if t.m == 0.0 {
									continue
								}
								mut cur := t
								mut out := 0
								for idx := 0; idx < rn; idx++ {
									hi, lo := chol_term_two_sum(cur, rbuf[idx])
									if lo.m != 0.0 {
										rbuf[out] = lo
										out++
									}
									cur = hi
								}
								if cur.m != 0.0 {
									rbuf[out] = cur
									out++
								}
								rn = out
							}
							if rn > 1 {
								mut cq := rbuf[rn - 1]
								mut bottom := rn - 1
								for idx := rn - 2; idx >= 0; idx-- {
									hi, lo := chol_term_two_sum(cq, rbuf[idx])
									if lo.m != 0.0 {
										rbuf[bottom] = hi
										bottom--
										cq = lo
									} else {
										cq = hi
									}
								}
								rbuf[bottom] = cq
								mut top := 0
								for idx := bottom + 1; idx < rn; idx++ {
									hi, lo := chol_term_two_sum(rbuf[idx], cq)
									if lo.m != 0.0 {
										rbuf[top] = lo
										top++
									}
									cq = hi
								}
								if cq.m != 0.0 {
									rbuf[top] = cq
									top++
								}
								rn = top
							}
							sm := if rn == 0 {
								0
							} else if rbuf[rn - 1].m > 0.0 {
								1
							} else {
								-1
							}
							is_odd := (math.f64_bits(r_norm) & u64(1)) == 1
							if (s0 > 0 && (sm > 0 || (sm == 0 && is_odd)))
								|| (s0 < 0 && (sm < 0 || (sm == 0 && is_odd))) {
								r_cand = adj
							}
						}
					}
				}
				fused_mean = r_cand
			}
		}
		if fused_mean == 0.0 {
			fused_mean = 0.0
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

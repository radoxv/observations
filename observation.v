// Typed physical Observation[T] and scalar unit conversion preserving uncertainty physics.
module observations

import math
import time
import base.errors
import kernels.units
import observations.provenance
import observations.quality
import observations.uncertainty

fn map_provenance_err(err IError, is_estimate bool) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return match c {
		provenance.err_clock_domain_mismatch {
			errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
		}
		provenance.err_future_sample {
			errors.new_literal(err_future_observation, .invalid_input, 'observation timestamp is in the future')
		}
		provenance.err_invalid_limit {
			errors.new_literal(err_invalid_limit, .invalid_input, 'max_age cannot be negative')
		}
		provenance.err_stale_sample {
			errors.new_literal(err_stale_observation, .timeout, 'observation is stale')
		}
		provenance.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'observation age overflow')
		}
		else {
			if is_estimate {
				errors.new_literal(err_invalid_estimate, .invalid_input, 'invalid estimate timestamp')
			} else {
				errors.new_literal(err_invalid_observation, .invalid_input, 'invalid observation timestamp')
			}
		}
	}
}

fn map_unc_err(err IError) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return match c {
		uncertainty.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'uncertainty overflow')
		}
		uncertainty.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite uncertainty')
		}
		else {
			errors.new_literal(err_invalid_uncertainty, .invalid_input, 'invalid uncertainty')
		}
	}
}

fn validate_payload[T](value T, unit units.Unit) ! {
	$if T is f32 {
		if !math.is_finite(f64(value)) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'f32 observation value must be finite')
		}
	} $else $if T is f64 {
		if !math.is_finite(value) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'f64 observation value must be finite')
		}
	} $else $if T is units.Quantity {
		if !value.is_valid() {
			return errors.new_literal(err_invalid_unit, .invalid_input, 'quantity payload must be valid')
		}
		if !math.is_finite(value.value()) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'quantity payload value must be finite')
		}
		vu := value.unit()
		if !vu.dimension().equals(unit.dimension()) || vu.scale() != unit.scale()
			|| vu.offset() != unit.offset() {
			return errors.new_literal(err_unit_mismatch, .invalid_input, 'quantity payload unit must exactly match observation unit')
		}
	}
}

fn validate_scalar_unc[T](unc uncertainty.Uncertainty) ! {
	if !unc.is_valid() {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'uncertainty must be valid')
	}
	$if T is f32 || T is f64 || T is i8 || T is i16 || T is i32 || T is i64 || T is int || T is u8 || T is u16 || T is u32 || T is u64 || T is usize || T is isize || T is bool || T is units.Quantity {
		if unc.dim() != 1 {
			return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'scalar payload requires 1-dimensional uncertainty')
		}
	}
}

struct ObsTerm {
	m   f64
	exp int
}

struct ObsDD {
	hi  f64
	lo  f64
	exp int
}

@[inline]
fn obs_term_from_scaled(val f64, exp int) ObsTerm {
	if val == 0.0 {
		return ObsTerm{}
	}
	m, e := math.frexp(val)
	return ObsTerm{
		m:   m
		exp: exp + e
	}
}

@[inline]
fn obs_term_two_sum(a ObsTerm, b ObsTerm) (ObsTerm, ObsTerm) {
	if a.m == 0.0 {
		return b, ObsTerm{}
	}
	if b.m == 0.0 {
		return a, ObsTerm{}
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
	hi := if s == 0.0 { ObsTerm{} } else { obs_term_from_scaled(s, x.exp) }
	lo := if err == 0.0 { ObsTerm{} } else { obs_term_from_scaled(err, x.exp) }
	if hi.m == 0.0 {
		return lo, ObsTerm{}
	}
	return hi, lo
}

@[inline]
fn obs_prod_terms(a f64, b f64) (ObsTerm, ObsTerm) {
	if a == 0.0 || b == 0.0 {
		return ObsTerm{}, ObsTerm{}
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	p := ma * mb
	e := math.fma(ma, mb, -p)
	exp := ea + eb
	return obs_term_from_scaled(p, exp), obs_term_from_scaled(e, exp)
}

@[inline]
fn obs_prod_terms_exp(a f64, b f64, extra_exp int) (ObsTerm, ObsTerm) {
	if a == 0.0 || b == 0.0 {
		return ObsTerm{}, ObsTerm{}
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	p := ma * mb
	e := math.fma(ma, mb, -p)
	exp := ea + eb + extra_exp
	return obs_term_from_scaled(p, exp), obs_term_from_scaled(e, exp)
}

fn obs_reduce_terms(in_terms [12]ObsTerm, in_n int) (ObsTerm, ObsTerm, int) {
	mut buf := [16]ObsTerm{}
	mut n := 0
	for k := 0; k < in_n; k++ {
		x := in_terms[k]
		if x.m == 0.0 {
			continue
		}
		mut q := x
		mut out := 0
		for i := 0; i < n; i++ {
			hi, lo := obs_term_two_sum(q, buf[i])
			if lo.m != 0.0 {
				buf[out] = lo
				out++
			}
			q = hi
		}
		if q.m != 0.0 {
			buf[out] = q
			out++
		}
		n = out
	}
	if n > 1 {
		mut q := buf[n - 1]
		mut bottom := n - 1
		for i := n - 2; i >= 0; i-- {
			hi, lo := obs_term_two_sum(q, buf[i])
			if lo.m != 0.0 {
				buf[bottom] = hi
				bottom--
				q = lo
			} else {
				q = hi
			}
		}
		buf[bottom] = q
		mut top_idx := 0
		for i := bottom + 1; i < n; i++ {
			hi, lo := obs_term_two_sum(buf[i], q)
			if lo.m != 0.0 {
				buf[top_idx] = lo
				top_idx++
			}
			q = hi
		}
		if q.m != 0.0 {
			buf[top_idx] = q
			top_idx++
		}
		n = top_idx
	}
	if n == 0 {
		return ObsTerm{}, ObsTerm{}, 0
	}
	if n == 1 {
		return buf[0], ObsTerm{}, 1
	}
	return buf[n - 1], buf[n - 2], n
}

@[inline]
fn obs_dd_norm(hi f64, lo f64, exp int) ObsDD {
	if hi == 0.0 && lo == 0.0 {
		return ObsDD{}
	}
	s := hi + lo
	if s == 0.0 {
		return ObsDD{}
	}
	ah := if hi < 0.0 { -hi } else { hi }
	al := if lo < 0.0 { -lo } else { lo }
	e := if ah >= al { lo - (s - hi) } else { hi - (s - lo) }
	mh, sh := math.frexp(s)
	ml := math.ldexp(e, -sh)
	return ObsDD{
		hi:  mh
		lo:  ml
		exp: exp + sh
	}
}

@[inline]
fn obs_dd_from_f64(x f64) ObsDD {
	if x == 0.0 {
		return ObsDD{}
	}
	m, e := math.frexp(x)
	return ObsDD{
		hi:  m
		lo:  0.0
		exp: e
	}
}

@[inline]
fn obs_dd_mul(a ObsDD, b ObsDD) ObsDD {
	if a.hi == 0.0 || b.hi == 0.0 {
		return ObsDD{}
	}
	ph := a.hi * b.hi
	pl := math.fma(a.hi, b.hi, -ph)
	return obs_dd_norm(ph, pl + a.hi * b.lo + a.lo * b.hi, a.exp + b.exp)
}

@[inline]
fn obs_dd_div(a ObsDD, b ObsDD) ObsDD {
	if a.hi == 0.0 {
		return ObsDD{}
	}
	q1 := a.hi / b.hi
	ph := q1 * b.hi
	pl := math.fma(q1, b.hi, -ph)
	r1 := a.hi - ph
	r2 := (a.lo - pl) - q1 * b.lo
	q2 := (r1 + r2) / b.hi
	return obs_dd_norm(q1, q2, a.exp - b.exp)
}

fn obs_dd_to_f64_exact(a ObsDD) f64 {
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

fn obs_exact_sign_residual(val f64, src_scale f64, src_off f64, dst_off f64, r f64, dst_scale f64) int {
	p_hi, p_lo := obs_prod_terms(val, src_scale)
	rt_hi, rt_lo := obs_prod_terms(-r, dst_scale)
	terms := [p_lo, p_hi, obs_term_from_scaled(src_off, 0), obs_term_from_scaled(-dst_off, 0),
		rt_lo, rt_hi, ObsTerm{}, ObsTerm{}, ObsTerm{}, ObsTerm{}, ObsTerm{}, ObsTerm{}]!
	top, _, n := obs_reduce_terms(terms, 6)
	if n == 0 {
		return 0
	}
	return if top.m > 0.0 { 1 } else { -1 }
}

// Exact sign of 2*(val*src_scale + src_off - dst_off) - (r + adj)*dst_scale without forming r + adj.
fn obs_exact_sign_midpoint(val f64, src_scale f64, src_off f64, dst_off f64, r f64, adj f64, dst_scale f64) int {
	p_hi, p_lo := obs_prod_terms_exp(val, src_scale, 1)
	r_hi, r_lo := obs_prod_terms(-r, dst_scale)
	a_hi, a_lo := obs_prod_terms(-adj, dst_scale)
	terms := [p_lo, p_hi, obs_term_from_scaled(src_off, 1), obs_term_from_scaled(-dst_off, 1),
		r_lo, r_hi, a_lo, a_hi, ObsTerm{}, ObsTerm{}, ObsTerm{}, ObsTerm{}]!
	top, _, n := obs_reduce_terms(terms, 8)
	if n == 0 {
		return 0
	}
	return if top.m > 0.0 { 1 } else { -1 }
}

// Exact sign of 2*val*src_scale^p - (r + adj)*dst_scale^p (p in {1, 2}) for 0.5-ULP rounding.
fn obs_scale_ratio_sign_midpoint(val f64, src_scale f64, dst_scale f64, power int, r f64, adj f64) int {
	if power == 1 {
		p_hi, p_lo := obs_prod_terms_exp(val, src_scale, 1)
		r_hi, r_lo := obs_prod_terms(-r, dst_scale)
		a_hi, a_lo := obs_prod_terms(-adj, dst_scale)
		terms := [p_lo, p_hi, r_lo, r_hi, a_lo, a_hi, ObsTerm{}, ObsTerm{}, ObsTerm{}, ObsTerm{},
			ObsTerm{}, ObsTerm{}]!
		top, _, n := obs_reduce_terms(terms, 6)
		if n == 0 {
			return 0
		}
		return if top.m > 0.0 { 1 } else { -1 }
	}
	s2_hi, s2_lo := obs_prod_terms(src_scale, src_scale)
	d2_hi, d2_lo := obs_prod_terms(dst_scale, dst_scale)
	v1_hi, v1_lo := obs_prod_terms_exp(val, s2_hi.m, s2_hi.exp + 1)
	v2_hi, v2_lo := obs_prod_terms_exp(val, s2_lo.m, s2_lo.exp + 1)
	r1_hi, r1_lo := obs_prod_terms_exp(-r, d2_hi.m, d2_hi.exp)
	r2_hi, r2_lo := obs_prod_terms_exp(-r, d2_lo.m, d2_lo.exp)
	a1_hi, a1_lo := obs_prod_terms_exp(-adj, d2_hi.m, d2_hi.exp)
	a2_hi, a2_lo := obs_prod_terms_exp(-adj, d2_lo.m, d2_lo.exp)
	terms := [v1_lo, v1_hi, v2_lo, v2_hi, r1_lo, r1_hi, r2_lo, r2_hi, a1_lo, a1_hi, a2_lo, a2_hi]!
	top, _, n := obs_reduce_terms(terms, 12)
	if n == 0 {
		return 0
	}
	return if top.m > 0.0 { 1 } else { -1 }
}

fn convert_scalar_unit_directed(val f64, src units.Unit, target units.Unit, dir int) !f64 {
	if !src.is_valid() || !target.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid unit in conversion')
	}
	if !src.dimension().equals(target.dimension()) {
		return errors.new_literal(err_unit_mismatch, .invalid_input, 'incompatible unit dimensions')
	}
	if !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in unit conversion')
	}
	if src.scale() == target.scale() && src.offset() == target.offset() {
		return val
	}
	p_hi, p_lo := obs_prod_terms(val, src.scale())
	terms := [p_lo, p_hi, obs_term_from_scaled(src.offset(), 0),
		obs_term_from_scaled(-target.offset(), 0), ObsTerm{}, ObsTerm{}, ObsTerm{}, ObsTerm{},
		ObsTerm{}, ObsTerm{}, ObsTerm{}, ObsTerm{}]!
	top, sec, n := obs_reduce_terms(terms, 4)
	if n == 0 {
		return 0.0
	}
	mut num_dd := ObsDD{
		hi:  top.m
		lo:  0.0
		exp: top.exp
	}
	if n >= 2 {
		diff := top.exp - sec.exp
		if diff <= 110 {
			num_dd = obs_dd_norm(top.m, math.ldexp(sec.m, -diff), top.exp)
		}
	}
	q_dd := obs_dd_div(num_dd, obs_dd_from_f64(target.scale()))
	mut res := obs_dd_to_f64_exact(q_dd)
	if !math.is_finite(res) {
		if dir == 0 {
			// Certify exact overflow midpoint +/-(max_f64 + 0.5*ULP(max_f64)) before rejecting
			// (a negative tail > 110 bits below top can pull exact value below the overflow tie).
			pos_ov := res > 0.0
			half_ulp := math.ldexp(1.0, 970)
			ov_hi, ov_lo := obs_prod_terms(if pos_ov { -math.max_f64 } else { math.max_f64 },
				target.scale())
			hu_hi, hu_lo := obs_prod_terms(if pos_ov { -half_ulp } else { half_ulp },
				target.scale())
			np_hi, np_lo := obs_prod_terms(val, src.scale())
			ov_terms := [np_lo, np_hi, obs_term_from_scaled(src.offset(), 0),
				obs_term_from_scaled(-target.offset(), 0), ov_lo, ov_hi, hu_lo, hu_hi, ObsTerm{},
				ObsTerm{}, ObsTerm{}, ObsTerm{}]!
			ov_top, _, ov_n := obs_reduce_terms(ov_terms, 8)
			if ov_n > 0 && ((pos_ov && ov_top.m < 0.0) || (!pos_ov && ov_top.m > 0.0)) {
				return if pos_ov { math.max_f64 } else { -math.max_f64 }
			}
		}
		return errors.new_literal(err_overflow, .invalid_input, 'unit conversion overflow')
	}
	sgn := obs_exact_sign_residual(val, src.scale(), src.offset(), target.offset(), res,
		target.scale())
	if dir != 0 {
		if dir < 0 && sgn < 0 {
			res = math.nextafter(if res == 0.0 { 0.0 } else { res }, math.inf(-1))
		} else if dir > 0 && sgn > 0 {
			res = math.nextafter(if res == 0.0 { 0.0 } else { res }, math.inf(1))
		}
		if !math.is_finite(res) {
			return errors.new_literal(err_overflow, .invalid_input, 'unit conversion overflow')
		}
		return res
	}
	if sgn != 0 {
		r_norm := if res == 0.0 { 0.0 } else { res }
		adj := math.nextafter(r_norm, if sgn > 0 { math.inf(1) } else { math.inf(-1) })
		if !math.is_finite(adj) {
			// res == +/-max_f64 and exact lies beyond it: compare exact against +/- (max_f64 + 0.5*ULP).
			half_ulp := math.ldexp(1.0, 970)
			ov_hi, ov_lo := obs_prod_terms(if sgn > 0 { -math.max_f64 } else { math.max_f64 },
				target.scale())
			hu_hi, hu_lo := obs_prod_terms(if sgn > 0 { -half_ulp } else { half_ulp },
				target.scale())
			np_hi, np_lo := obs_prod_terms(val, src.scale())
			ov_terms := [np_lo, np_hi, obs_term_from_scaled(src.offset(), 0),
				obs_term_from_scaled(-target.offset(), 0), ov_lo, ov_hi, hu_lo, hu_hi, ObsTerm{},
				ObsTerm{}, ObsTerm{}, ObsTerm{}]!
			ov_top, _, ov_n := obs_reduce_terms(ov_terms, 8)
			if ov_n == 0 || (sgn > 0 && ov_top.m > 0.0) || (sgn < 0 && ov_top.m < 0.0) {
				return errors.new_literal(err_overflow, .invalid_input, 'unit conversion overflow')
			}
			return res
		}
		sm := obs_exact_sign_midpoint(val, src.scale(), src.offset(), target.offset(),
			r_norm, adj, target.scale())
		is_odd := (math.f64_bits(r_norm) & u64(1)) == 1
		if (sgn > 0 && (sm > 0 || (sm == 0 && is_odd)))
			|| (sgn < 0 && (sm < 0 || (sm == 0 && is_odd))) {
			res = adj
		}
	}
	return res
}

fn convert_scalar_unit(val f64, src units.Unit, target units.Unit) !f64 {
	return convert_scalar_unit_directed(val, src, target, 0)
}

fn scale_by_unit_ratio(val f64, src_scale f64, dst_scale f64, power int, reject_underflow bool) !f64 {
	if val == 0.0 {
		return 0.0
	}
	if src_scale == dst_scale {
		return val
	}
	v_dd := obs_dd_from_f64(val)
	s_dd := obs_dd_from_f64(src_scale)
	d_dd := obs_dd_from_f64(dst_scale)
	q_dd := if power == 1 {
		obs_dd_div(obs_dd_mul(v_dd, s_dd), d_dd)
	} else {
		obs_dd_div(obs_dd_mul(v_dd, obs_dd_mul(s_dd, s_dd)), obs_dd_mul(d_dd, d_dd))
	}
	mut scaled := obs_dd_to_f64_exact(q_dd)
	if !math.is_finite(scaled) {
		return errors.new_literal(err_overflow, .invalid_input, 'converted uncertainty overflow')
	}
	// Certify exact 0.5-ULP nearest-even rounding against exact expanded products,
	// eliminating subnormal/midpoint double rounding across all finite ratios.
	r_norm := if scaled == 0.0 { 0.0 } else { scaled }
	s0 := obs_scale_ratio_sign_midpoint(val, src_scale, dst_scale, power, r_norm, r_norm)
	if s0 != 0 {
		adj := math.nextafter(r_norm, if s0 > 0 { math.inf(1) } else { math.inf(-1) })
		if !math.is_finite(adj) {
			// Check exact threshold +/- (max_f64 + 2^970) via 2*num - 2*(+/-max_f64)*den - (+/-2^971)*den.
			ulpm := math.ldexp(1.0, 971)
			t_max := if s0 > 0 { math.max_f64 } else { -math.max_f64 }
			t_hu := if s0 > 0 { ulpm } else { -ulpm }
			mut ov_sgn := 0
			if power == 1 {
				p_hi, p_lo := obs_prod_terms_exp(val, src_scale, 1)
				m_hi, m_lo := obs_prod_terms_exp(-t_max, dst_scale, 1)
				u_hi, u_lo := obs_prod_terms(-t_hu, dst_scale)
				ov_terms := [p_lo, p_hi, m_lo, m_hi, u_lo, u_hi, ObsTerm{}, ObsTerm{}, ObsTerm{},
					ObsTerm{}, ObsTerm{}, ObsTerm{}]!
				ov_top, _, ov_n := obs_reduce_terms(ov_terms, 6)
				ov_sgn = if ov_n == 0 {
					0
				} else if ov_top.m > 0.0 {
					1
				} else {
					-1
				}
			} else {
				s2_hi, s2_lo := obs_prod_terms(src_scale, src_scale)
				d2_hi, d2_lo := obs_prod_terms(dst_scale, dst_scale)
				v1_hi, v1_lo := obs_prod_terms_exp(val, s2_hi.m, s2_hi.exp + 1)
				v2_hi, v2_lo := obs_prod_terms_exp(val, s2_lo.m, s2_lo.exp + 1)
				m1_hi, m1_lo := obs_prod_terms_exp(-t_max, d2_hi.m, d2_hi.exp + 1)
				m2_hi, m2_lo := obs_prod_terms_exp(-t_max, d2_lo.m, d2_lo.exp + 1)
				u1_hi, u1_lo := obs_prod_terms_exp(-t_hu, d2_hi.m, d2_hi.exp)
				u2_hi, u2_lo := obs_prod_terms_exp(-t_hu, d2_lo.m, d2_lo.exp)
				ov_terms := [v1_lo, v1_hi, v2_lo, v2_hi, m1_lo, m1_hi, m2_lo, m2_hi, u1_lo, u1_hi,
					u2_lo, u2_hi]!
				ov_top, _, ov_n := obs_reduce_terms(ov_terms, 12)
				ov_sgn = if ov_n == 0 {
					0
				} else if ov_top.m > 0.0 {
					1
				} else {
					-1
				}
			}
			if ov_sgn == 0 || (s0 > 0 && ov_sgn > 0) || (s0 < 0 && ov_sgn < 0) {
				return errors.new_literal(err_overflow, .invalid_input, 'converted uncertainty overflow')
			}
			return scaled
		}
		sm := obs_scale_ratio_sign_midpoint(val, src_scale, dst_scale, power, r_norm, adj)
		is_odd := (math.f64_bits(r_norm) & u64(1)) == 1
		if (s0 > 0 && (sm > 0 || (sm == 0 && is_odd)))
			|| (s0 < 0 && (sm < 0 || (sm == 0 && is_odd))) {
			scaled = adj
		}
	}
	if !math.is_finite(scaled) {
		return errors.new_literal(err_overflow, .invalid_input, 'converted uncertainty overflow')
	}
	if reject_underflow && scaled == 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'converted uncertainty underflowed to zero')
	}
	return scaled
}

fn convert_uncertainty_f64(unc uncertainty.Uncertainty, src_u units.Unit, target units.Unit) !uncertainty.Uncertainty {
	if !unc.is_valid() {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'uncertainty must be valid')
	}
	match unc.kind() {
		.scalar_std_dev {
			raw_std := unc.std_dev() or { return map_unc_err(err) }
			scaled := scale_by_unit_ratio(raw_std, src_u.scale(), target.scale(), 1, true)!
			return uncertainty.from_std_dev(scaled) or { return map_unc_err(err) }
		}
		.interval {
			iv := unc.interval() or { return map_unc_err(err) }
			lo_v := convert_scalar_unit_directed(iv.lower(), src_u, target, -1)!
			hi_v := convert_scalar_unit_directed(iv.upper(), src_u, target, 1)!
			next_iv := if lo_v <= hi_v {
				uncertainty.new_interval(lo_v, hi_v) or { return map_unc_err(err) }
			} else {
				uncertainty.new_interval(hi_v, lo_v) or { return map_unc_err(err) }
			}
			return uncertainty.from_interval(next_iv) or { return map_unc_err(err) }
		}
		.covariance {
			mut cov := unc.covariance_copy() or { return map_unc_err(err) }
			defer {
				cov.destroy()
			}
			if cov.dim() != 1 {
				return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'scalar unit conversion requires 1x1 covariance')
			}
			v0 := cov.variance_at(0) or { return map_unc_err(err) }
			sv := scale_by_unit_ratio(v0, src_u.scale(), target.scale(), 2, true)!
			mut sc := uncertainty.new_isotropic_covariance(1, sv) or { return map_unc_err(err) }
			defer {
				sc.destroy()
			}
			return uncertainty.from_covariance(sc) or { return map_unc_err(err) }
		}
		.unset {
			return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'unset uncertainty kind')
		}
	}
}

// Observation[T] pairs a typed measurement with mandatory source provenance,
// clock-domain SampleTime, physical Unit, Quality, absence-aware value flag,
// optional per-sample sequence number, and optional non-scalar Uncertainty.
// Single-owner of provenance and uncertainty; generic payload T is copied by value
// (shallow copy for pointer-bearing T). Call destroy() idempotently under -gc none.
pub struct Observation[T] {
	at      provenance.SampleTime
	u       units.Unit
	qual    quality.Quality
	has_val bool
	val     T
	has_unc bool
	has_seq bool
	seq_num u64
	valid   bool
mut:
	src provenance.Source
	unc uncertainty.Uncertainty
}

// new_observation constructs a present Observation[T] requiring qual.has_value().
// Clones source (caller retains ownership). Rejects NaN/Inf for f32/f64 and requires
// exact unit agreement (dimension, scale, offset) when T is kernels.units.Quantity.
pub fn new_observation[T](value T, source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Observation[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'observation unit must be valid')
	}
	if !source.is_valid() || !at.is_valid() || !qual.is_valid() || !qual.has_value() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'invalid observation source, timestamp, or quality')
	}
	validate_payload[T](value, unit)!
	return Observation[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: true
		val:     value
		has_unc: false
		has_seq: false
		seq_num: 0
		valid:   true
		src:     source.clone()
		unc:     uncertainty.Uncertainty{}
	}
}

// new_observation_with_uncertainty constructs a present Observation[T] with mandatory valid unc.
// For scalar payloads (f32, f64, i64, u64, int, bool, units.Quantity), requires unc.dim() == 1
// (rejects higher-dimensional covariance with err_invalid_uncertainty). Clones source and unc.
pub fn new_observation_with_uncertainty[T](value T, source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality, unc uncertainty.Uncertainty) !Observation[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'observation unit must be valid')
	}
	if !source.is_valid() || !at.is_valid() || !qual.is_valid() || !qual.has_value() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'invalid observation source, timestamp, or quality')
	}
	validate_payload[T](value, unit)!
	validate_scalar_unc[T](unc)!
	return Observation[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: true
		val:     value
		has_unc: true
		has_seq: false
		seq_num: 0
		valid:   true
		src:     source.clone()
		unc:     unc.clone()
	}
}

// new_absent_observation constructs an absent Observation[T] (.unknown or .bad quality).
// Never stores or returns a zero sentinel value; rejects qualities with has_value() == true.
pub fn new_absent_observation[T](source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Observation[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'observation unit must be valid')
	}
	if !source.is_valid() || !at.is_valid() || !qual.is_valid() || qual.has_value() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'absent observation requires valid source, timestamp, and non-value quality')
	}
	return Observation[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: false
		has_unc: false
		has_seq: false
		seq_num: 0
		valid:   true
		src:     source.clone()
		unc:     uncertainty.Uncertainty{}
	}
}

// is_valid reports whether o satisfies all Observation invariants: constructed, valid provenance,
// time, unit, quality, consistent has_val == qual.has_value(), and valid uncertainty if present.
pub fn (o Observation[T]) is_valid() bool {
	return o.valid && o.src.is_valid() && o.at.is_valid() && o.u.is_valid() && o.qual.is_valid()
		&& o.has_val == o.qual.has_value() && (!o.has_unc || o.unc.is_valid())
}

// sequence returns the optional per-sample sequence number (none distinguishes absent from 0).
pub fn (o Observation[T]) sequence() ?u64 {
	if !o.is_valid() || !o.has_seq {
		return none
	}
	return o.seq_num
}

// with_sequence returns an owned clone of o tagged with explicit per-sample sequence seq.
pub fn (o Observation[T]) with_sequence(seq u64) !Observation[T] {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	return Observation[T]{
		at:      o.at
		u:       o.u
		qual:    o.qual
		has_val: o.has_val
		val:     o.val
		has_unc: o.has_unc
		has_seq: true
		seq_num: seq
		valid:   true
		src:     o.src.clone()
		unc:     if o.has_unc { o.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// has_value reports whether o is valid and carries a present measurement payload.
pub fn (o Observation[T]) has_value() bool {
	return o.is_valid() && o.has_val
}

// has_uncertainty reports whether o is valid and carries an explicit Uncertainty.
pub fn (o Observation[T]) has_uncertainty() bool {
	return o.is_valid() && o.has_unc && o.unc.is_valid()
}

// value returns the measurement payload, or none if invalid or absent (never 0 for unknown).
pub fn (o Observation[T]) value() ?T {
	if !o.has_value() {
		return none
	}
	return o.val
}

// source_view returns a zero-allocation borrowed SourceView valid while o lives.
pub fn (o Observation[T]) source_view() provenance.SourceView {
	return o.src.view()
}

// sample_time returns the clock-domain-tagged SampleTime of o.
pub fn (o Observation[T]) sample_time() provenance.SampleTime {
	return o.at
}

// unit returns the physical Unit of o.
pub fn (o Observation[T]) unit() units.Unit {
	return o.u
}

// quality returns the Quality of o.
pub fn (o Observation[T]) quality() quality.Quality {
	return o.qual
}

// uncertainty_kind returns the attached UncertaintyKind, or none if no uncertainty is present.
pub fn (o Observation[T]) uncertainty_kind() ?uncertainty.UncertaintyKind {
	if !o.has_uncertainty() {
		return none
	}
	return o.unc.kind()
}

// uncertainty_copy returns an independent owned clone of o's Uncertainty (caller calls destroy()).
// Fails with err_uninitialized or err_invalid_uncertainty when absent.
pub fn (o Observation[T]) uncertainty_copy() !uncertainty.Uncertainty {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if !o.has_unc || !o.unc.is_valid() {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'observation has no uncertainty')
	}
	return o.unc.clone()
}

// age_at returns now - o.sample_time() within the same clock domain.
pub fn (o Observation[T]) age_at(now provenance.SampleTime) !time.Duration {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	age := o.at.age_at(now) or { return map_provenance_err(err, false) }
	return age
}

// is_fresh reports whether o's timestamp is within max_age of now in the same clock domain.
pub fn (o Observation[T]) is_fresh(now provenance.SampleTime, max_age time.Duration) !bool {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	fresh := o.at.is_fresh_at(now, max_age) or { return map_provenance_err(err, false) }
	return fresh
}

// require_value returns o's value if present and acceptable under usability policy.
pub fn (o Observation[T]) require_value(usability quality.UsabilityPolicy) !T {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if usability == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset usability policy')
	}
	if !o.has_val {
		return errors.new_literal(err_missing_value, .not_found, 'observation has no value')
	}
	usable := o.qual.is_usable(usability) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
	}
	if !usable {
		return errors.new_literal(err_unusable_quality, .invalid_input, 'observation quality is not usable under policy')
	}
	return o.val
}

// require_fresh returns o's value only when valid, present, nominal (.valid quality),
// in the same clock domain as now, non-future, and age <= max_age.
pub fn (o Observation[T]) require_fresh(now provenance.SampleTime, max_age time.Duration) !T {
	return o.require_fresh_with_policy(now, ReadPolicy{
		max_age:   max_age
		usability: .valid_only
	})
}

// require_fresh_with_policy returns o's value enforcing policy.usability and policy.max_age at now.
pub fn (o Observation[T]) require_fresh_with_policy(now provenance.SampleTime, policy ReadPolicy) !T {
	policy.validate()!
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if !now.is_valid() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'current timestamp must be valid')
	}
	if !o.at.same_domain(now) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
	}
	if !o.has_val {
		return errors.new_literal(err_missing_value, .not_found, 'observation has no value')
	}
	usable := o.qual.is_usable(policy.usability) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
	}
	if !usable {
		return errors.new_literal(err_unusable_quality, .invalid_input, 'observation quality is not usable under policy')
	}
	_ := o.at.require_fresh_at(now, policy.max_age) or { return map_provenance_err(err, false) }
	return o.val
}

// evaluate_freshness returns a cloned Observation[T] whose quality is downgraded via
// mark_stale(.expired) if age_at(now) > max_age (leaving .unknown/.bad unchanged).
pub fn (o Observation[T]) evaluate_freshness(now provenance.SampleTime, max_age time.Duration) !Observation[T] {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if i64(max_age) < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_age cannot be negative')
	}
	age := o.age_at(now)!
	next_qual := if age > max_age {
		o.qual.mark_stale(.expired) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_observation, .invalid_input, 'failed to mark stale')
		}
	} else {
		o.qual
	}
	return Observation[T]{
		at:      o.at
		u:       o.u
		qual:    next_qual
		has_val: o.has_val
		val:     o.val
		has_unc: o.has_unc
		has_seq: o.has_seq
		seq_num: o.seq_num
		valid:   true
		src:     o.src.clone()
		unc:     if o.has_unc { o.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// clone returns an owned copy of o (deep-clones source and uncertainty; copies payload T by value).
// Caller must call destroy() on the returned copy under -gc none.
pub fn (o Observation[T]) clone() Observation[T] {
	if !o.is_valid() {
		return Observation[T]{}
	}
	return Observation[T]{
		at:      o.at
		u:       o.u
		qual:    o.qual
		has_val: o.has_val
		val:     o.val
		has_unc: o.has_unc
		has_seq: o.has_seq
		seq_num: o.seq_num
		valid:   true
		src:     o.src.clone()
		unc:     if o.has_unc { o.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// destroy releases owned source and uncertainty storage idempotently under -gc none.
// Does not recursively destroy generic payload T.
pub fn (mut o Observation[T]) destroy() {
	o.src.destroy()
	o.unc.destroy()
	o = Observation[T]{}
}

// convert_observation_f64 converts a scalar Observation[f64] to a dimensionally compatible
// target Unit, preserving linear/affine offset physics for values and attached uncertainty.
pub fn convert_observation_f64(obs Observation[f64], target units.Unit) !Observation[f64] {
	if !obs.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if !target.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'target unit must be valid')
	}
	if !obs.u.dimension().equals(target.dimension()) {
		return errors.new_literal(err_unit_mismatch, .invalid_input, 'target unit dimension mismatch')
	}
	next_val := if obs.has_val {
		convert_scalar_unit(obs.val, obs.u, target)!
	} else {
		0.0
	}
	next_unc := if obs.has_unc {
		convert_uncertainty_f64(obs.unc, obs.u, target)!
	} else {
		uncertainty.Uncertainty{}
	}
	return Observation[f64]{
		at:      obs.at
		u:       target
		qual:    obs.qual
		has_val: obs.has_val
		val:     next_val
		has_unc: obs.has_unc
		has_seq: obs.has_seq
		seq_num: obs.seq_num
		valid:   true
		src:     obs.src.clone()
		unc:     next_unc
	}
}

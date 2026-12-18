// Deterministic canonical dyadic block-compensated scalar Gaussian inverse-variance
// fusion. Uses 106-bit Dekker double-double arithmetic with unbounded integer power-of-2
// scaling (frexp/ldexp) and an element-level canonical dyadic reduction tree unrolled
// in 64-element blocks so outputs are bit-for-bit invariant across arbitrary worker
// counts and unaligned chunk splits while resisting catastrophic cancellation and
// extreme dynamic range overflow/underflow.
module uncertainty

import math
import base.errors

// Canonical unrolled block size for fixed-size block-compensated reduction.
pub const scalar_fusion_block_size = 64

// Maximum dyadic carry-stack depth for contiguous ranges up to 2^62 elements.
const max_dyadic_stack_len = 128

// Maximum stack buffer size for exact non-overlapping 53-bit expansion merges
// across the full binary64 exponent span (with room for 2*N - r*D - adj*D).
const sf_max_exp_buf = 320
const sf_compress_trigger = 250

struct SfTerm {
	m   f64
	exp int
}

// ExpSum is an exact non-overlapping descending-exponent Shewchuk expansion.
// Up to 2 leading terms (106+ bits) live inline (0 heap allocations); additional
// non-overlapping tiers live in extra so arbitrary multi-tier cancellation preserves
// every residual bit without loss.
struct ExpSum {
	t0 SfTerm
	t1 SfTerm
mut:
	extra []SfTerm
}

fn (mut e ExpSum) destroy() {
	if e.extra.cap > 0 {
		unsafe { e.extra.free() }
	}
	e = ExpSum{}
}

// SfMantGroup accumulates all samples whose standard deviation sigma = mant * 2^e
// shares the exact odd mantissa mant in [1, 2^53 - 1]. Because 1 / (mant * 2^e)^2
// equals (1 / mant^2) * 2^{-2e}, numerator sum (x_i * 2^{-2e_i}) and denominator sum
// (2^{-2e_i}) are exact dyadic Shewchuk sums with ZERO repeating-fraction rounding
// before the single per-group division by mant^2 at finalization.
struct SfMantGroup {
	mant u64
mut:
	num ExpSum
	den ExpSum
}

fn (mut g SfMantGroup) destroy() {
	g.num.destroy()
	g.den.destroy()
	g = SfMantGroup{}
}

struct ScalarFusionNode {
	first_x      f64
	single_sigma f64
	pair_x       f64
	pair_sigma   f64
	all_same     bool
	is_single    bool
	is_pair      bool
	start        int
	level        int
mut:
	g0           SfMantGroup
	extra_groups []SfMantGroup // sorted strictly ascending by mant > g0.mant
}

fn sf_copy_exp_sum(e ExpSum) ExpSum {
	if e.extra.len == 0 {
		return ExpSum{
			t0: e.t0
			t1: e.t1
		}
	}
	mut cp := []SfTerm{len: e.extra.len, cap: e.extra.len}
	for i := 0; i < e.extra.len; i++ {
		cp[i] = e.extra[i]
	}
	return ExpSum{
		t0:    e.t0
		t1:    e.t1
		extra: cp
	}
}

fn sf_copy_mant_group(g SfMantGroup) SfMantGroup {
	return SfMantGroup{
		mant: g.mant
		num:  sf_copy_exp_sum(g.num)
		den:  sf_copy_exp_sum(g.den)
	}
}

fn (n ScalarFusionNode) clone_node() ScalarFusionNode {
	mut eg := []SfMantGroup{}
	if n.extra_groups.len > 0 {
		eg = []SfMantGroup{len: n.extra_groups.len, cap: n.extra_groups.len}
		for i := 0; i < n.extra_groups.len; i++ {
			eg[i] = sf_copy_mant_group(n.extra_groups[i])
		}
	}
	return ScalarFusionNode{
		first_x:      n.first_x
		single_sigma: n.single_sigma
		pair_x:       n.pair_x
		pair_sigma:   n.pair_sigma
		all_same:     n.all_same
		is_single:    n.is_single
		is_pair:      n.is_pair
		start:        n.start
		level:        n.level
		g0:           sf_copy_mant_group(n.g0)
		extra_groups: eg
	}
}

fn (mut n ScalarFusionNode) free_extra() {
	n.g0.destroy()
	for i := 0; i < n.extra_groups.len; i++ {
		n.extra_groups[i].destroy()
	}
	if n.extra_groups.cap > 0 {
		unsafe { n.extra_groups.free() }
	}
	n.extra_groups = []SfMantGroup{}
}

// ScalarFusionPart holds the maximal canonical dyadic subtrees produced by reducing
// a contiguous slice [start_index .. end_index) of independent scalar Gaussian estimates.
// Merging contiguous partitions in index order via finalize_scalar_gaussian_partitions
// yields bit-for-bit identical results to fuse_scalar_gaussian_batch regardless of
// worker count or split alignment.
// Single-owner heap container; call destroy() idempotently under -gc none.
pub struct ScalarFusionPart {
	start_idx int
	end_idx   int
	node_len  int
	valid     bool
mut:
	nodes []ScalarFusionNode
}

// is_valid reports whether p holds a validly constructed non-empty ScalarFusionPart.
pub fn (p ScalarFusionPart) is_valid() bool {
	return p.valid && p.start_idx >= 0 && p.end_idx > p.start_idx && p.node_len >= 1
		&& p.node_len <= p.nodes.len
}

// len returns the number of input estimates represented by p (0 if invalid).
pub fn (p ScalarFusionPart) len() int {
	if !p.is_valid() {
		return 0
	}
	return p.end_idx - p.start_idx
}

// start_index returns the inclusive global start index of p (-1 if invalid).
pub fn (p ScalarFusionPart) start_index() int {
	if !p.is_valid() {
		return -1
	}
	return p.start_idx
}

// end_index returns the exclusive global end index of p (-1 if invalid).
pub fn (p ScalarFusionPart) end_index() int {
	if !p.is_valid() {
		return -1
	}
	return p.end_idx
}

// clone returns an independent owned copy of p (caller must destroy() under -gc none).
pub fn (p ScalarFusionPart) clone() ScalarFusionPart {
	if !p.is_valid() {
		return ScalarFusionPart{}
	}
	mut copy_nodes := []ScalarFusionNode{len: p.node_len, cap: p.node_len}
	for i := 0; i < p.node_len; i++ {
		copy_nodes[i] = p.nodes[i].clone_node()
	}
	return ScalarFusionPart{
		start_idx: p.start_idx
		end_idx:   p.end_idx
		node_len:  p.node_len
		valid:     true
		nodes:     copy_nodes
	}
}

// destroy releases owned dyadic stack storage idempotently under -gc none.
pub fn (mut p ScalarFusionPart) destroy() {
	for i := 0; i < p.node_len && i < p.nodes.len; i++ {
		p.nodes[i].free_extra()
	}
	if p.nodes.cap > 0 {
		unsafe { p.nodes.free() }
	}
	p = ScalarFusionPart{}
}

@[inline]
fn sf_term_from_scaled(val f64, exp int) SfTerm {
	if val == 0.0 {
		return SfTerm{}
	}
	m, e := math.frexp(val)
	return SfTerm{
		m:   m
		exp: exp + e
	}
}

@[inline]
fn sf_term_two_sum(a SfTerm, b SfTerm) (SfTerm, SfTerm) {
	if a.m == 0.0 {
		return b, SfTerm{}
	}
	if b.m == 0.0 {
		return a, SfTerm{}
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
	hi := if s == 0.0 {
		SfTerm{}
	} else {
		sf_term_from_scaled(s, x.exp)
	}
	lo := if err == 0.0 {
		SfTerm{}
	} else {
		sf_term_from_scaled(err, x.exp)
	}
	if hi.m == 0.0 {
		return lo, SfTerm{}
	}
	return hi, lo
}

// Canonical exact Shewchuk ExpSum addition for signed numerators N = sum x_i / sigma_i^2.
// Preserves every non-zero residual bit across arbitrary multi-tier cancellation
// (e.g. [2^150, 2^96, 2^55, 8, -2^150, -2^96, -2^55, 0] -> exact 8). Consumes and frees a and b.
fn sf_exp_add_consume(mut a ExpSum, mut b ExpSum) ExpSum {
	if a.t0.m == 0.0 {
		out := b
		b = ExpSum{}
		a.destroy()
		return out
	}
	if b.t0.m == 0.0 {
		out := a
		a = ExpSum{}
		b.destroy()
		return out
	}
	// Zero-allocation fast path when both operands are single-term expansions.
	if a.t1.m == 0.0 && a.extra.len == 0 && b.t1.m == 0.0 && b.extra.len == 0 {
		hi, lo := sf_term_two_sum(a.t0, b.t0)
		return ExpSum{
			t0: hi
			t1: lo
		}
	}

	mut buf := [sf_max_exp_buf]SfTerm{}
	mut n := 0
	// Load a into buf in ascending exponent order (smallest first, largest last).
	for i := a.extra.len - 1; i >= 0; i-- {
		if a.extra[i].m != 0.0 {
			buf[n] = a.extra[i]
			n++
		}
	}
	if a.t1.m != 0.0 {
		buf[n] = a.t1
		n++
	}
	if a.t0.m != 0.0 {
		buf[n] = a.t0
		n++
	}
	// Collect b's terms in ascending order into a local stack array, then grow into buf.
	mut b_terms := [sf_max_exp_buf]SfTerm{}
	mut nb := 0
	for i := b.extra.len - 1; i >= 0; i-- {
		if b.extra[i].m != 0.0 {
			b_terms[nb] = b.extra[i]
			nb++
		}
	}
	if b.t1.m != 0.0 {
		b_terms[nb] = b.t1
		nb++
	}
	if b.t0.m != 0.0 {
		b_terms[nb] = b.t0
		nb++
	}
	a.destroy()
	b.destroy()

	for bi := 0; bi < nb; bi++ {
		mut q := b_terms[bi]
		mut out := 0
		for i := 0; i < n; i++ {
			hi, lo := sf_term_two_sum(q, buf[i])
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
		if n >= sf_compress_trigger {
			mut cq := buf[n - 1]
			mut bottom := n - 1
			for i := n - 2; i >= 0; i-- {
				hi, lo := sf_term_two_sum(cq, buf[i])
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
				hi, lo := sf_term_two_sum(buf[i], cq)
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
	}
	if n > 1 {
		mut cq := buf[n - 1]
		mut bottom := n - 1
		for i := n - 2; i >= 0; i-- {
			hi, lo := sf_term_two_sum(cq, buf[i])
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
			hi, lo := sf_term_two_sum(buf[i], cq)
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
		return ExpSum{}
	}
	if n == 1 {
		return ExpSum{
			t0: buf[0]
		}
	}
	if n == 2 {
		return ExpSum{
			t0: buf[1]
			t1: buf[0]
		}
	}
	mut ext := []SfTerm{len: n - 2, cap: n - 2}
	for i := 0; i < n - 2; i++ {
		ext[i] = buf[n - 3 - i]
	}
	return ExpSum{
		t0:    buf[n - 1]
		t1:    buf[n - 2]
		extra: ext
	}
}

@[inline]
fn sf_exp_to_chol_dd(e ExpSum) CholDD {
	if e.t0.m == 0.0 {
		return CholDD{}
	}
	mut lead := CholDD{
		hi:  e.t0.m
		lo:  0.0
		exp: e.t0.exp
	}
	if e.t1.m != 0.0 && lead.exp - e.t1.exp <= 115 {
		lead = chol_dd_add(lead, CholDD{
			hi:  e.t1.m
			lo:  0.0
			exp: e.t1.exp
		})
	}
	if e.extra.len > 0 && e.extra[0].m != 0.0 && lead.exp - e.extra[0].exp <= 115 {
		lead = chol_dd_add(lead, CholDD{
			hi:  e.extra[0].m
			lo:  0.0
			exp: e.extra[0].exp
		})
	}
	return lead
}

// Exact sign (-1, 0, +1) of num * 2^{num_shift} + (c1 + c2 + den_p2_sign * 2^{den_p2_exp}) * den
// via full-precision non-overlapping Shewchuk expansion (preserves arbitrarily deep sticky terms).
fn sf_exp_lincomb_sign(num ExpSum, den ExpSum, num_shift int, c1 f64, c2 f64, den_p2_sign int, den_p2_exp int) int {
	mut buf := [sf_max_exp_buf]SfTerm{}
	mut bn := 0
	// Helper closure-free inline insertion into buf with compression.
	num_total := (if num.t0.m != 0.0 { 1 } else { 0 }) + (if num.t1.m != 0.0 { 1 } else { 0 }) +
		num.extra.len
	for idx := 0; idx < num_total; idx++ {
		mut t := SfTerm{}
		if idx == 0 && num.t0.m != 0.0 {
			t = num.t0
		} else if (idx == 1 && num.t0.m != 0.0 && num.t1.m != 0.0)
			|| (idx == 0 && num.t0.m == 0.0 && num.t1.m != 0.0) {
			t = num.t1
		} else {
			off := idx - (if num.t0.m != 0.0 { 1 } else { 0 }) - (if num.t1.m != 0.0 {
				1
			} else {
				0
			})
			t = num.extra[off]
		}
		if t.m == 0.0 {
			continue
		}
		mut cur := SfTerm{
			m:   t.m
			exp: t.exp + num_shift
		}
		mut out := 0
		for i := 0; i < bn; i++ {
			hi, lo := sf_term_two_sum(cur, buf[i])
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
		if bn >= sf_compress_trigger {
			mut cq := buf[bn - 1]
			mut bottom := bn - 1
			for i := bn - 2; i >= 0; i-- {
				hi, lo := sf_term_two_sum(cq, buf[i])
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
			for i := bottom + 1; i < bn; i++ {
				hi, lo := sf_term_two_sum(buf[i], cq)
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
	den_total := (if den.t0.m != 0.0 { 1 } else { 0 }) + (if den.t1.m != 0.0 { 1 } else { 0 }) +
		den.extra.len
	for idx := 0; idx < den_total; idx++ {
		mut d := SfTerm{}
		if idx == 0 && den.t0.m != 0.0 {
			d = den.t0
		} else if (idx == 1 && den.t0.m != 0.0 && den.t1.m != 0.0)
			|| (idx == 0 && den.t0.m == 0.0 && den.t1.m != 0.0) {
			d = den.t1
		} else {
			off := idx - (if den.t0.m != 0.0 { 1 } else { 0 }) - (if den.t1.m != 0.0 {
				1
			} else {
				0
			})
			d = den.extra[off]
		}
		if d.m == 0.0 {
			continue
		}
		p1_hi, p1_lo := chol_prod_terms(c1, d.m, d.exp)
		p2_hi, p2_lo := chol_prod_terms(c2, d.m, d.exp)
		p3 := if den_p2_sign != 0 {
			SfTerm{
				m:   if den_p2_sign > 0 { d.m } else { -d.m }
				exp: d.exp + den_p2_exp
			}
		} else {
			SfTerm{}
		}
		adds := [
			SfTerm{
				m:   p1_lo.m
				exp: p1_lo.exp
			},
			SfTerm{
				m:   p1_hi.m
				exp: p1_hi.exp
			},
			SfTerm{
				m:   p2_lo.m
				exp: p2_lo.exp
			},
			SfTerm{
				m:   p2_hi.m
				exp: p2_hi.exp
			},
			p3,
		]!
		for a_term in adds {
			if a_term.m == 0.0 {
				continue
			}
			mut cur := a_term
			mut out := 0
			for i := 0; i < bn; i++ {
				hi, lo := sf_term_two_sum(cur, buf[i])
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
			if bn >= sf_compress_trigger {
				mut cq := buf[bn - 1]
				mut bottom := bn - 1
				for i := bn - 2; i >= 0; i-- {
					hi, lo := sf_term_two_sum(cq, buf[i])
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
				for i := bottom + 1; i < bn; i++ {
					hi, lo := sf_term_two_sum(buf[i], cq)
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
		for i := bn - 2; i >= 0; i-- {
			hi, lo := sf_term_two_sum(cq, buf[i])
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
		for i := bottom + 1; i < bn; i++ {
			hi, lo := sf_term_two_sum(buf[i], cq)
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
	if bn == 0 || buf[bn - 1].m == 0.0 {
		return 0
	}
	return if buf[bn - 1].m > 0.0 { 1 } else { -1 }
}

// Correctly-rounded binary64 quotient of exact Shewchuk expansions num / den (den > 0),
// certified by exact Shewchuk residual and 0.5-ULP midpoint comparison (preserves deep sticky bits).
fn sf_exact_exp_div_round(num ExpSum, den ExpSum) !f64 {
	if num.t0.m == 0.0 {
		return 0.0
	}
	q_dd := chol_dd_div(sf_exp_to_chol_dd(num), sf_exp_to_chol_dd(den))
	r := chol_dd_to_f64_exact(q_dd)
	if !math.is_finite(r) {
		sgn := if q_dd.hi < 0.0 { -1.0 } else { 1.0 }
		max_v := sgn * math.max_f64
		// Exact overflow threshold: |num / den| < max_f64 + 2^970 (tie rounds to even = Inf).
		ov_s := sf_exp_lincomb_sign(num, den, 1, -max_v, -max_v, if sgn > 0.0 { -1 } else { 1 },
			970)
		if (sgn > 0.0 && ov_s < 0) || (sgn < 0.0 && ov_s > 0) {
			return max_v
		}
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion mean')
	}
	err_s := sf_exp_lincomb_sign(num, den, 0, -r, 0.0, 0, 0)
	if err_s == 0 {
		return if r == 0.0 { 0.0 } else { r }
	}
	if (r == math.max_f64 && err_s > 0) || (r == -math.max_f64 && err_s < 0) {
		ov_s := sf_exp_lincomb_sign(num, den, 1, -r, -r, if err_s > 0 { -1 } else { 1 }, 970)
		if (err_s > 0 && ov_s < 0) || (err_s < 0 && ov_s > 0) {
			return r
		}
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion mean')
	}
	adj := math.nextafter(r, if err_s > 0 { math.inf(1) } else { math.inf(-1) })
	mid_s := sf_exp_lincomb_sign(num, den, 1, -r, -adj, 0, 0)
	if (err_s > 0 && mid_s > 0) || (err_s < 0 && mid_s < 0) {
		return if adj == 0.0 { 0.0 } else { adj }
	}
	if mid_s == 0 {
		r_norm := if r == 0.0 { 0.0 } else { r }
		if (math.f64_bits(r_norm) & u64(1)) == 1 {
			return if adj == 0.0 { 0.0 } else { adj }
		}
		return r_norm
	}
	return if r == 0.0 { 0.0 } else { r }
}

@[inline]
fn sf_make_leaf(x f64, sigma f64, global_idx int) ScalarFusionNode {
	_, mant, e := f64_exact_dyadic(sigma)
	shift := -2 * e
	num_exp := if x != 0.0 {
		ExpSum{
			t0: sf_term_from_scaled(x, shift)
		}
	} else {
		ExpSum{}
	}
	den_exp := ExpSum{
		t0: sf_term_from_scaled(1.0, shift)
	}
	return ScalarFusionNode{
		first_x:      x
		single_sigma: sigma
		all_same:     true
		is_single:    true
		start:        global_idx
		level:        0
		g0:           SfMantGroup{
			mant: mant
			num:  num_exp
			den:  den_exp
		}
	}
}

fn sf_merge_nodes_consume(mut left ScalarFusionNode, mut right ScalarFusionNode) ScalarFusionNode {
	is_pair := left.is_single && right.is_single
	all_same := left.all_same && right.all_same && left.first_x == right.first_x
	first_x := left.first_x
	single_sigma := if is_pair { left.single_sigma } else { 0.0 }
	pair_x := if is_pair { right.first_x } else { 0.0 }
	pair_sigma := if is_pair { right.single_sigma } else { 0.0 }
	start := left.start
	level := left.level + 1
	// Zero-allocation fast path when both operands have a single identical odd mantissa.
	if left.extra_groups.len == 0 && right.extra_groups.len == 0 {
		if left.g0.mant == right.g0.mant {
			merged_num := sf_exp_add_consume(mut left.g0.num, mut right.g0.num)
			merged_den := sf_exp_add_consume(mut left.g0.den, mut right.g0.den)
			m := left.g0.mant
			left.g0 = SfMantGroup{}
			right.g0 = SfMantGroup{}
			return ScalarFusionNode{
				first_x:      first_x
				single_sigma: single_sigma
				pair_x:       pair_x
				pair_sigma:   pair_sigma
				all_same:     all_same
				is_single:    false
				is_pair:      is_pair
				start:        start
				level:        level
				g0:           SfMantGroup{
					mant: m
					num:  merged_num
					den:  merged_den
				}
			}
		}
		mut eg := []SfMantGroup{len: 1, cap: 1}
		mut g0 := SfMantGroup{}
		if left.g0.mant < right.g0.mant {
			g0 = left.g0
			eg[0] = right.g0
		} else {
			g0 = right.g0
			eg[0] = left.g0
		}
		left.g0 = SfMantGroup{}
		right.g0 = SfMantGroup{}
		return ScalarFusionNode{
			first_x:      first_x
			single_sigma: single_sigma
			pair_x:       pair_x
			pair_sigma:   pair_sigma
			all_same:     all_same
			is_single:    false
			is_pair:      is_pair
			start:        start
			level:        level
			g0:           g0
			extra_groups: eg
		}
	}
	// Exact canonical sorted merge by ascending odd mantissa (consumes both nodes cleanly).
	ln := 1 + left.extra_groups.len
	rn := 1 + right.extra_groups.len
	mut li := 0
	mut ri := 0
	mut merged_len := 0
	for li < ln && ri < rn {
		lm := if li == 0 { left.g0.mant } else { left.extra_groups[li - 1].mant }
		rm := if ri == 0 { right.g0.mant } else { right.extra_groups[ri - 1].mant }
		if lm < rm {
			li++
		} else if rm < lm {
			ri++
		} else {
			li++
			ri++
		}
		merged_len++
	}
	merged_len += (ln - li) + (rn - ri)
	mut out_g0 := SfMantGroup{}
	mut out_eg := []SfMantGroup{}
	if merged_len > 1 {
		out_eg = []SfMantGroup{len: merged_len - 1, cap: merged_len - 1}
	}
	li = 0
	ri = 0
	mut oi := 0
	for li < ln || ri < rn {
		mut grp := SfMantGroup{}
		if li < ln && ri < rn {
			lm := if li == 0 { left.g0.mant } else { left.extra_groups[li - 1].mant }
			rm := if ri == 0 { right.g0.mant } else { right.extra_groups[ri - 1].mant }
			if lm < rm {
				if li == 0 {
					grp = left.g0
					left.g0 = SfMantGroup{}
				} else {
					grp = left.extra_groups[li - 1]
					left.extra_groups[li - 1] = SfMantGroup{}
				}
				li++
			} else if rm < lm {
				if ri == 0 {
					grp = right.g0
					right.g0 = SfMantGroup{}
				} else {
					grp = right.extra_groups[ri - 1]
					right.extra_groups[ri - 1] = SfMantGroup{}
				}
				ri++
			} else {
				mut l_num := if li == 0 { left.g0.num } else { left.extra_groups[li - 1].num }
				mut l_den := if li == 0 { left.g0.den } else { left.extra_groups[li - 1].den }
				mut r_num := if ri == 0 { right.g0.num } else { right.extra_groups[ri - 1].num }
				mut r_den := if ri == 0 { right.g0.den } else { right.extra_groups[ri - 1].den }
				if li == 0 {
					left.g0 = SfMantGroup{}
				} else {
					left.extra_groups[li - 1] = SfMantGroup{}
				}
				if ri == 0 {
					right.g0 = SfMantGroup{}
				} else {
					right.extra_groups[ri - 1] = SfMantGroup{}
				}
				grp = SfMantGroup{
					mant: lm
					num:  sf_exp_add_consume(mut l_num, mut r_num)
					den:  sf_exp_add_consume(mut l_den, mut r_den)
				}
				li++
				ri++
			}
		} else if li < ln {
			if li == 0 {
				grp = left.g0
				left.g0 = SfMantGroup{}
			} else {
				grp = left.extra_groups[li - 1]
				left.extra_groups[li - 1] = SfMantGroup{}
			}
			li++
		} else {
			if ri == 0 {
				grp = right.g0
				right.g0 = SfMantGroup{}
			} else {
				grp = right.extra_groups[ri - 1]
				right.extra_groups[ri - 1] = SfMantGroup{}
			}
			ri++
		}
		if oi == 0 {
			out_g0 = grp
		} else {
			out_eg[oi - 1] = grp
		}
		oi++
	}
	if left.extra_groups.cap > 0 {
		unsafe { left.extra_groups.free() }
	}
	if right.extra_groups.cap > 0 {
		unsafe { right.extra_groups.free() }
	}
	left.extra_groups = []SfMantGroup{}
	right.extra_groups = []SfMantGroup{}
	return ScalarFusionNode{
		first_x:      first_x
		single_sigma: single_sigma
		pair_x:       pair_x
		pair_sigma:   pair_sigma
		all_same:     all_same
		is_single:    false
		is_pair:      is_pair
		start:        start
		level:        level
		g0:           out_g0
		extra_groups: out_eg
	}
}

fn sf_stack_cap_for(n int) int {
	mut bits := 1
	mut v := n
	for v > 0 {
		bits++
		v >>= 1
	}
	cap := 2 * bits + 2
	return if cap > max_dyadic_stack_len { max_dyadic_stack_len } else { cap }
}

fn sf_push_dyadic(mut stack []ScalarFusionNode, stack_len int, node ScalarFusionNode) int {
	mut cur := node
	mut slen := stack_len
	for slen > 0 {
		top_idx := slen - 1
		if stack[top_idx].level == cur.level
			&& ((stack[top_idx].start >> stack[top_idx].level) & 1) == 0
			&& stack[top_idx].start + (1 << stack[top_idx].level) == cur.start {
			mut top := stack[top_idx]
			stack[top_idx] = ScalarFusionNode{}
			slen--
			cur = sf_merge_nodes_consume(mut top, mut cur)
		} else {
			break
		}
	}
	stack[slen] = cur
	return slen + 1
}

// Overflow-safe block-64 eligibility check (avoids i + 64 signed int overflow near max_int).
@[inline]
fn sf_can_use_block64(global_i int, i int, n int) bool {
	return (global_i & (scalar_fusion_block_size - 1)) == 0 && n - i >= scalar_fusion_block_size
}

// Reduces an aligned 64-element block [global_start .. global_start + 64) in the exact
// canonical 6-level dyadic binary tree topology, bit-identical to 64 individual leaf pushes.
fn sf_reduce_block64(means []f64, stds []f64, local_off int, global_start int) ScalarFusionNode {
	mut buf := [scalar_fusion_block_size]ScalarFusionNode{}
	for j := 0; j < scalar_fusion_block_size; j++ {
		buf[j] = sf_make_leaf(means[local_off + j], stds[local_off + j], global_start + j)
	}
	mut stride := scalar_fusion_block_size / 2
	for stride >= 1 {
		for j := 0; j < stride; j++ {
			mut l := buf[2 * j]
			mut r := buf[2 * j + 1]
			buf[2 * j] = ScalarFusionNode{}
			buf[2 * j + 1] = ScalarFusionNode{}
			buf[j] = sf_merge_nodes_consume(mut l, mut r)
		}
		stride >>= 1
	}
	return buf[0]
}

fn sf_validate_arrays(means []f64, stds []f64) ! {
	if means.len != stds.len {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'means and stds slice length mismatch')
	}
	if means.len == 0 {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'scalar Gaussian batch fusion requires at least one estimate')
	}
	for i := 0; i < means.len; i++ {
		if !math.is_finite(means[i]) || !math.is_finite(stds[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'Gaussian fusion inputs must be finite')
		}
		if stds[i] < 0.0 {
			return errors.new_literal(err_negative_uncertainty, .invalid_input, 'standard deviation must be non-negative')
		}
		if stds[i] == 0.0 {
			return errors.new_literal(err_zero_variance, .invalid_input, 'Gaussian fusion requires strictly positive standard deviation')
		}
	}
}

struct SfRat {
mut:
	num PsdBigInt
	den PsdBigInt
	exp int
}

fn (mut r SfRat) destroy() {
	r.num.destroy()
	r.den.destroy()
	r.exp = 0
}

struct SfRatRed {
mut:
	num    PsdBigInt
	den_hi u64
	den_lo u64
	exp    int
}

fn (mut r SfRatRed) destroy() {
	r.num.destroy()
	r.den_hi = 0
	r.den_lo = 0
	r.exp = 0
}

@[inline]
fn sf_mul_u64_128(a u64, b u64) (u64, u64) {
	a0 := a & u64(0xffffffff)
	a1 := a >> 32
	b0 := b & u64(0xffffffff)
	b1 := b >> 32
	p0 := a0 * b0
	p1 := a0 * b1
	p2 := a1 * b0
	p3 := a1 * b1
	mid := (p0 >> 32) + (p1 & u64(0xffffffff)) + (p2 & u64(0xffffffff))
	lo := (p0 & u64(0xffffffff)) | (mid << 32)
	hi := p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
	return hi, lo
}

fn sf_u128_to_psd_bi(hi u64, lo u64) PsdBigInt {
	if hi == 0 && lo == 0 {
		return PsdBigInt{}
	}
	mut limbs := []u32{len: 4, cap: 4}
	limbs[0] = u32(lo & u64(0xffffffff))
	limbs[1] = u32(lo >> 32)
	limbs[2] = u32(hi & u64(0xffffffff))
	limbs[3] = u32(hi >> 32)
	psd_bi_trim(mut limbs)
	if limbs.len == 0 {
		unsafe { limbs.free() }
		return PsdBigInt{}
	}
	return PsdBigInt{
		neg:   false
		limbs: limbs
	}
}

@[inline]
fn sf_rat_red_den_lt(a SfRatRed, b SfRatRed) bool {
	if a.den_hi != b.den_hi {
		return a.den_hi < b.den_hi
	}
	return a.den_lo < b.den_lo
}

fn sf_sort_rat_red_by_den(mut arr []SfRatRed, n int) {
	if n <= 1 {
		return
	}
	// Iterative in-place heapsort by (den_hi, den_lo): O(n log n), zero heap allocations.
	mut start := n / 2
	mut end := n
	for end > 1 {
		if start > 0 {
			start--
		} else {
			end--
			tmp := arr[end]
			arr[end] = arr[0]
			arr[0] = tmp
		}
		mut root := start
		for 2 * root + 1 < end {
			mut child := 2 * root + 1
			if child + 1 < end && sf_rat_red_den_lt(arr[child], arr[child + 1]) {
				child++
			}
			if sf_rat_red_den_lt(arr[root], arr[child]) {
				tmp := arr[root]
				arr[root] = arr[child]
				arr[child] = tmp
				root = child
			} else {
				break
			}
		}
	}
}

fn sf_make_rat_red(mut num_bi PsdBigInt, num_e int, mant u64) SfRatRed {
	if num_bi.limbs.len == 0 {
		num_bi.destroy()
		return SfRatRed{}
	}
	mut m1 := mant
	mut m2 := mant
	if mant > 1 {
		g1 := cf_gcd_u64(psd_bi_mod_u64(num_bi.limbs, mant), mant)
		if g1 > 1 {
			psd_bi_div_u64_exact(mut num_bi, g1)
			m1 = mant / g1
		}
		g2 := cf_gcd_u64(psd_bi_mod_u64(num_bi.limbs, mant), mant)
		if g2 > 1 {
			psd_bi_div_u64_exact(mut num_bi, g2)
			m2 = mant / g2
		}
	}
	den_hi, den_lo := sf_mul_u64_128(m1, m2)
	out := SfRatRed{
		num:    num_bi
		den_hi: den_hi
		den_lo: den_lo
		exp:    num_e
	}
	num_bi = PsdBigInt{}
	return out
}

fn sf_psd_bi_add_scaled_consume(mut a PsdBigInt, exp_a int, mut b PsdBigInt, exp_b int) (PsdBigInt, int) {
	if a.limbs.len == 0 {
		a.destroy()
		out := b
		b = PsdBigInt{}
		return out, exp_b
	}
	if b.limbs.len == 0 {
		b.destroy()
		out := a
		a = PsdBigInt{}
		return out, exp_a
	}
	min_e := if exp_a <= exp_b { exp_a } else { exp_b }
	mut sum := PsdBigInt{}
	if exp_a == exp_b {
		sum = psd_bi_add(a, b)
	} else if exp_a > exp_b {
		sl := psd_bi_shl_limbs(a.limbs, exp_a - exp_b)
		mut sa := PsdBigInt{
			neg:   a.neg
			limbs: sl
		}
		sum = psd_bi_add(sa, b)
		sa.destroy()
	} else {
		sl := psd_bi_shl_limbs(b.limbs, exp_b - exp_a)
		mut sb := PsdBigInt{
			neg:   b.neg
			limbs: sl
		}
		sum = psd_bi_add(a, sb)
		sb.destroy()
	}
	a.destroy()
	b.destroy()
	if sum.limbs.len == 0 {
		sum.destroy()
		return PsdBigInt{}, 0
	}
	tz := psd_bi_strip_tz(mut sum)
	return sum, min_e + tz
}

fn sf_reduce_and_sum_rats(mut red []SfRatRed, n_red int) SfRat {
	if n_red == 0 {
		return SfRat{}
	}
	sf_sort_rat_red_by_den(mut red, n_red)
	mut items := []SfRat{len: n_red, cap: n_red}
	mut n_items := 0
	defer {
		for idx := 0; idx < items.len; idx++ {
			items[idx].destroy()
		}
		unsafe { items.free() }
	}
	mut i := 0
	for i < n_red {
		dhi := red[i].den_hi
		dlo := red[i].den_lo
		mut acc_num := red[i].num
		mut acc_exp := red[i].exp
		red[i].num = PsdBigInt{}
		i++
		for i < n_red && red[i].den_hi == dhi && red[i].den_lo == dlo {
			mut nxt := red[i].num
			nxt_e := red[i].exp
			red[i].num = PsdBigInt{}
			acc_num, acc_exp = sf_psd_bi_add_scaled_consume(mut acc_num, acc_exp, mut
				nxt, nxt_e)
			i++
		}
		if acc_num.limbs.len == 0 {
			acc_num.destroy()
			continue
		}
		items[n_items] = SfRat{
			num: acc_num
			den: sf_u128_to_psd_bi(dhi, dlo)
			exp: acc_exp
		}
		n_items++
	}
	if n_items == 0 {
		return SfRat{}
	}
	for n_items > 1 {
		mut next_n := 0
		mut k := 0
		for k + 1 < n_items {
			mut left := items[k]
			mut right := items[k + 1]
			items[k] = SfRat{}
			items[k + 1] = SfRat{}
			items[next_n] = sf_rat_add_consume(mut left, mut right)
			next_n++
			k += 2
		}
		if k < n_items {
			items[next_n] = items[k]
			items[k] = SfRat{}
			next_n++
		}
		n_items = next_n
	}
	out := items[0]
	items[0] = SfRat{}
	return out
}

fn sf_exp_to_psd_bi(e ExpSum) (PsdBigInt, int) {
	cnt := (if e.t0.m != 0.0 { 1 } else { 0 }) + (if e.t1.m != 0.0 { 1 } else { 0 }) + e.extra.len
	if cnt == 0 {
		return PsdBigInt{}, 0
	}
	mut has_min := false
	mut min_e := 0
	for idx := 0; idx < cnt; idx++ {
		mut t := SfTerm{}
		if idx == 0 && e.t0.m != 0.0 {
			t = e.t0
		} else if (idx == 1 && e.t0.m != 0.0 && e.t1.m != 0.0)
			|| (idx == 0 && e.t0.m == 0.0 && e.t1.m != 0.0) {
			t = e.t1
		} else {
			off := idx - (if e.t0.m != 0.0 { 1 } else { 0 }) - (if e.t1.m != 0.0 { 1 } else { 0 })
			t = e.extra[off]
		}
		if t.m == 0.0 {
			continue
		}
		_, mant, me := f64_exact_dyadic(t.m)
		if mant != 0 {
			te := t.exp + me
			if !has_min || te < min_e {
				min_e = te
				has_min = true
			}
		}
	}
	if !has_min {
		return PsdBigInt{}, 0
	}
	mut acc := PsdBigInt{}
	for idx := 0; idx < cnt; idx++ {
		mut t := SfTerm{}
		if idx == 0 && e.t0.m != 0.0 {
			t = e.t0
		} else if (idx == 1 && e.t0.m != 0.0 && e.t1.m != 0.0)
			|| (idx == 0 && e.t0.m == 0.0 && e.t1.m != 0.0) {
			t = e.t1
		} else {
			off := idx - (if e.t0.m != 0.0 { 1 } else { 0 }) - (if e.t1.m != 0.0 { 1 } else { 0 })
			t = e.extra[off]
		}
		if t.m == 0.0 {
			continue
		}
		neg, mant, me := f64_exact_dyadic(t.m)
		if mant == 0 {
			continue
		}
		mut base_bi := psd_bi_from_u64(mant, neg)
		sh := (t.exp + me) - min_e
		mut next_acc := PsdBigInt{}
		if sh > 0 {
			sl := psd_bi_shl_limbs(base_bi.limbs, sh)
			base_bi.destroy()
			mut shifted := PsdBigInt{
				neg:   neg
				limbs: sl
			}
			next_acc = psd_bi_add(acc, shifted)
			shifted.destroy()
		} else {
			next_acc = psd_bi_add(acc, base_bi)
			base_bi.destroy()
		}
		acc.destroy()
		acc = next_acc
	}
	if acc.limbs.len == 0 {
		acc.destroy()
		return PsdBigInt{}, 0
	}
	tz := psd_bi_strip_tz(mut acc)
	return acc, min_e + tz
}

fn sf_rat_add_consume(mut a SfRat, mut b SfRat) SfRat {
	if a.num.limbs.len == 0 {
		a.destroy()
		out := b
		b = SfRat{}
		return out
	}
	if b.num.limbs.len == 0 {
		b.destroy()
		out := a
		a = SfRat{}
		return out
	}
	mut t1 := psd_bi_mul(a.num, b.den)
	mut t2 := psd_bi_mul(b.num, a.den)
	min_e := if a.exp <= b.exp { a.exp } else { b.exp }
	mut sum := PsdBigInt{}
	if a.exp == b.exp {
		sum = psd_bi_add(t1, t2)
	} else if a.exp > b.exp {
		sl := psd_bi_shl_limbs(t1.limbs, a.exp - b.exp)
		mut s1 := PsdBigInt{
			neg:   t1.neg
			limbs: sl
		}
		sum = psd_bi_add(s1, t2)
		s1.destroy()
	} else {
		sl := psd_bi_shl_limbs(t2.limbs, b.exp - a.exp)
		mut s2 := PsdBigInt{
			neg:   t2.neg
			limbs: sl
		}
		sum = psd_bi_add(t1, s2)
		s2.destroy()
	}
	t1.destroy()
	t2.destroy()
	if sum.limbs.len == 0 {
		sum.destroy()
		a.destroy()
		b.destroy()
		return SfRat{}
	}
	tz := psd_bi_strip_tz(mut sum)
	den := psd_bi_mul(a.den, b.den)
	a.destroy()
	b.destroy()
	return SfRat{
		num: sum
		den: den
		exp: min_e + tz
	}
}

fn sf_sum_groups_exact(cur ScalarFusionNode, is_den bool) SfRat {
	total_groups := 1 + cur.extra_groups.len
	mut red := []SfRatRed{len: total_groups, cap: total_groups}
	mut n_red := 0
	defer {
		for idx := 0; idx < red.len; idx++ {
			red[idx].destroy()
		}
		unsafe { red.free() }
	}
	for gi := 0; gi < total_groups; gi++ {
		grp := if gi == 0 { cur.g0 } else { cur.extra_groups[gi - 1] }
		src := if is_den { grp.den } else { grp.num }
		if src.t0.m == 0.0 {
			continue
		}
		mut num_bi, num_e := sf_exp_to_psd_bi(src)
		if num_bi.limbs.len == 0 {
			num_bi.destroy()
			continue
		}
		red[n_red] = sf_make_rat_red(mut num_bi, num_e, grp.mant)
		n_red++
	}
	return sf_reduce_and_sum_rats(mut red, n_red)
}

// Evaluates exact sign of sum_g (2^num_shift * g.num + (c1 + c2 + den_p2) * g.den) / mant_g^2.
// Fast O(G) stack-only Shewchuk filter eliminates every group with zero residual and resolves
// immediately whenever all surviving groups share the same sign (zero PsdBigInt work on exact
// groupwise midpoint ties or uniform-sign checks). Mixed-sign survivors use reduced-denominator
// deduplication + Karatsuba binary tree.
fn sf_groups_lincomb_sign(cur ScalarFusionNode, num_shift int, c1 f64, c2 f64, den_p2_sign int, den_p2_exp int) int {
	total_groups := 1 + cur.extra_groups.len
	mut has_pos := false
	mut has_neg := false
	mut nz_count := 0
	for gi := 0; gi < total_groups; gi++ {
		grp := if gi == 0 { cur.g0 } else { cur.extra_groups[gi - 1] }
		s := sf_exp_lincomb_sign(grp.num, grp.den, num_shift, c1, c2, den_p2_sign, den_p2_exp)
		if s > 0 {
			has_pos = true
			nz_count++
		} else if s < 0 {
			has_neg = true
			nz_count++
		}
	}
	if nz_count == 0 {
		return 0
	}
	if has_pos && !has_neg {
		return 1
	}
	if has_neg && !has_pos {
		return -1
	}
	// Mixed-sign surviving groups: build exact coefficient C = c1 + c2 + den_p2_sign * 2^den_p2_exp.
	mut coeff_bi := PsdBigInt{}
	mut coeff_exp := 0
	if c1 != 0.0 {
		n1, m1, e1 := f64_exact_dyadic(c1)
		mut b1 := psd_bi_from_u64(m1, n1)
		coeff_bi, coeff_exp = sf_psd_bi_add_scaled_consume(mut coeff_bi, coeff_exp, mut
			b1, e1)
	}
	if c2 != 0.0 {
		n2, m2, e2 := f64_exact_dyadic(c2)
		mut b2 := psd_bi_from_u64(m2, n2)
		coeff_bi, coeff_exp = sf_psd_bi_add_scaled_consume(mut coeff_bi, coeff_exp, mut
			b2, e2)
	}
	if den_p2_sign != 0 {
		mut b3 := psd_bi_from_u64(1, den_p2_sign < 0)
		coeff_bi, coeff_exp = sf_psd_bi_add_scaled_consume(mut coeff_bi, coeff_exp, mut
			b3, den_p2_exp)
	}
	defer {
		coeff_bi.destroy()
	}
	mut red := []SfRatRed{len: nz_count, cap: nz_count}
	mut n_red := 0
	defer {
		for idx := 0; idx < red.len; idx++ {
			red[idx].destroy()
		}
		unsafe { red.free() }
	}
	for gi := 0; gi < total_groups; gi++ {
		grp := if gi == 0 { cur.g0 } else { cur.extra_groups[gi - 1] }
		if sf_exp_lincomb_sign(grp.num, grp.den, num_shift, c1, c2, den_p2_sign, den_p2_exp) == 0 {
			continue
		}
		mut n_bi, n_e := sf_exp_to_psd_bi(grp.num)
		mut d_bi, d_e := sf_exp_to_psd_bi(grp.den)
		mut cd_bi := psd_bi_mul(coeff_bi, d_bi)
		d_bi.destroy()
		mut res_bi, res_e := sf_psd_bi_add_scaled_consume(mut n_bi, n_e + num_shift, mut
			cd_bi, coeff_exp + d_e)
		if res_bi.limbs.len == 0 {
			res_bi.destroy()
			continue
		}
		red[n_red] = sf_make_rat_red(mut res_bi, res_e, grp.mant)
		n_red++
	}
	mut total := sf_reduce_and_sum_rats(mut red, n_red)
	defer {
		total.destroy()
	}
	if total.num.limbs.len == 0 {
		return 0
	}
	return if total.num.neg { -1 } else { 1 }
}

// Certifies exact nearest-even binary64 rounding (and exact overflow boundary) for a
// high-accuracy candidate r (within << 0.5 ULP of the exact mean) using groupwise linear
// combination signs (avoids global denominator multiplication on exact midpoint ties).
fn sf_certify_candidate_exact(cur ScalarFusionNode, r f64, q_sign int) !f64 {
	if !math.is_finite(r) {
		max_v := if q_sign < 0 { -math.max_f64 } else { math.max_f64 }
		ov_s := sf_groups_lincomb_sign(cur, 1, -max_v, -max_v, if q_sign > 0 { -1 } else { 1 },
			970)
		if (q_sign > 0 && ov_s < 0) || (q_sign < 0 && ov_s > 0) {
			return max_v
		}
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion mean')
	}
	err_s := sf_groups_lincomb_sign(cur, 0, -r, 0.0, 0, 0)
	if err_s == 0 {
		return if r == 0.0 { 0.0 } else { r }
	}
	if (r == math.max_f64 && err_s > 0) || (r == -math.max_f64 && err_s < 0) {
		ov_s := sf_groups_lincomb_sign(cur, 1, -r, -r, if err_s > 0 { -1 } else { 1 },
			970)
		if (err_s > 0 && ov_s < 0) || (err_s < 0 && ov_s > 0) {
			return r
		}
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion mean')
	}
	adj := math.nextafter(r, if err_s > 0 { math.inf(1) } else { math.inf(-1) })
	mid_s := sf_groups_lincomb_sign(cur, 1, -r, -adj, 0, 0)
	if (err_s > 0 && mid_s > 0) || (err_s < 0 && mid_s < 0) {
		return if adj == 0.0 { 0.0 } else { adj }
	}
	if mid_s == 0 {
		r_norm := if r == 0.0 { 0.0 } else { r }
		if (math.f64_bits(r_norm) & u64(1)) == 1 {
			return if adj == 0.0 { 0.0 } else { adj }
		}
		return r_norm
	}
	return if r == 0.0 { 0.0 } else { r }
}

struct SfRefineResult {
	mean     f64
	cand_r   f64
	q_sign   int
	resolved int // 1 if certified within binary64 rounding, 0 if must escalate to Stage 3
	has_cand int // 1 if cand_r is accurate to >= 60 bits (within << 0.5 ULP of exact mean)
}

struct SfBufState {
mut:
	len         int
	compress_at int
}

fn sf_dd_ambiguous_midpoint(q_dd CholDD, r f64, err_q_exp int) bool {
	if !math.is_finite(r) || math.abs(r) == math.max_f64 {
		return true
	}
	diff := chol_dd_add(q_dd, chol_dd_neg(chol_dd_from_f64(r)))
	r_dd := chol_dd_from_f64(r)
	if diff.hi == 0.0 {
		adj_up := math.nextafter(r, math.inf(1))
		if !math.is_finite(adj_up) {
			return true
		}
		half_ulp := chol_dd_mul(chol_dd_from_f64(0.5), chol_dd_abs(chol_dd_add(chol_dd_from_f64(adj_up),
			chol_dd_neg(r_dd))))
		return half_ulp.hi == 0.0 || err_q_exp + 4 >= half_ulp.exp
	}
	adj := math.nextafter(r, if diff.hi > 0.0 { math.inf(1) } else { math.inf(-1) })
	if !math.is_finite(adj) {
		return true
	}
	mid := chol_dd_mul(chol_dd_from_f64(0.5), chol_dd_add(r_dd, chol_dd_from_f64(adj)))
	dist := chol_dd_abs(chol_dd_add(q_dd, chol_dd_neg(mid)))
	if dist.hi == 0.0 {
		return true
	}
	return dist.exp <= err_q_exp + 4
}

// Divides a single SfTerm by exact m^2 = m2_hi + m2_lo to >= 306 bits (3 iterative exact-residual
// 106-bit quotient steps) and accumulates all emitted terms into dst_buf. Zero heap allocations.
fn sf_accum_div_m2_318(nt SfTerm, m2_hi f64, m2_lo f64, m2_dd CholDD, mut dst_buf []SfTerm, mut buf_st SfBufState) bool {
	mut rem := [32]SfTerm{}
	rem[0] = nt
	mut rem_len := 1
	mut out_len := buf_st.len
	mut comp_at := buf_st.compress_at
	for step := 0; step < 3 && rem_len > 0; step++ {
		mut r_dd := CholDD{
			hi:  rem[rem_len - 1].m
			lo:  0.0
			exp: rem[rem_len - 1].exp
		}
		if rem_len >= 2 && r_dd.exp - rem[rem_len - 2].exp <= 115 {
			r_dd = chol_dd_add(r_dd, CholDD{
				hi:  rem[rem_len - 2].m
				lo:  0.0
				exp: rem[rem_len - 2].exp
			})
		}
		q_dd := chol_dd_div(r_dd, m2_dd)
		adds := [sf_term_from_scaled(q_dd.lo, q_dd.exp), sf_term_from_scaled(q_dd.hi, q_dd.exp)]!
		for t in adds {
			if t.m == 0.0 {
				continue
			}
			if out_len >= sf_max_exp_buf - 1 {
				buf_st.len = out_len
				buf_st.compress_at = comp_at
				return true
			}
			mut q := t
			mut out := 0
			for idx := 0; idx < out_len; idx++ {
				hi, lo := sf_term_two_sum(q, dst_buf[idx])
				if lo.m != 0.0 {
					dst_buf[out] = lo
					out++
				}
				q = hi
			}
			if q.m != 0.0 {
				dst_buf[out] = q
				out++
			}
			out_len = out
			if out_len >= comp_at {
				mut cq := dst_buf[out_len - 1]
				mut bottom := out_len - 1
				for idx := out_len - 2; idx >= 0; idx-- {
					hi, lo := sf_term_two_sum(cq, dst_buf[idx])
					if lo.m != 0.0 {
						dst_buf[bottom] = hi
						bottom--
						cq = lo
					} else {
						cq = hi
					}
				}
				dst_buf[bottom] = cq
				mut top := 0
				for idx := bottom + 1; idx < out_len; idx++ {
					hi, lo := sf_term_two_sum(dst_buf[idx], cq)
					if lo.m != 0.0 {
						dst_buf[top] = lo
						top++
					}
					cq = hi
				}
				if cq.m != 0.0 {
					dst_buf[top] = cq
					top++
				}
				out_len = top
				next_c := out_len + 16
				comp_at = if next_c > sf_compress_trigger { sf_compress_trigger } else { next_c }
			}
		}
		if step < 2 {
			p1_hi, p1_lo := chol_prod_terms(-q_dd.hi, m2_hi, q_dd.exp)
			p2_hi, p2_lo := chol_prod_terms(-q_dd.hi, m2_lo, q_dd.exp)
			p3_hi, p3_lo := chol_prod_terms(-q_dd.lo, m2_hi, q_dd.exp)
			p4_hi, p4_lo := chol_prod_terms(-q_dd.lo, m2_lo, q_dd.exp)
			subs := [
				SfTerm{
					m:   p1_lo.m
					exp: p1_lo.exp
				},
				SfTerm{
					m:   p1_hi.m
					exp: p1_hi.exp
				},
				SfTerm{
					m:   p2_lo.m
					exp: p2_lo.exp
				},
				SfTerm{
					m:   p2_hi.m
					exp: p2_hi.exp
				},
				SfTerm{
					m:   p3_lo.m
					exp: p3_lo.exp
				},
				SfTerm{
					m:   p3_hi.m
					exp: p3_hi.exp
				},
				SfTerm{
					m:   p4_lo.m
					exp: p4_lo.exp
				},
				SfTerm{
					m:   p4_hi.m
					exp: p4_hi.exp
				},
			]!
			for st in subs {
				if st.m == 0.0 {
					continue
				}
				if rem_len >= 31 {
					buf_st.len = out_len
					buf_st.compress_at = comp_at
					return true
				}
				mut q := st
				mut out := 0
				for idx := 0; idx < rem_len; idx++ {
					hi, lo := sf_term_two_sum(q, rem[idx])
					if lo.m != 0.0 {
						rem[out] = lo
						out++
					}
					q = hi
				}
				if q.m != 0.0 {
					rem[out] = q
					out++
				}
				rem_len = out
				if rem_len >= 20 {
					mut cq := rem[rem_len - 1]
					mut bottom := rem_len - 1
					for idx := rem_len - 2; idx >= 0; idx-- {
						hi, lo := sf_term_two_sum(cq, rem[idx])
						if lo.m != 0.0 {
							rem[bottom] = hi
							bottom--
							cq = lo
						} else {
							cq = hi
						}
					}
					rem[bottom] = cq
					mut top := 0
					for idx := bottom + 1; idx < rem_len; idx++ {
						hi, lo := sf_term_two_sum(rem[idx], cq)
						if lo.m != 0.0 {
							rem[top] = lo
							top++
						}
						cq = hi
					}
					if cq.m != 0.0 {
						rem[top] = cq
						top++
					}
					rem_len = top
				}
			}
			if rem_len > 1 {
				mut cq := rem[rem_len - 1]
				mut bottom := rem_len - 1
				for idx := rem_len - 2; idx >= 0; idx-- {
					hi, lo := sf_term_two_sum(cq, rem[idx])
					if lo.m != 0.0 {
						rem[bottom] = hi
						bottom--
						cq = lo
					} else {
						cq = hi
					}
				}
				rem[bottom] = cq
				mut top := 0
				for idx := bottom + 1; idx < rem_len; idx++ {
					hi, lo := sf_term_two_sum(rem[idx], cq)
					if lo.m != 0.0 {
						rem[top] = lo
						top++
					}
					cq = hi
				}
				if cq.m != 0.0 {
					rem[top] = cq
					top++
				}
				rem_len = top
			}
		}
	}
	buf_st.len = out_len
	buf_st.compress_at = comp_at
	return false
}

// Stage 2: O(G) stack-allocated 318-bit exact-remainder refinement across distinct odd-mantissa
// groups. Resolves large-G cancellations (up to ~240 bits) in linear time without PsdBigInt
// denominator blowup, escalating to Stage 3 (PsdBigInt) only when even 318 bits cannot separate
// the quotient from zero, a binary64 midpoint tie, or the overflow boundary.
fn sf_refine_318_mean(cur ScalarFusionNode) SfRefineResult {
	mut w_buf := []SfTerm{len: sf_max_exp_buf, cap: sf_max_exp_buf}
	mut n_buf := []SfTerm{len: sf_max_exp_buf, cap: sf_max_exp_buf}
	defer {
		unsafe {
			w_buf.free()
			n_buf.free()
		}
	}
	mut w_st := SfBufState{
		len:         0
		compress_at: 24
	}
	mut n_st := SfBufState{
		len:         0
		compress_at: 24
	}
	mut max_inexact_num_exp := 0
	mut has_inexact_num := false
	mut inexact_num_terms := 0
	mut max_inexact_den_exp := 0
	mut has_inexact_den := false
	mut inexact_den_terms := 0
	total_groups := 1 + cur.extra_groups.len
	for gi := 0; gi < total_groups; gi++ {
		grp := if gi == 0 { cur.g0 } else { cur.extra_groups[gi - 1] }
		mf := f64(grp.mant)
		m2_hi, m2_lo := chol_two_prod(mf, mf)
		m2_dd := chol_dd_norm(m2_hi, m2_lo, 0)
		den_cnt := (if grp.den.t0.m != 0.0 { 1 } else { 0 }) +
			(if grp.den.t1.m != 0.0 { 1 } else { 0 }) + grp.den.extra.len
		for di := 0; di < den_cnt; di++ {
			mut d := SfTerm{}
			if di == 0 && grp.den.t0.m != 0.0 {
				d = grp.den.t0
			} else if (di == 1 && grp.den.t0.m != 0.0 && grp.den.t1.m != 0.0)
				|| (di == 0 && grp.den.t0.m == 0.0 && grp.den.t1.m != 0.0) {
				d = grp.den.t1
			} else {
				off := di - (if grp.den.t0.m != 0.0 { 1 } else { 0 }) -
					(if grp.den.t1.m != 0.0 { 1 } else { 0 })
				d = grp.den.extra[off]
			}
			if d.m == 0.0 {
				continue
			}
			if grp.mant > 1 {
				q0 := chol_dd_div(CholDD{
					hi:  d.m
					lo:  0.0
					exp: d.exp
				}, m2_dd)
				if q0.hi != 0.0 {
					if !has_inexact_den || q0.exp > max_inexact_den_exp {
						max_inexact_den_exp = q0.exp
						has_inexact_den = true
					}
					inexact_den_terms++
				}
			}
			if sf_accum_div_m2_318(d, m2_hi, m2_lo, m2_dd, mut w_buf, mut w_st) {
				return SfRefineResult{}
			}
		}
		if grp.num.t0.m == 0.0 {
			continue
		}
		num_cnt := (if grp.num.t0.m != 0.0 { 1 } else { 0 }) +
			(if grp.num.t1.m != 0.0 { 1 } else { 0 }) + grp.num.extra.len
		for ni := 0; ni < num_cnt; ni++ {
			mut nt := SfTerm{}
			if ni == 0 && grp.num.t0.m != 0.0 {
				nt = grp.num.t0
			} else if (ni == 1 && grp.num.t0.m != 0.0 && grp.num.t1.m != 0.0)
				|| (ni == 0 && grp.num.t0.m == 0.0 && grp.num.t1.m != 0.0) {
				nt = grp.num.t1
			} else {
				off := ni - (if grp.num.t0.m != 0.0 { 1 } else { 0 }) -
					(if grp.num.t1.m != 0.0 { 1 } else { 0 })
				nt = grp.num.extra[off]
			}
			if nt.m == 0.0 {
				continue
			}
			if grp.mant > 1 {
				q0 := chol_dd_div(CholDD{
					hi:  nt.m
					lo:  0.0
					exp: nt.exp
				}, m2_dd)
				if q0.hi != 0.0 {
					if !has_inexact_num || q0.exp > max_inexact_num_exp {
						max_inexact_num_exp = q0.exp
						has_inexact_num = true
					}
					inexact_num_terms++
				}
			}
			if sf_accum_div_m2_318(nt, m2_hi, m2_lo, m2_dd, mut n_buf, mut n_st) {
				return SfRefineResult{}
			}
		}
	}
	mut wn_len := w_st.len
	mut nn_len := n_st.len
	if wn_len > 1 {
		mut cq := w_buf[wn_len - 1]
		mut bottom := wn_len - 1
		for idx := wn_len - 2; idx >= 0; idx-- {
			hi, lo := sf_term_two_sum(cq, w_buf[idx])
			if lo.m != 0.0 {
				w_buf[bottom] = hi
				bottom--
				cq = lo
			} else {
				cq = hi
			}
		}
		w_buf[bottom] = cq
		mut top := 0
		for idx := bottom + 1; idx < wn_len; idx++ {
			hi, lo := sf_term_two_sum(w_buf[idx], cq)
			if lo.m != 0.0 {
				w_buf[top] = lo
				top++
			}
			cq = hi
		}
		if cq.m != 0.0 {
			w_buf[top] = cq
			top++
		}
		wn_len = top
	}
	if nn_len > 1 {
		mut cq := n_buf[nn_len - 1]
		mut bottom := nn_len - 1
		for idx := nn_len - 2; idx >= 0; idx-- {
			hi, lo := sf_term_two_sum(cq, n_buf[idx])
			if lo.m != 0.0 {
				n_buf[bottom] = hi
				bottom--
				cq = lo
			} else {
				cq = hi
			}
		}
		n_buf[bottom] = cq
		mut top := 0
		for idx := bottom + 1; idx < nn_len; idx++ {
			hi, lo := sf_term_two_sum(n_buf[idx], cq)
			if lo.m != 0.0 {
				n_buf[top] = lo
				top++
			}
			cq = hi
		}
		if cq.m != 0.0 {
			n_buf[top] = cq
			top++
		}
		nn_len = top
	}
	if wn_len == 0 || w_buf[wn_len - 1].m <= 0.0 {
		return SfRefineResult{}
	}
	mut log_kn := 0
	mut tmp_kn := inexact_num_terms
	for tmp_kn > 0 {
		log_kn++
		tmp_kn >>= 1
	}
	mut log_kd := 0
	mut tmp_kd := inexact_den_terms
	for tmp_kd > 0 {
		log_kd++
		tmp_kd >>= 1
	}
	err_nn_exp := max_inexact_num_exp - 296 + log_kn
	err_wn_exp := max_inexact_den_exp - 296 + log_kd
	if has_inexact_num && (nn_len == 0 || n_buf[nn_len - 1].exp <= err_nn_exp + 10) {
		return SfRefineResult{}
	}
	if nn_len == 0 || n_buf[nn_len - 1].m == 0.0 {
		return SfRefineResult{
			mean:     0.0
			resolved: 1
		}
	}
	mut wn := CholDD{
		hi:  w_buf[wn_len - 1].m
		lo:  0.0
		exp: w_buf[wn_len - 1].exp
	}
	if wn_len >= 2 && wn.exp - w_buf[wn_len - 2].exp <= 115 {
		wn = chol_dd_add(wn, CholDD{
			hi:  w_buf[wn_len - 2].m
			lo:  0.0
			exp: w_buf[wn_len - 2].exp
		})
	}
	mut nn := CholDD{
		hi:  n_buf[nn_len - 1].m
		lo:  0.0
		exp: n_buf[nn_len - 1].exp
	}
	if nn_len >= 2 && nn.exp - n_buf[nn_len - 2].exp <= 115 {
		nn = chol_dd_add(nn, CholDD{
			hi:  n_buf[nn_len - 2].m
			lo:  0.0
			exp: n_buf[nn_len - 2].exp
		})
	}
	if nn_len >= 3 && nn.exp - n_buf[nn_len - 3].exp <= 115 {
		nn = chol_dd_add(nn, CholDD{
			hi:  n_buf[nn_len - 3].m
			lo:  0.0
			exp: n_buf[nn_len - 3].exp
		})
	}
	q_dd := chol_dd_div(nn, wn)
	r := chol_dd_to_f64_exact(q_dd)
	mut err_q_exp := q_dd.exp - 96
	if has_inexact_num {
		e_num_q := err_nn_exp - wn.exp + 4
		if e_num_q > err_q_exp {
			err_q_exp = e_num_q
		}
	}
	if has_inexact_den {
		e_den_q := q_dd.exp + (err_wn_exp - wn.exp) + 4
		if e_den_q > err_q_exp {
			err_q_exp = e_den_q
		}
	}
	if sf_dd_ambiguous_midpoint(q_dd, r, err_q_exp) {
		// When q_dd still has >= 60 bits of relative accuracy (e.g. midpoint tie or max_f64
		// overflow boundary without >240-bit cancellation), return r as a certified Stage-3
		// candidate so groupwise linear-combination signs resolve it without multiplying denominators.
		if q_dd.hi != 0.0 && q_dd.exp - err_q_exp >= 60 {
			return SfRefineResult{
				cand_r:   r
				q_sign:   if q_dd.hi < 0.0 { -1 } else { 1 }
				resolved: 0
				has_cand: 1
			}
		}
		return SfRefineResult{}
	}
	return SfRefineResult{
		mean:     if r == 0.0 { 0.0 } else { r }
		resolved: 1
	}
}

// Exact arbitrary-precision rational mean evaluation across distinct odd-mantissa groups
// using reduced-denominator deduplication + PsdBigInt Karatsuba binary reduction.
// Eliminates cross-mantissa DD division residual (e.g. [1, 36, -125]*2^900 with
// sigmas [3, 9, 15] -> exact +0.0) and certifies exact 0.5-ULP nearest-even rounding /
// overflow threshold via groupwise linear-combination sign checks.
fn sf_exact_rational_mean(cur ScalarFusionNode, wn CholDD) !f64 {
	mut num_rat := sf_sum_groups_exact(cur, false)
	defer {
		num_rat.destroy()
	}
	if num_rat.num.limbs.len == 0 {
		return 0.0
	}
	nn_dd := chol_dd_div(psd_bi_to_chol_dd(num_rat.num, num_rat.exp), psd_bi_to_chol_dd(num_rat.den,
		0))
	q_dd := chol_dd_div(nn_dd, wn)
	r := chol_dd_to_f64_exact(q_dd)
	if !sf_dd_ambiguous_midpoint(q_dd, r, q_dd.exp - 94) {
		return if r == 0.0 { 0.0 } else { r }
	}
	q_sign := if num_rat.num.neg { -1 } else { 1 }
	return sf_certify_candidate_exact(cur, r, q_sign)
}

fn sf_finalize_stack(mut stack []ScalarFusionNode, stack_len int) !(f64, f64) {
	// Singleton identity: exact bit-for-bit (mean, sigma), including sigma == max_f64.
	if stack_len == 1 && stack[0].is_single {
		x := stack[0].first_x
		s := stack[0].single_sigma
		stack[0].free_extra()
		stack[0] = ScalarFusionNode{}
		return x, s
	}
	// Exact 2-element pair fusion: avoids 1/sigma^2 rounding artifacts on deep weighted cancellation
	// while remaining bit-exact across [0..2) and [0..1)+[1..2) partitions.
	if stack_len == 1 && stack[0].is_pair {
		x0 := stack[0].first_x
		s0 := stack[0].single_sigma
		x1 := stack[0].pair_x
		s1 := stack[0].pair_sigma
		stack[0].free_extra()
		stack[0] = ScalarFusionNode{}
		return fuse_scalar_gaussian(x0, s0, x1, s1)
	}
	mut slen := stack_len
	mut cur := stack[slen - 1]
	stack[slen - 1] = ScalarFusionNode{}
	slen--
	defer {
		cur.free_extra()
		for i := 0; i < slen; i++ {
			stack[i].free_extra()
			stack[i] = ScalarFusionNode{}
		}
	}
	for slen > 0 {
		mut left := stack[slen - 1]
		stack[slen - 1] = ScalarFusionNode{}
		slen--
		cur = sf_merge_nodes_consume(mut left, mut cur)
	}
	// Subcase A: single odd-mantissa group (all sigmas equal or power-of-2 multiples of one mantissa).
	// mant^2 cancels identically before division; mean = g0.num / g0.den with exact sticky-bit rounding.
	if cur.extra_groups.len == 0 {
		den_dd := sf_exp_to_chol_dd(cur.g0.den)
		if den_dd.hi <= 0.0 {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion')
		}
		std_dd := chol_dd_div(chol_dd_from_f64(f64(cur.g0.mant)), chol_dd_sqrt(den_dd))
		raw_std := chol_dd_to_f64_exact(std_dd)
		if !math.is_finite(raw_std) || raw_std <= 0.0 {
			return errors.new_literal(err_overflow, .invalid_input, 'scalar Gaussian batch fusion std_dev overflow or underflow to zero')
		}
		if cur.all_same {
			return if cur.first_x == 0.0 { 0.0 } else { cur.first_x }, raw_std
		}
		if cur.g0.num.t0.m == 0.0 {
			return 0.0, raw_std
		}
		fused_mean := sf_exact_exp_div_round(cur.g0.num, cur.g0.den)!
		return fused_mean, raw_std
	}
	// Subcase B: multiple distinct odd mantissas in canonical ascending order.
	// Each group's numerator and denominator are already exact Shewchuk sums (so equal-sigma
	// cancellations like [2^900, 4*2^900, -5*2^900] with sigma=3 cancel to exact 0 BEFORE
	// dividing by mant^2).
	mut w_buf := [sf_max_exp_buf]SfTerm{}
	mut wn_len := 0
	mut w_comp_at := 24
	mut n_buf := [sf_max_exp_buf]SfTerm{}
	mut nn_len := 0
	mut n_comp_at := 24
	mut max_inexact_num_exp := 0
	mut has_inexact_num := false
	mut inexact_num_terms := 0
	mut max_inexact_den_exp := 0
	mut has_inexact_den := false
	mut inexact_den_terms := 0
	mut w_buf_saturated := false
	mut n_buf_saturated := false
	total_groups := 1 + cur.extra_groups.len
	for gi := 0; gi < total_groups; gi++ {
		grp := if gi == 0 { cur.g0 } else { cur.extra_groups[gi - 1] }
		m_dd := chol_dd_from_f64(f64(grp.mant))
		m2_dd := chol_dd_mul(m_dd, m_dd)
		// Accumulate grp.den / m^2 into w_buf.
		den_cnt := (if grp.den.t0.m != 0.0 { 1 } else { 0 }) +
			(if grp.den.t1.m != 0.0 { 1 } else { 0 }) + grp.den.extra.len
		for di := 0; di < den_cnt; di++ {
			mut d := SfTerm{}
			if di == 0 && grp.den.t0.m != 0.0 {
				d = grp.den.t0
			} else if (di == 1 && grp.den.t0.m != 0.0 && grp.den.t1.m != 0.0)
				|| (di == 0 && grp.den.t0.m == 0.0 && grp.den.t1.m != 0.0) {
				d = grp.den.t1
			} else {
				off := di - (if grp.den.t0.m != 0.0 { 1 } else { 0 }) -
					(if grp.den.t1.m != 0.0 { 1 } else { 0 })
				d = grp.den.extra[off]
			}
			if d.m == 0.0 {
				continue
			}
			w_dd := chol_dd_div(CholDD{
				hi:  d.m
				lo:  0.0
				exp: d.exp
			}, m2_dd)
			if grp.mant > 1 && w_dd.hi != 0.0 {
				if !has_inexact_den || w_dd.exp > max_inexact_den_exp {
					max_inexact_den_exp = w_dd.exp
					has_inexact_den = true
				}
				inexact_den_terms++
			}
			w_adds := [sf_term_from_scaled(w_dd.lo, w_dd.exp), sf_term_from_scaled(w_dd.hi, w_dd.exp)]!
			for t in w_adds {
				if t.m == 0.0 {
					continue
				}
				if wn_len >= sf_max_exp_buf - 1 {
					w_buf_saturated = true
					break
				}
				mut q := t
				mut out := 0
				for idx := 0; idx < wn_len; idx++ {
					hi, lo := sf_term_two_sum(q, w_buf[idx])
					if lo.m != 0.0 {
						w_buf[out] = lo
						out++
					}
					q = hi
				}
				if q.m != 0.0 {
					w_buf[out] = q
					out++
				}
				wn_len = out
				if wn_len >= w_comp_at {
					mut cq := w_buf[wn_len - 1]
					mut bottom := wn_len - 1
					for idx := wn_len - 2; idx >= 0; idx-- {
						hi, lo := sf_term_two_sum(cq, w_buf[idx])
						if lo.m != 0.0 {
							w_buf[bottom] = hi
							bottom--
							cq = lo
						} else {
							cq = hi
						}
					}
					w_buf[bottom] = cq
					mut top := 0
					for idx := bottom + 1; idx < wn_len; idx++ {
						hi, lo := sf_term_two_sum(w_buf[idx], cq)
						if lo.m != 0.0 {
							w_buf[top] = lo
							top++
						}
						cq = hi
					}
					if cq.m != 0.0 {
						w_buf[top] = cq
						top++
					}
					wn_len = top
					next_wc := wn_len + 16
					w_comp_at = if next_wc > sf_compress_trigger {
						sf_compress_trigger
					} else {
						next_wc
					}
				}
			}
		}
		// Accumulate grp.num / m^2 into n_buf (exact zero groups contribute zero).
		if grp.num.t0.m == 0.0 {
			continue
		}
		num_cnt := (if grp.num.t0.m != 0.0 { 1 } else { 0 }) +
			(if grp.num.t1.m != 0.0 { 1 } else { 0 }) + grp.num.extra.len
		for ni := 0; ni < num_cnt; ni++ {
			mut nt := SfTerm{}
			if ni == 0 && grp.num.t0.m != 0.0 {
				nt = grp.num.t0
			} else if (ni == 1 && grp.num.t0.m != 0.0 && grp.num.t1.m != 0.0)
				|| (ni == 0 && grp.num.t0.m == 0.0 && grp.num.t1.m != 0.0) {
				nt = grp.num.t1
			} else {
				off := ni - (if grp.num.t0.m != 0.0 { 1 } else { 0 }) -
					(if grp.num.t1.m != 0.0 { 1 } else { 0 })
				nt = grp.num.extra[off]
			}
			if nt.m == 0.0 {
				continue
			}
			q_dd := chol_dd_div(CholDD{
				hi:  nt.m
				lo:  0.0
				exp: nt.exp
			}, m2_dd)
			if grp.mant > 1 && q_dd.hi != 0.0 {
				if !has_inexact_num || q_dd.exp > max_inexact_num_exp {
					max_inexact_num_exp = q_dd.exp
					has_inexact_num = true
				}
				inexact_num_terms++
			}
			n_adds := [sf_term_from_scaled(q_dd.lo, q_dd.exp), sf_term_from_scaled(q_dd.hi, q_dd.exp)]!
			for t in n_adds {
				if t.m == 0.0 {
					continue
				}
				if nn_len >= sf_max_exp_buf - 1 {
					n_buf_saturated = true
					break
				}
				mut q := t
				mut out := 0
				for idx := 0; idx < nn_len; idx++ {
					hi, lo := sf_term_two_sum(q, n_buf[idx])
					if lo.m != 0.0 {
						n_buf[out] = lo
						out++
					}
					q = hi
				}
				if q.m != 0.0 {
					n_buf[out] = q
					out++
				}
				nn_len = out
				if nn_len >= n_comp_at {
					mut cq := n_buf[nn_len - 1]
					mut bottom := nn_len - 1
					for idx := nn_len - 2; idx >= 0; idx-- {
						hi, lo := sf_term_two_sum(cq, n_buf[idx])
						if lo.m != 0.0 {
							n_buf[bottom] = hi
							bottom--
							cq = lo
						} else {
							cq = hi
						}
					}
					n_buf[bottom] = cq
					mut top := 0
					for idx := bottom + 1; idx < nn_len; idx++ {
						hi, lo := sf_term_two_sum(n_buf[idx], cq)
						if lo.m != 0.0 {
							n_buf[top] = lo
							top++
						}
						cq = hi
					}
					if cq.m != 0.0 {
						n_buf[top] = cq
						top++
					}
					nn_len = top
					next_nc := nn_len + 16
					n_comp_at = if next_nc > sf_compress_trigger {
						sf_compress_trigger
					} else {
						next_nc
					}
				}
			}
		}
	}
	if wn_len > 1 {
		mut cq := w_buf[wn_len - 1]
		mut bottom := wn_len - 1
		for idx := wn_len - 2; idx >= 0; idx-- {
			hi, lo := sf_term_two_sum(cq, w_buf[idx])
			if lo.m != 0.0 {
				w_buf[bottom] = hi
				bottom--
				cq = lo
			} else {
				cq = hi
			}
		}
		w_buf[bottom] = cq
		mut top := 0
		for idx := bottom + 1; idx < wn_len; idx++ {
			hi, lo := sf_term_two_sum(w_buf[idx], cq)
			if lo.m != 0.0 {
				w_buf[top] = lo
				top++
			}
			cq = hi
		}
		if cq.m != 0.0 {
			w_buf[top] = cq
			top++
		}
		wn_len = top
	}
	if nn_len > 1 {
		mut cq := n_buf[nn_len - 1]
		mut bottom := nn_len - 1
		for idx := nn_len - 2; idx >= 0; idx-- {
			hi, lo := sf_term_two_sum(cq, n_buf[idx])
			if lo.m != 0.0 {
				n_buf[bottom] = hi
				bottom--
				cq = lo
			} else {
				cq = hi
			}
		}
		n_buf[bottom] = cq
		mut top := 0
		for idx := bottom + 1; idx < nn_len; idx++ {
			hi, lo := sf_term_two_sum(n_buf[idx], cq)
			if lo.m != 0.0 {
				n_buf[top] = lo
				top++
			}
			cq = hi
		}
		if cq.m != 0.0 {
			n_buf[top] = cq
			top++
		}
		nn_len = top
	}
	mut wn := CholDD{}
	if w_buf_saturated {
		mut den_rat := sf_sum_groups_exact(cur, true)
		if den_rat.num.limbs.len > 0 {
			wn = chol_dd_div(psd_bi_to_chol_dd(den_rat.num, den_rat.exp), psd_bi_to_chol_dd(den_rat.den,
				0))
		}
		den_rat.destroy()
	} else {
		if wn_len == 0 || w_buf[wn_len - 1].m <= 0.0 {
			return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion')
		}
		wn = CholDD{
			hi:  w_buf[wn_len - 1].m
			lo:  0.0
			exp: w_buf[wn_len - 1].exp
		}
		if wn_len >= 2 && wn.exp - w_buf[wn_len - 2].exp <= 115 {
			wn = chol_dd_add(wn, CholDD{
				hi:  w_buf[wn_len - 2].m
				lo:  0.0
				exp: w_buf[wn_len - 2].exp
			})
		}
	}
	if wn.hi <= 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion')
	}
	raw_std := chol_dd_to_f64_exact(chol_dd_div(chol_dd_from_f64(1.0), chol_dd_sqrt(wn)))
	if !math.is_finite(raw_std) || raw_std <= 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'scalar Gaussian batch fusion std_dev overflow or underflow to zero')
	}
	if cur.all_same {
		return if cur.first_x == 0.0 { 0.0 } else { cur.first_x }, raw_std
	}
	mut log_kn := 0
	mut tmp_kn := inexact_num_terms
	for tmp_kn > 0 {
		log_kn++
		tmp_kn >>= 1
	}
	mut log_kd := 0
	mut tmp_kd := inexact_den_terms
	for tmp_kd > 0 {
		log_kd++
		tmp_kd >>= 1
	}
	err_nn_exp := max_inexact_num_exp - 100 + log_kn
	err_wn_exp := max_inexact_den_exp - 100 + log_kd
	mut needs_refine := w_buf_saturated || n_buf_saturated
		|| (has_inexact_num && (nn_len == 0 || n_buf[nn_len - 1].exp <= err_nn_exp + 10))
	if !needs_refine {
		if nn_len == 0 || n_buf[nn_len - 1].m == 0.0 {
			return 0.0, raw_std
		}
		mut nn := CholDD{
			hi:  n_buf[nn_len - 1].m
			lo:  0.0
			exp: n_buf[nn_len - 1].exp
		}
		if nn_len >= 2 && nn.exp - n_buf[nn_len - 2].exp <= 115 {
			nn = chol_dd_add(nn, CholDD{
				hi:  n_buf[nn_len - 2].m
				lo:  0.0
				exp: n_buf[nn_len - 2].exp
			})
		}
		if nn_len >= 3 && nn.exp - n_buf[nn_len - 3].exp <= 115 {
			nn = chol_dd_add(nn, CholDD{
				hi:  n_buf[nn_len - 3].m
				lo:  0.0
				exp: n_buf[nn_len - 3].exp
			})
		}
		q_dd := chol_dd_div(nn, wn)
		fused_mean := chol_dd_to_f64_exact(q_dd)
		mut err_q_exp := q_dd.exp - 96
		if has_inexact_num {
			e_num_q := err_nn_exp - wn.exp + 4
			if e_num_q > err_q_exp {
				err_q_exp = e_num_q
			}
		}
		if has_inexact_den {
			e_den_q := q_dd.exp + (err_wn_exp - wn.exp) + 4
			if e_den_q > err_q_exp {
				err_q_exp = e_den_q
			}
		}
		if !sf_dd_ambiguous_midpoint(q_dd, fused_mean, err_q_exp) {
			return if fused_mean == 0.0 { 0.0 } else { fused_mean }, raw_std
		}
	}
	// Stage 2: O(G) 318-bit exact-remainder refinement before escalating to Stage 3 PsdBigInt.
	if !w_buf_saturated {
		ref318 := sf_refine_318_mean(cur)
		if ref318.resolved == 1 {
			return ref318.mean, raw_std
		}
		if ref318.has_cand == 1 {
			cert_mean := sf_certify_candidate_exact(cur, ref318.cand_r, ref318.q_sign)!
			return cert_mean, raw_std
		}
	}
	exact_mean := sf_exact_rational_mean(cur, wn)!
	return exact_mean, raw_std
}

// reduce_scalar_gaussian_partition reduces a contiguous slice of independent scalar
// Gaussian estimates at global indices [start_index .. start_index + means.len) into
// a canonical dyadic ScalarFusionPart.
// Caller owns the returned ScalarFusionPart and must call destroy() under -gc none.
pub fn reduce_scalar_gaussian_partition(means []f64, stds []f64, start_index int) !ScalarFusionPart {
	if start_index < 0 {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'partition start_index must be non-negative')
	}
	sf_validate_arrays(means, stds)!
	if start_index > max_int - means.len {
		return errors.new_literal(err_overflow, .invalid_input, 'partition index range overflow')
	}
	n := means.len
	s_cap := sf_stack_cap_for(start_index + n)
	mut stack := []ScalarFusionNode{len: s_cap, cap: s_cap}
	mut stack_len := 0
	mut i := 0
	for i < n {
		global_i := start_index + i
		if sf_can_use_block64(global_i, i, n) {
			stack_len = sf_push_dyadic(mut stack, stack_len, sf_reduce_block64(means,
				stds, i, global_i))
			i += scalar_fusion_block_size
		} else {
			stack_len = sf_push_dyadic(mut stack, stack_len, sf_make_leaf(means[i], stds[i],
				global_i))
			i++
		}
	}
	mut out_nodes := []ScalarFusionNode{len: stack_len, cap: stack_len}
	for k := 0; k < stack_len; k++ {
		out_nodes[k] = stack[k]
		stack[k] = ScalarFusionNode{}
	}
	unsafe { stack.free() }
	return ScalarFusionPart{
		start_idx: start_index
		end_idx:   start_index + n
		node_len:  stack_len
		valid:     true
		nodes:     out_nodes
	}
}

// finalize_scalar_gaussian_partitions merges contiguous, non-overlapping partitions
// covering [0 .. N) in ascending index order, producing bit-for-bit identical output
// to fuse_scalar_gaussian_batch regardless of partition count or split positions.
pub fn finalize_scalar_gaussian_partitions(parts []ScalarFusionPart) !(f64, f64) {
	if parts.len == 0 {
		return errors.new_literal(err_invalid_dimension, .invalid_input, 'at least one fusion partition is required')
	}
	mut expected_start := 0
	for p in parts {
		if !p.is_valid() {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized scalar fusion partition')
		}
		if p.start_idx != expected_start {
			return errors.new_literal(err_dimension_mismatch, .invalid_input, 'fusion partitions must be contiguous and start at index 0')
		}
		expected_start = p.end_idx
	}
	s_cap := sf_stack_cap_for(expected_start)
	mut stack := []ScalarFusionNode{len: s_cap, cap: s_cap}
	mut stack_len := 0
	defer {
		for i := 0; i < stack_len; i++ {
			stack[i].free_extra()
		}
		unsafe { stack.free() }
	}
	for p in parts {
		for i := 0; i < p.node_len; i++ {
			stack_len = sf_push_dyadic(mut stack, stack_len, p.nodes[i].clone_node())
		}
	}
	res_m, res_s := sf_finalize_stack(mut stack, stack_len)!
	stack_len = 0
	return res_m, res_s
}

// fuse_scalar_gaussian_batch performs deterministic, overflow/underflow-resistant,
// 106-bit multi-band compensated inverse-variance fusion of N >= 1 independent scalar
// Gaussian estimates with strictly positive standard deviations.
pub fn fuse_scalar_gaussian_batch(means []f64, stds []f64) !(f64, f64) {
	sf_validate_arrays(means, stds)!
	n := means.len
	s_cap := sf_stack_cap_for(n)
	mut stack := []ScalarFusionNode{len: s_cap, cap: s_cap}
	mut stack_len := 0
	defer {
		for i := 0; i < stack_len; i++ {
			stack[i].free_extra()
		}
		unsafe { stack.free() }
	}
	mut i := 0
	for i < n {
		if sf_can_use_block64(i, i, n) {
			stack_len = sf_push_dyadic(mut stack, stack_len, sf_reduce_block64(means,
				stds, i, i))
			i += scalar_fusion_block_size
		} else {
			stack_len = sf_push_dyadic(mut stack, stack_len, sf_make_leaf(means[i], stds[i],
				i))
			i++
		}
	}
	res_m, res_s := sf_finalize_stack(mut stack, stack_len)!
	stack_len = 0
	return res_m, res_s
}

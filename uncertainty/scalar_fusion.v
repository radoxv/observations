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
	mut n_buf := [sf_max_exp_buf]SfTerm{}
	mut nn_len := 0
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
			w_adds := [sf_term_from_scaled(w_dd.lo, w_dd.exp), sf_term_from_scaled(w_dd.hi, w_dd.exp)]!
			for t in w_adds {
				if t.m == 0.0 {
					continue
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
				if wn_len >= sf_compress_trigger {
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
			n_adds := [sf_term_from_scaled(q_dd.lo, q_dd.exp), sf_term_from_scaled(q_dd.hi, q_dd.exp)]!
			for t in n_adds {
				if t.m == 0.0 {
					continue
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
				if nn_len >= sf_compress_trigger {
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
	if wn_len == 0 || w_buf[wn_len - 1].m <= 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion')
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
	raw_std := chol_dd_to_f64_exact(chol_dd_div(chol_dd_from_f64(1.0), chol_dd_sqrt(wn)))
	if !math.is_finite(raw_std) || raw_std <= 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'scalar Gaussian batch fusion std_dev overflow or underflow to zero')
	}
	if cur.all_same {
		return if cur.first_x == 0.0 { 0.0 } else { cur.first_x }, raw_std
	}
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
	fused_mean := chol_dd_to_f64_exact(chol_dd_div(nn, wn))
	if !math.is_finite(fused_mean) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion mean')
	}
	return if fused_mean == 0.0 { 0.0 } else { fused_mean }, raw_std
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

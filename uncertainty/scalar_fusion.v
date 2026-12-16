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

// Maximum non-overlapping 96-bit exponent bands across the full binary64 x/sigma^2
// exponent span [-3121, +3170] (~6291 bits -> at most 66 non-overlapping bands).
const sf_band_gap = 96
const sf_max_merge_bands = 140

struct ScaledDD {
	hi  f64
	lo  f64
	exp int
}

// ExpSum is a canonical non-overlapping descending-exponent ScaledDD expansion.
// On ordinary dynamic ranges (<= 1e24 ratio), extra is empty (0 heap allocations).
// When separated exponent tiers arrive before canceling (e.g., [-1e308, 42.0, +1e308]),
// non-overlapping bands are retained in extra until cancellation collapses them.
struct ExpSum {
	b0 ScaledDD
mut:
	extra []ScaledDD
}

fn (e ExpSum) clone() ExpSum {
	if e.extra.len == 0 {
		return ExpSum{
			b0: e.b0
		}
	}
	mut cp := []ScaledDD{len: e.extra.len, cap: e.extra.len}
	for i := 0; i < e.extra.len; i++ {
		cp[i] = e.extra[i]
	}
	return ExpSum{
		b0:    e.b0
		extra: cp
	}
}

fn (mut e ExpSum) destroy() {
	if e.extra.cap > 0 {
		unsafe { e.extra.free() }
	}
	e = ExpSum{}
}

struct ScalarFusionNode {
	w            ScaledDD
	first_x      f64
	single_sigma f64
	all_same     bool
	is_single    bool
	start        int
	level        int
mut:
	num ExpSum
}

fn (n ScalarFusionNode) clone_node() ScalarFusionNode {
	return ScalarFusionNode{
		w:            n.w
		first_x:      n.first_x
		single_sigma: n.single_sigma
		all_same:     n.all_same
		is_single:    n.is_single
		start:        n.start
		level:        n.level
		num:          n.num.clone()
	}
}

fn (mut n ScalarFusionNode) free_extra() {
	n.num.destroy()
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
fn sf_two_sum(a f64, b f64) (f64, f64) {
	s := a + b
	v := s - a
	e := (a - (s - v)) + (b - v)
	return s, e
}

// Exact Veltkamp-Dekker error-free product without FMA dependency.
// Preconditions (enforced by all callers): |a|, |b| < 2^996, |a * b| <= max_f64,
// and |a * b| >= 2^-969 (or exact zero) so neither splitting nor the residual underflows.
@[inline]
fn sf_two_prod(a f64, b f64) (f64, f64) {
	p := a * b
	ca := 134217729.0 * a
	ah := ca - (ca - a)
	al := a - ah
	cb := 134217729.0 * b
	bh := cb - (cb - b)
	bl := b - bh
	e := ((ah * bh - p) + ah * bl + al * bh) + al * bl
	return p, e
}

@[inline]
fn sf_dd_normalize(hi f64, lo f64, exp int) ScaledDD {
	if hi == 0.0 && lo == 0.0 {
		return ScaledDD{}
	}
	s, e := sf_two_sum(hi, lo)
	if s == 0.0 {
		return ScaledDD{}
	}
	m_hi, e_shift := math.frexp(s)
	m_lo := math.ldexp(e, -e_shift)
	return ScaledDD{
		hi:  m_hi
		lo:  m_lo
		exp: exp + e_shift
	}
}

@[inline]
fn sf_dd_add_norm(x ScaledDD, y ScaledDD) ScaledDD {
	// Precondition: x and y are normalized and x.exp >= y.exp with x.exp - y.exp <= 110.
	diff := x.exp - y.exp
	y_hi := if diff == 0 { y.hi } else { math.ldexp(y.hi, -diff) }
	y_lo := if diff == 0 { y.lo } else { math.ldexp(y.lo, -diff) }
	s1, s2 := sf_two_sum(x.hi, y_hi)
	t1, t2 := sf_two_sum(x.lo, y_lo)
	v1, v2 := sf_two_sum(s1, s2 + t1)
	r_hi, r_lo := sf_two_sum(v1, v2 + t2)
	return sf_dd_normalize(r_hi, r_lo, x.exp)
}

// Positive-only ScaledDD addition for inverse-variance weight sums W (never cancels).
@[inline]
fn sf_dd_add_pos(a ScaledDD, b ScaledDD) ScaledDD {
	if a.hi == 0.0 {
		return b
	}
	if b.hi == 0.0 {
		return a
	}
	if a.exp == b.exp {
		if a.hi <= 1e180 && b.hi <= 1e180 && a.hi >= 1e-180 && b.hi >= 1e-180 {
			s1, s2 := sf_two_sum(a.hi, b.hi)
			t1, t2 := sf_two_sum(a.lo, b.lo)
			v1, v2 := sf_two_sum(s1, s2 + t1)
			r_hi, r_lo := sf_two_sum(v1, v2 + t2)
			if r_hi == 0.0 {
				return ScaledDD{}
			}
			if r_hi >= 1e-180 && r_hi <= 1e180 {
				return ScaledDD{
					hi:  r_hi
					lo:  r_lo
					exp: a.exp
				}
			}
			return sf_dd_normalize(r_hi, r_lo, a.exp)
		}
	}
	mut x := sf_dd_normalize(a.hi, a.lo, a.exp)
	mut y := sf_dd_normalize(b.hi, b.lo, b.exp)
	if x.hi == 0.0 {
		return y
	}
	if y.hi == 0.0 {
		return x
	}
	if x.exp < y.exp {
		tmp := x
		x = y
		y = tmp
	}
	if x.exp - y.exp > 110 {
		return x
	}
	return sf_dd_add_norm(x, y)
}

// Canonical multi-band ExpSum addition for signed numerators N = sum x_i / sigma_i^2.
// Preserves all non-overlapping exponent bands (gap > sf_band_gap) across arbitrary
// permutations so distant small terms survive complete cancellation of huge terms
// (e.g. [-1e308, 42.0, +1e308] -> exact 42.0). Consumes and frees a and b.
fn sf_exp_add_consume(mut a ExpSum, mut b ExpSum) ExpSum {
	if a.b0.hi == 0.0 && a.extra.len == 0 {
		out := b
		b = ExpSum{}
		a.destroy()
		return out
	}
	if b.b0.hi == 0.0 && b.extra.len == 0 {
		out := a
		a = ExpSum{}
		b.destroy()
		return out
	}
	// Fast path: both single-band, matching exponent, normal magnitude, ratio <= 1e24 (~80 bits).
	if a.extra.len == 0 && b.extra.len == 0 && a.b0.exp == b.b0.exp {
		aa := if a.b0.hi < 0.0 { -a.b0.hi } else { a.b0.hi }
		bb := if b.b0.hi < 0.0 { -b.b0.hi } else { b.b0.hi }
		if aa <= 1e180 && bb <= 1e180 && aa >= 1e-180 && bb >= 1e-180 && aa <= bb * 1e24
			&& bb <= aa * 1e24 {
			s1, s2 := sf_two_sum(a.b0.hi, b.b0.hi)
			t1, t2 := sf_two_sum(a.b0.lo, b.b0.lo)
			v1, v2 := sf_two_sum(s1, s2 + t1)
			r_hi, r_lo := sf_two_sum(v1, v2 + t2)
			if r_hi == 0.0 {
				return ExpSum{}
			}
			ar := if r_hi < 0.0 { -r_hi } else { r_hi }
			if ar >= 1e-180 && ar <= 1e180 {
				return ExpSum{
					b0: ScaledDD{
						hi:  r_hi
						lo:  r_lo
						exp: a.b0.exp
					}
				}
			}
			return ExpSum{
				b0: sf_dd_normalize(r_hi, r_lo, a.b0.exp)
			}
		}
	}

	// Collect normalized descending-exponent bands from a and b into stack buffers.
	mut la := [sf_max_merge_bands]ScaledDD{}
	mut na := 0
	a0 := sf_dd_normalize(a.b0.hi, a.b0.lo, a.b0.exp)
	if a0.hi != 0.0 {
		la[na] = a0
		na++
	}
	for i := 0; i < a.extra.len && na < sf_max_merge_bands; i++ {
		bn := sf_dd_normalize(a.extra[i].hi, a.extra[i].lo, a.extra[i].exp)
		if bn.hi != 0.0 {
			la[na] = bn
			na++
		}
	}
	mut lb := [sf_max_merge_bands]ScaledDD{}
	mut nb := 0
	b0 := sf_dd_normalize(b.b0.hi, b.b0.lo, b.b0.exp)
	if b0.hi != 0.0 {
		lb[nb] = b0
		nb++
	}
	for i := 0; i < b.extra.len && nb < sf_max_merge_bands; i++ {
		bn := sf_dd_normalize(b.extra[i].hi, b.extra[i].lo, b.extra[i].exp)
		if bn.hi != 0.0 {
			lb[nb] = bn
			nb++
		}
	}
	a.destroy()
	b.destroy()

	// Deterministic 2-way merge (descending exp, left-before-right on ties).
	mut buf := [sf_max_merge_bands]ScaledDD{}
	mut n := 0
	mut ia := 0
	mut ib := 0
	for ia < na && ib < nb && n < sf_max_merge_bands {
		if la[ia].exp >= lb[ib].exp {
			buf[n] = la[ia]
			ia++
		} else {
			buf[n] = lb[ib]
			ib++
		}
		n++
	}
	for ia < na && n < sf_max_merge_bands {
		buf[n] = la[ia]
		ia++
		n++
	}
	for ib < nb && n < sf_max_merge_bands {
		buf[n] = lb[ib]
		ib++
		n++
	}

	// Canonical fixed-point coalescing: merge any adjacent bands with exp gap <= sf_band_gap,
	// dropping exact zeros and re-inserting shifted bands in descending exp order.
	for {
		mut merged_any := false
		for i := 0; i + 1 < n; i++ {
			if buf[i].exp - buf[i + 1].exp <= sf_band_gap {
				sum := sf_dd_add_norm(buf[i], buf[i + 1])
				if sum.hi == 0.0 {
					// Both bands cancelled completely: shift tail left by 2.
					for k := i + 2; k < n; k++ {
						buf[k - 2] = buf[k]
					}
					n -= 2
				} else {
					// Replace pair with sum, shift tail left by 1, then restore descending exp order.
					buf[i] = sum
					for k := i + 2; k < n; k++ {
						buf[k - 1] = buf[k]
					}
					n--
					// Bubble up if exp increased, or down if partial cancellation lowered exp.
					mut pos := i
					for pos > 0 && buf[pos].exp > buf[pos - 1].exp {
						tmp := buf[pos - 1]
						buf[pos - 1] = buf[pos]
						buf[pos] = tmp
						pos--
					}
					for pos + 1 < n && buf[pos].exp < buf[pos + 1].exp {
						tmp := buf[pos + 1]
						buf[pos + 1] = buf[pos]
						buf[pos] = tmp
						pos++
					}
				}
				merged_any = true
				break
			}
		}
		if !merged_any {
			break
		}
	}

	if n == 0 {
		return ExpSum{}
	}
	if n == 1 {
		return ExpSum{
			b0: buf[0]
		}
	}
	mut ext := []ScaledDD{len: n - 1, cap: n - 1}
	for i := 1; i < n; i++ {
		ext[i - 1] = buf[i]
	}
	return ExpSum{
		b0:    buf[0]
		extra: ext
	}
}

@[inline]
fn sf_exp_leading_dd(e ExpSum) ScaledDD {
	lead := sf_dd_normalize(e.b0.hi, e.b0.lo, e.b0.exp)
	if lead.hi == 0.0 || e.extra.len == 0 {
		return lead
	}
	second := sf_dd_normalize(e.extra[0].hi, e.extra[0].lo, e.extra[0].exp)
	if second.hi != 0.0 && lead.exp - second.exp <= 110 {
		return sf_dd_add_norm(lead, second)
	}
	return lead
}

@[inline]
fn sf_dd_inv_sq(s f64) (f64, f64) {
	sq_hi, sq_lo := sf_two_prod(s, s)
	q1 := 1.0 / sq_hi
	p_hi, p_lo := sf_two_prod(q1, sq_hi)
	r := ((1.0 - p_hi) - p_lo) - q1 * sq_lo
	q2 := r / sq_hi
	return sf_two_sum(q1, q2)
}

@[inline]
fn sf_dd_mul_f64(a_hi f64, a_lo f64, b f64) (f64, f64) {
	p_hi, p_lo := sf_two_prod(a_hi, b)
	return sf_two_sum(p_hi, p_lo + a_lo * b)
}

@[inline]
fn sf_make_leaf(x f64, sigma f64, global_idx int) ScalarFusionNode {
	ax := if x < 0.0 { -x } else { x }
	if sigma >= 1e-60 && sigma <= 1e60 && (x == 0.0 || (ax >= 1e-60 && ax <= 1e60)) {
		w_hi, w_lo := sf_dd_inv_sq(sigma)
		mut n_dd := ScaledDD{}
		if x != 0.0 {
			nh, nl := sf_dd_mul_f64(w_hi, w_lo, x)
			n_dd = ScaledDD{
				hi:  nh
				lo:  nl
				exp: 0
			}
		}
		return ScalarFusionNode{
			w:            ScaledDD{
				hi:  w_hi
				lo:  w_lo
				exp: 0
			}
			first_x:      x
			single_sigma: sigma
			all_same:     true
			is_single:    true
			start:        global_idx
			level:        0
			num:          ExpSum{
				b0: n_dd
			}
		}
	}
	ms, es := math.frexp(sigma)
	w_hi, w_lo := sf_dd_inv_sq(ms)
	w_dd := sf_dd_normalize(w_hi, w_lo, -2 * es)
	mut n_dd := ScaledDD{}
	if x != 0.0 {
		mx, ex := math.frexp(x)
		nh, nl := sf_dd_mul_f64(w_hi, w_lo, mx)
		n_dd = sf_dd_normalize(nh, nl, ex - 2 * es)
	}
	return ScalarFusionNode{
		w:            w_dd
		first_x:      x
		single_sigma: sigma
		all_same:     true
		is_single:    true
		start:        global_idx
		level:        0
		num:          ExpSum{
			b0: n_dd
		}
	}
}

@[inline]
fn sf_merge_nodes_consume(mut left ScalarFusionNode, mut right ScalarFusionNode) ScalarFusionNode {
	merged_num := sf_exp_add_consume(mut left.num, mut right.num)
	return ScalarFusionNode{
		w:            sf_dd_add_pos(left.w, right.w)
		first_x:      left.first_x
		single_sigma: 0.0
		all_same:     left.all_same && right.all_same && left.first_x == right.first_x
		is_single:    false
		start:        left.start
		level:        left.level + 1
		num:          merged_num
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
		merged_num := sf_exp_add_consume(mut left.num, mut cur.num)
		cur = ScalarFusionNode{
			w:            sf_dd_add_pos(left.w, cur.w)
			first_x:      left.first_x
			single_sigma: 0.0
			all_same:     left.all_same && cur.all_same && left.first_x == cur.first_x
			is_single:    false
			start:        left.start
			level:        left.level
			num:          merged_num
		}
	}
	wn := sf_dd_normalize(cur.w.hi, cur.w.lo, cur.w.exp)
	if wn.hi <= 0.0 || !math.is_finite(wn.hi) || !math.is_finite(wn.lo) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion')
	}
	mut w_val := wn.hi + wn.lo
	mut w_exp := wn.exp
	if (w_exp & 1) != 0 {
		w_val *= 2.0
		w_exp--
	}
	raw_std := math.ldexp(1.0 / math.sqrt(w_val), -(w_exp / 2))
	if !math.is_finite(raw_std) || raw_std <= 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'scalar Gaussian batch fusion std_dev overflow or underflow to zero')
	}
	if cur.all_same {
		return cur.first_x, raw_std
	}
	nn := sf_exp_leading_dd(cur.num)
	if nn.hi == 0.0 {
		return 0.0, raw_std
	}
	// 106-bit double-double quotient nn / wn with exact integer exponent shift.
	q1 := nn.hi / wn.hi
	p_hi, p_lo := sf_two_prod(q1, wn.hi)
	r_hi, r_lo := sf_two_sum(nn.hi - p_hi, (nn.lo - p_lo) - q1 * wn.lo)
	q2 := (r_hi + r_lo) / wn.hi
	q_hi, q_lo := sf_two_sum(q1, q2)
	fused_mean := math.ldexp(q_hi + q_lo, nn.exp - wn.exp)
	if !math.is_finite(fused_mean) {
		return errors.new_literal(err_overflow, .invalid_input, 'overflow during scalar Gaussian batch fusion mean')
	}
	return fused_mean, raw_std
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

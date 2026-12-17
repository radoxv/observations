// Module series provides bounded telemetry observation windows (Window[T]),
// explicit overflow and ordering policies, freshness pruning, conservation-checked
// SeriesSummary accounting, and statistical Estimate[f64] reductions backed by kernels.stats.
module series

import math
import time
import base.errors
import kernels.stats
import kernels.units
import observations
import observations.provenance
import observations.quality
import observations.uncertainty

// Maximum capacity allowed for a Window[T].
pub const max_window_capacity = 1_048_576

// Local stable error codes for module observations.series (200400..200499).
pub const err_invalid_config = 200401
pub const err_uninitialized = 200402
pub const err_window_full = 200403
pub const err_clock_domain_mismatch = 200404
pub const err_non_monotonic_time = 200405
pub const err_unit_mismatch = 200406
pub const err_insufficient_samples = 200407
pub const err_invalid_observation = 200408
pub const err_out_of_bounds = 200409
pub const err_invalid_policy = 200410
pub const err_invalid_model = 200411
pub const err_invalid_source = 200412
pub const err_future_observation = 200413
pub const err_overflow = 200414
pub const err_nan_or_inf = 200415
pub const err_invalid_slot = 200416

// OverflowPolicy controls Window[T].push behaviour when len == cap. Zero value .unset fails closed.
pub enum OverflowPolicy {
	unset
	reject
	overwrite_oldest
}

// OrderPolicy controls timestamp ordering enforced by Window[T].push. Zero value .unset fails closed.
pub enum OrderPolicy {
	unset
	non_decreasing
	strictly_increasing
	unordered
}

// WindowConfig declares mandatory capacity, overflow policy, ordering policy, and expected unit.
pub struct WindowConfig {
pub:
	capacity      int
	overflow      OverflowPolicy
	order         OrderPolicy
	expected_unit units.Unit
}

// validate verifies WindowConfig invariants without mutating state.
pub fn (c WindowConfig) validate() ! {
	if c.capacity < 1 || c.capacity > max_window_capacity {
		return errors.new_literal(err_invalid_config, .invalid_input, 'window capacity out of bounds')
	}
	if c.overflow == .unset || c.order == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'unset window overflow or order policy')
	}
	if !c.expected_unit.is_valid() {
		return errors.new_literal(err_invalid_config, .invalid_input, 'expected_unit must be valid')
	}
}

// Window[T] is a fixed-capacity bounded FIFO ring of owned Observation[T] values
// enforcing homogeneous unit, homogeneous clock domain (locked on first push until clear()),
// and explicit order (checked against currently retained newest entry) and overflow policies.
// Non-copyable single-owner heap container; call destroy() idempotently under -gc none.
pub struct Window[T] {
	cfg   WindowConfig
	valid bool
mut:
	buf        []observations.Observation[T]
	head       int
	count      int
	evicted    u64
	has_domain bool
	dom        provenance.ClockDomain
	dom_id     u64
}

// new_window allocates a bounded Window[T] after validating cfg.
pub fn new_window[T](cfg WindowConfig) !Window[T] {
	cfg.validate()!
	buf := []observations.Observation[T]{len: cfg.capacity, cap: cfg.capacity}
	return Window[T]{
		cfg:   cfg
		valid: true
		buf:   buf
	}
}

// is_valid reports whether w was validly constructed and not destroyed.
pub fn (w Window[T]) is_valid() bool {
	return w.valid && w.buf.len == w.cfg.capacity && w.cfg.capacity >= 1
}

// len returns the current number of stored observations (0 <= len <= cap).
pub fn (w Window[T]) len() int {
	return w.count
}

// cap returns the fixed capacity of w (0 if uninitialized).
pub fn (w Window[T]) cap() int {
	if !w.is_valid() {
		return 0
	}
	return w.cfg.capacity
}

// is_empty reports whether w holds zero observations.
pub fn (w Window[T]) is_empty() bool {
	return w.count == 0
}

// is_full reports whether w holds cap() observations.
pub fn (w Window[T]) is_full() bool {
	return w.is_valid() && w.count == w.cfg.capacity
}

// evicted_count returns the cumulative count of observations evicted by overwrite_oldest.
pub fn (w Window[T]) evicted_count() u64 {
	return w.evicted
}

// expected_unit returns the mandatory physical Unit configured for w.
pub fn (w Window[T]) expected_unit() units.Unit {
	return w.cfg.expected_unit
}

// push validates and appends a cloned Observation[T] into w (caller retains ownership of obs).
// Error-atomic: any rejection leaves len, head, evicted, and stored observations unchanged.
pub fn (mut w Window[T]) push(obs observations.Observation[T]) ! {
	if !w.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'window is uninitialized')
	}
	if !obs.is_valid() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'observation must be valid')
	}
	ou := obs.unit()
	eu := w.cfg.expected_unit
	if !ou.dimension().equals(eu.dimension()) || ou.scale() != eu.scale()
		|| ou.offset() != eu.offset() {
		return errors.new_literal(err_unit_mismatch, .invalid_input, 'observation unit does not match window expected_unit')
	}
	st := obs.sample_time()
	if w.has_domain && (st.domain() != w.dom || st.domain_id() != w.dom_id) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'observation clock domain mismatch')
	}
	if w.count > 0 && w.cfg.order != .unordered {
		last_idx := (w.head + w.count - 1) % w.cfg.capacity
		cmp := st.compare_in_domain(w.buf[last_idx].sample_time()) or {
			errors.destroy_error(err)
			return errors.new_literal(err_clock_domain_mismatch, .conflict, 'observation clock domain comparison failed')
		}
		if w.cfg.order == .non_decreasing && cmp < 0 {
			return errors.new_literal(err_non_monotonic_time, .invalid_input, 'observation timestamp violates non_decreasing order')
		}
		if w.cfg.order == .strictly_increasing && cmp <= 0 {
			return errors.new_literal(err_non_monotonic_time, .invalid_input, 'observation timestamp violates strictly_increasing order')
		}
	}
	if w.count == w.cfg.capacity && w.cfg.overflow == .reject {
		return errors.new_literal(err_window_full, .limit_exceeded, 'window is full under reject overflow policy')
	}
	cloned := obs.clone()
	if !w.has_domain {
		w.has_domain = true
		w.dom = st.domain()
		w.dom_id = st.domain_id()
	}
	if w.count == w.cfg.capacity {
		w.buf[w.head].destroy()
		w.buf[w.head] = cloned
		w.head = (w.head + 1) % w.cfg.capacity
		w.evicted++
	} else {
		tail := (w.head + w.count) % w.cfg.capacity
		w.buf[tail] = cloned
		w.count++
	}
}

// pop removes the oldest observation and transfers ownership to the caller (or none if empty).
// Caller must call destroy() on the returned Observation[T] under -gc none.
pub fn (mut w Window[T]) pop() ?observations.Observation[T] {
	if !w.is_valid() || w.count == 0 {
		return none
	}
	out := w.buf[w.head]
	w.buf[w.head] = observations.Observation[T]{}
	w.head = (w.head + 1) % w.cfg.capacity
	w.count--
	return out
}

// at_clone returns an independent owned clone of the observation at 0 <= index < len (0 = oldest),
// or none when out of bounds or uninitialized. Caller must call destroy() under -gc none.
pub fn (w Window[T]) at_clone(index int) ?observations.Observation[T] {
	if !w.is_valid() || index < 0 || index >= w.count {
		return none
	}
	idx := (w.head + index) % w.cfg.capacity
	return w.buf[idx].clone()
}

// latest_clone returns an independent owned clone of the newest observation, or none if empty.
// Caller must call destroy() under -gc none.
pub fn (w Window[T]) latest_clone() ?observations.Observation[T] {
	if !w.is_valid() || w.count == 0 {
		return none
	}
	return w.at_clone(w.count - 1)
}

// value_at returns the payload value at 0 <= index < len (0 = oldest) with 0 heap allocations,
// or none if out of bounds, uninitialized, or absent (.unknown/.bad).
pub fn (w Window[T]) value_at(index int) ?T {
	if !w.is_valid() || index < 0 || index >= w.count {
		return none
	}
	idx := (w.head + index) % w.cfg.capacity
	return w.buf[idx].value()
}

// quality_at returns the Quality at 0 <= index < len with 0 heap allocations, or none if out of bounds.
pub fn (w Window[T]) quality_at(index int) ?quality.Quality {
	if !w.is_valid() || index < 0 || index >= w.count {
		return none
	}
	idx := (w.head + index) % w.cfg.capacity
	return w.buf[idx].quality()
}

// sample_time_at returns the SampleTime at 0 <= index < len with 0 heap allocations, or none if out of bounds.
pub fn (w Window[T]) sample_time_at(index int) ?provenance.SampleTime {
	if !w.is_valid() || index < 0 || index >= w.count {
		return none
	}
	idx := (w.head + index) % w.cfg.capacity
	return w.buf[idx].sample_time()
}

// source_view_at returns a borrowed zero-alloc SourceView at 0 <= index < len (valid while w retains the slot).
pub fn (w Window[T]) source_view_at(index int) ?provenance.SourceView {
	if !w.is_valid() || index < 0 || index >= w.count {
		return none
	}
	idx := (w.head + index) % w.cfg.capacity
	return w.buf[idx].source_view()
}

fn map_age_err(err IError) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return match c {
		observations.err_clock_domain_mismatch {
			errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
		}
		observations.err_future_observation {
			errors.new_literal(err_future_observation, .invalid_input, 'observation timestamp is in the future')
		}
		observations.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'observation age overflow')
		}
		else {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid observation timestamp or policy')
		}
	}
}

// prune_older_than destroys and removes every observation older than max_age at now.
// Error-atomic: validates now, max_age, clock domain, and non-future/representable timestamps
// across all entries first (failing closed on future samples with err_future_observation).
// Emptying via prune_older_than preserves the clock-domain lock (call clear() to reset it).
pub fn (mut w Window[T]) prune_older_than(now provenance.SampleTime, max_age time.Duration) !int {
	if !w.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'window is uninitialized')
	}
	if !now.is_valid() || i64(max_age) < 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid now timestamp or negative max_age')
	}
	if w.has_domain && (now.domain() != w.dom || now.domain_id() != w.dom_id) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'now clock domain mismatch')
	}
	for i := 0; i < w.count; i++ {
		idx := (w.head + i) % w.cfg.capacity
		_ = w.buf[idx].age_at(now) or { return map_age_err(err) }
	}
	mut kept := 0
	mut removed := 0
	for i := 0; i < w.count; i++ {
		src_idx := (w.head + i) % w.cfg.capacity
		age := w.buf[src_idx].age_at(now) or { return map_age_err(err) }
		if age > max_age {
			w.buf[src_idx].destroy()
			removed++
		} else {
			dst_idx := (w.head + kept) % w.cfg.capacity
			if dst_idx != src_idx {
				w.buf[dst_idx] = w.buf[src_idx]
				w.buf[src_idx] = observations.Observation[T]{}
			}
			kept++
		}
	}
	w.count = kept
	if kept == 0 {
		w.head = 0
	}
	return removed
}

// clear destroys all stored observations and resets the clock-domain lock while retaining
// backing capacity and preserving the lifetime evicted_count() overwrite counter.
pub fn (mut w Window[T]) clear() {
	if !w.is_valid() {
		return
	}
	for i := 0; i < w.count; i++ {
		idx := (w.head + i) % w.cfg.capacity
		w.buf[idx].destroy()
	}
	w.head = 0
	w.count = 0
	w.has_domain = false
	w.dom = .unset
	w.dom_id = 0
}

// destroy releases all stored observations and the backing ring buffer idempotently under -gc none.
pub fn (mut w Window[T]) destroy() {
	if w.buf.len > 0 {
		for i := 0; i < w.count; i++ {
			idx := (w.head + i) % w.buf.len
			w.buf[idx].destroy()
		}
	}
	if w.buf.cap > 0 {
		unsafe { w.buf.free() }
	}
	w = Window[T]{}
}

// UncertaintyMode selects the uncertainty representation attached by estimate_mean_f64.
// Zero value .unset fails closed.
pub enum UncertaintyMode {
	unset
	sample_std_dev
	standard_error
	min_max_interval
}

// ReductionConfig configures statistical window reduction into an Estimate[f64].
pub struct ReductionConfig {
pub:
	read             observations.ReadPolicy
	min_samples      int
	uncertainty_mode UncertaintyMode
}

// validate verifies ReadPolicy, uncertainty_mode != .unset, and min_samples bounds.
pub fn (c ReductionConfig) validate() ! {
	c.read.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid read policy in reduction config')
	}
	if c.uncertainty_mode == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'unset uncertainty_mode in reduction config')
	}
	if c.uncertainty_mode == .min_max_interval {
		if c.min_samples < 1 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'min_samples must be >= 1 for min_max_interval')
		}
	} else {
		if c.min_samples < 2 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'min_samples must be >= 2 for std_dev or standard_error')
		}
	}
}

// SeriesSummary accounts for every sample in a Window[f64] at a given instant and policy.
// Total deterministic classification precedence per sample (after validating clock domain
// and non-future/representable age across all entries):
//   1. !obs.has_value() (.unknown / .bad) -> absent_count
//   2. age > policy.max_age               -> stale_count (age-expired)
//   3. !quality.is_usable(policy.usability) -> rejected_quality_count (includes in-age Status.stale)
//   4. otherwise                          -> usable_count (contributes to combined_quality)
// If usable_count == 0, combined_quality is quality.unknown(.insufficient_samples).
// Conservation invariant: usable_count + absent_count + stale_count + rejected_quality_count == total_count.
pub struct SeriesSummary {
pub:
	total_count            int
	usable_count           int
	absent_count           int
	stale_count            int
	rejected_quality_count int
	combined_quality       quality.Quality
}

fn validate_read_window[T](win &Window[T], now provenance.SampleTime, policy observations.ReadPolicy) ! {
	if !win.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'window is uninitialized')
	}
	policy.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid read policy')
	}
	if !now.is_valid() {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid now timestamp')
	}
	if win.has_domain && (now.domain() != win.dom || now.domain_id() != win.dom_id) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'now clock domain mismatch')
	}
	for i := 0; i < win.count; i++ {
		idx := (win.head + i) % win.cfg.capacity
		_ = win.buf[idx].age_at(now) or { return map_age_err(err) }
	}
}

// summarize_f64 classifies every sample in win against now and policy without mutating win.
// Fails closed on invalid win/now/policy, clock domain mismatch, future sample, or age overflow.
pub fn summarize_f64(win &Window[f64], now provenance.SampleTime, policy observations.ReadPolicy) !SeriesSummary {
	validate_read_window[f64](win, now, policy)!
	mut usable := 0
	mut absent := 0
	mut stale := 0
	mut rejected := 0
	mut combined_qual := quality.valid()
	for i := 0; i < win.count; i++ {
		idx := (win.head + i) % win.cfg.capacity
		obs := &win.buf[idx]
		if !obs.has_value() {
			absent++
			continue
		}
		age := obs.age_at(now) or { return map_age_err(err) }
		if age > policy.max_age {
			stale++
			continue
		}
		q := obs.quality()
		is_use := q.is_usable(policy.usability) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
		}
		if !is_use {
			rejected++
			continue
		}
		usable++
		combined_qual = quality.combine(combined_qual, q) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_observation, .invalid_input, 'failed to combine sample quality')
		}
	}
	if usable == 0 {
		combined_qual = quality.unknown(.insufficient_samples) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to construct unknown quality')
		}
	}
	return SeriesSummary{
		total_count:            win.count
		usable_count:           usable
		absent_count:           absent
		stale_count:            stale
		rejected_quality_count: rejected
		combined_quality:       combined_qual
	}
}

struct UsableSample {
	ok   bool
	val  f64
	qual quality.Quality
	ts   provenance.SampleTime
}

fn usable_f64_at(win &Window[f64], index int, now provenance.SampleTime, policy observations.ReadPolicy) !UsableSample {
	idx := (win.head + index) % win.cfg.capacity
	obs := &win.buf[idx]
	if !obs.has_value() {
		return UsableSample{}
	}
	age := obs.age_at(now) or { return map_age_err(err) }
	if age > policy.max_age {
		return UsableSample{}
	}
	q := obs.quality()
	is_use := q.is_usable(policy.usability) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
	}
	if !is_use {
		return UsableSample{}
	}
	val := obs.value() or {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'missing usable observation value')
	}
	return UsableSample{
		ok:   true
		val:  val
		qual: q
		ts:   obs.sample_time()
	}
}

struct SeriesTerm {
	m   f64
	exp int
}

struct SeriesDD {
	hi  f64
	lo  f64
	exp int
}

const series_max_exp_buf = 64
const series_compress_trigger = 52

@[inline]
fn series_term_from_scaled(val f64, exp int) SeriesTerm {
	if val == 0.0 {
		return SeriesTerm{}
	}
	m, e := math.frexp(val)
	return SeriesTerm{
		m:   m
		exp: exp + e
	}
}

@[inline]
fn series_term_two_sum(a SeriesTerm, b SeriesTerm) (SeriesTerm, SeriesTerm) {
	if a.m == 0.0 {
		return b, SeriesTerm{}
	}
	if b.m == 0.0 {
		return a, SeriesTerm{}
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
	hi := if s == 0.0 { SeriesTerm{} } else { series_term_from_scaled(s, x.exp) }
	lo := if err == 0.0 { SeriesTerm{} } else { series_term_from_scaled(err, x.exp) }
	if hi.m == 0.0 {
		return lo, SeriesTerm{}
	}
	return hi, lo
}

@[inline]
fn series_dd_norm(hi f64, lo f64, exp int) SeriesDD {
	if hi == 0.0 && lo == 0.0 {
		return SeriesDD{}
	}
	s := hi + lo
	if s == 0.0 {
		return SeriesDD{}
	}
	ah := if hi < 0.0 { -hi } else { hi }
	al := if lo < 0.0 { -lo } else { lo }
	e := if ah >= al { lo - (s - hi) } else { hi - (s - lo) }
	mh, sh := math.frexp(s)
	ml := math.ldexp(e, -sh)
	return SeriesDD{
		hi:  mh
		lo:  ml
		exp: exp + sh
	}
}

@[inline]
fn series_dd_from_f64(x f64) SeriesDD {
	if x == 0.0 {
		return SeriesDD{}
	}
	m, e := math.frexp(x)
	return SeriesDD{
		hi:  m
		lo:  0.0
		exp: e
	}
}

@[inline]
fn series_dd_neg(a SeriesDD) SeriesDD {
	return SeriesDD{
		hi:  -a.hi
		lo:  -a.lo
		exp: a.exp
	}
}

@[inline]
fn series_two_sum(a f64, b f64) (f64, f64) {
	s := a + b
	v := s - a
	e := (a - (s - v)) + (b - v)
	return s, e
}

@[inline]
fn series_dd_add(a SeriesDD, b SeriesDD) SeriesDD {
	if a.hi == 0.0 {
		return b
	}
	if b.hi == 0.0 {
		return a
	}
	x := if a.exp >= b.exp { a } else { b }
	y := if a.exp >= b.exp { b } else { a }
	diff := x.exp - y.exp
	if diff > 110 {
		return x
	}
	yh := math.ldexp(y.hi, -diff)
	yl := math.ldexp(y.lo, -diff)
	s1, s2 := series_two_sum(x.hi, yh)
	t1, t2 := series_two_sum(x.lo, yl)
	v1, v2 := series_two_sum(s1, s2 + t1)
	r_hi, r_lo := series_two_sum(v1, v2 + t2)
	return series_dd_norm(r_hi, r_lo, x.exp)
}

@[inline]
fn series_dd_mul(a SeriesDD, b SeriesDD) SeriesDD {
	if a.hi == 0.0 || b.hi == 0.0 {
		return SeriesDD{}
	}
	ph := a.hi * b.hi
	pl := math.fma(a.hi, b.hi, -ph)
	return series_dd_norm(ph, pl + a.hi * b.lo + a.lo * b.hi, a.exp + b.exp)
}

@[inline]
fn series_dd_div(a SeriesDD, b SeriesDD) SeriesDD {
	if a.hi == 0.0 {
		return SeriesDD{}
	}
	q1 := a.hi / b.hi
	ph := q1 * b.hi
	pl := math.fma(q1, b.hi, -ph)
	r1 := a.hi - ph
	r2 := (a.lo - pl) - q1 * b.lo
	q2 := (r1 + r2) / b.hi
	return series_dd_norm(q1, q2, a.exp - b.exp)
}

@[inline]
fn series_dd_sqrt(a SeriesDD) SeriesDD {
	if a.hi <= 0.0 {
		return SeriesDD{}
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
	ph := x * x
	pl := math.fma(x, x, -ph)
	r_hi, r_lo := series_two_sum(m_hi - ph, m_lo - pl)
	dx := (r_hi + r_lo) / (2.0 * x)
	return series_dd_norm(x, dx, e / 2)
}

fn series_dd_to_f64_exact(a SeriesDD) f64 {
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

@[inline]
fn series_prod_terms(a f64, b f64, extra_exp int) (SeriesTerm, SeriesTerm) {
	if a == 0.0 || b == 0.0 {
		return SeriesTerm{}, SeriesTerm{}
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	p := ma * mb
	e := math.fma(ma, mb, -p)
	exp := ea + eb + extra_exp
	return series_term_from_scaled(p, exp), series_term_from_scaled(e, exp)
}

// Exact sign of 2*sum(base[0..base_n)) - (r + adj)*count_f using a local stack expansion.
fn series_sum_midpoint_sign(base [series_max_exp_buf]SeriesTerm, base_n int, r f64, adj f64, count_f f64) int {
	mut buf := [series_max_exp_buf]SeriesTerm{}
	mut n := base_n
	for i := 0; i < base_n; i++ {
		buf[i] = SeriesTerm{
			m:   base[i].m
			exp: base[i].exp + 1
		}
	}
	r_hi, r_lo := series_prod_terms(-r, count_f, 0)
	a_hi, a_lo := series_prod_terms(-adj, count_f, 0)
	adds := [r_lo, r_hi, a_lo, a_hi]!
	for t in adds {
		if t.m == 0.0 {
			continue
		}
		mut q := t
		mut out := 0
		for k := 0; k < n; k++ {
			hi, lo := series_term_two_sum(q, buf[k])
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
		mut cq := buf[n - 1]
		mut bottom := n - 1
		for k := n - 2; k >= 0; k-- {
			hi, lo := series_term_two_sum(cq, buf[k])
			if lo.m != 0.0 {
				buf[bottom] = hi
				bottom--
				cq = lo
			} else {
				cq = hi
			}
		}
		buf[bottom] = cq
		mut top_idx := 0
		for k := bottom + 1; k < n; k++ {
			hi, lo := series_term_two_sum(buf[k], cq)
			if lo.m != 0.0 {
				buf[top_idx] = lo
				top_idx++
			}
			cq = hi
		}
		if cq.m != 0.0 {
			buf[top_idx] = cq
			top_idx++
		}
		n = top_idx
	}
	if n == 0 {
		return 0
	}
	return if buf[n - 1].m > 0.0 { 1 } else { -1 }
}

fn map_new_estimate_err(err IError) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	if c == observations.err_nan_or_inf || c == observations.err_overflow {
		return errors.new_literal(err_overflow, .invalid_input, 'estimate value or uncertainty overflow')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'failed to construct estimate')
}

// estimate_mean_f64 reduces fresh usable samples in win into an Estimate[f64] using an
// exact stack-allocated Shewchuk expansion for the sample mean (0.5-ULP rounded, immune
// to catastrophic cancellation across +/-max_f64), centered/scaled kernels.stats.Moments
// with a 106-bit exponent-separated variance fallback for sample_std_dev/standard_error,
// and semilattice quality join.
// Freshness monotonicity: the returned Estimate's SampleTime is the oldest contributing
// usable sample's SampleTime, never rejuvenating near-expired data.
pub fn estimate_mean_f64(win &Window[f64], source provenance.Source, model provenance.ModelRef, now provenance.SampleTime, cfg ReductionConfig) !observations.Estimate[f64] {
	if !win.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'window is uninitialized')
	}
	if !source.is_valid() {
		return errors.new_literal(err_invalid_source, .invalid_input, 'source must be valid')
	}
	if !model.is_valid() {
		return errors.new_literal(err_invalid_model, .invalid_input, 'model must be valid')
	}
	if !now.is_valid() {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid now timestamp')
	}
	cfg.validate()!
	if win.has_domain && (now.domain() != win.dom || now.domain_id() != win.dom_id) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'now clock domain mismatch')
	}
	for i := 0; i < win.count; i++ {
		idx := (win.head + i) % win.cfg.capacity
		_ = win.buf[idx].age_at(now) or { return map_age_err(err) }
	}

	mut usable_count := 0
	mut combined_qual := quality.valid()
	mut has_oldest := false
	mut oldest_ts := provenance.SampleTime{}
	mut x0 := 0.0
	mut min_val := 0.0
	mut max_val := 0.0
	mut shift_overflow := false
	mut max_abs_shift := 0.0
	mut sum_buf := [series_max_exp_buf]SeriesTerm{}
	mut sum_n := 0

	for i := 0; i < win.count; i++ {
		s := usable_f64_at(win, i, now, cfg.read)!
		if !s.ok {
			continue
		}
		if !math.is_finite(s.val) {
			return errors.new_literal(err_overflow, .invalid_input, 'moments add overflow or non-finite value')
		}
		if usable_count == 0 {
			x0 = s.val
			min_val = s.val
			max_val = s.val
		} else {
			if s.val < min_val {
				min_val = s.val
			}
			if s.val > max_val {
				max_val = s.val
			}
		}
		diff := s.val - x0
		if !math.is_finite(diff) {
			shift_overflow = true
		} else if math.abs(diff) > max_abs_shift {
			max_abs_shift = math.abs(diff)
		}
		st_term := series_term_from_scaled(s.val, 0)
		if st_term.m != 0.0 {
			mut q := st_term
			mut out := 0
			for k := 0; k < sum_n; k++ {
				hi, lo := series_term_two_sum(q, sum_buf[k])
				if lo.m != 0.0 {
					sum_buf[out] = lo
					out++
				}
				q = hi
			}
			if q.m != 0.0 {
				sum_buf[out] = q
				out++
			}
			sum_n = out
			if sum_n >= series_compress_trigger {
				mut cq := sum_buf[sum_n - 1]
				mut bottom := sum_n - 1
				for k := sum_n - 2; k >= 0; k-- {
					hi, lo := series_term_two_sum(cq, sum_buf[k])
					if lo.m != 0.0 {
						sum_buf[bottom] = hi
						bottom--
						cq = lo
					} else {
						cq = hi
					}
				}
				sum_buf[bottom] = cq
				mut top_idx := 0
				for k := bottom + 1; k < sum_n; k++ {
					hi, lo := series_term_two_sum(sum_buf[k], cq)
					if lo.m != 0.0 {
						sum_buf[top_idx] = lo
						top_idx++
					}
					cq = hi
				}
				if cq.m != 0.0 {
					sum_buf[top_idx] = cq
					top_idx++
				}
				sum_n = top_idx
			}
		}
		combined_qual = quality.combine(combined_qual, s.qual) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_observation, .invalid_input, 'failed to combine sample quality')
		}
		if !has_oldest {
			has_oldest = true
			oldest_ts = s.ts
		} else {
			cmp := s.ts.compare_in_domain(oldest_ts) or {
				errors.destroy_error(err)
				return errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain comparison failed')
			}
			if cmp < 0 {
				oldest_ts = s.ts
			}
		}
		usable_count++
	}
	if usable_count < cfg.min_samples {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'insufficient usable samples for reduction')
	}

	if sum_n > 1 {
		mut cq := sum_buf[sum_n - 1]
		mut bottom := sum_n - 1
		for k := sum_n - 2; k >= 0; k-- {
			hi, lo := series_term_two_sum(cq, sum_buf[k])
			if lo.m != 0.0 {
				sum_buf[bottom] = hi
				bottom--
				cq = lo
			} else {
				cq = hi
			}
		}
		sum_buf[bottom] = cq
		mut top_idx := 0
		for k := bottom + 1; k < sum_n; k++ {
			hi, lo := series_term_two_sum(sum_buf[k], cq)
			if lo.m != 0.0 {
				sum_buf[top_idx] = lo
				top_idx++
			}
			cq = hi
		}
		if cq.m != 0.0 {
			sum_buf[top_idx] = cq
			top_idx++
		}
		sum_n = top_idx
	}
	mut sum_dd := SeriesDD{}
	if sum_n >= 1 {
		top := sum_buf[sum_n - 1]
		sum_dd = SeriesDD{
			hi:  top.m
			lo:  0.0
			exp: top.exp
		}
		if sum_n >= 2 {
			sec := sum_buf[sum_n - 2]
			sum_dd = series_dd_add(sum_dd, SeriesDD{
				hi:  sec.m
				lo:  0.0
				exp: sec.exp
			})
		}
		if sum_n >= 3 {
			trd := sum_buf[sum_n - 3]
			sum_dd = series_dd_add(sum_dd, SeriesDD{
				hi:  trd.m
				lo:  0.0
				exp: trd.exp
			})
		}
	}
	count_f := f64(usable_count)
	mean_dd := series_dd_div(sum_dd, series_dd_from_f64(count_f))
	mut mean := series_dd_to_f64_exact(mean_dd)
	if !math.is_finite(mean) {
		return errors.new_literal(err_overflow, .invalid_input, 'non-finite mean')
	}
	// Certify 0.5-ULP nearest-even rounding against the full exact sum_buf (preserving tails > 110 bits below top).
	if sum_n > 0 {
		m_norm := if mean == 0.0 { 0.0 } else { mean }
		s0 := series_sum_midpoint_sign(sum_buf, sum_n, m_norm, m_norm, count_f)
		if s0 != 0 {
			adj := math.nextafter(m_norm, if s0 > 0 { math.inf(1) } else { math.inf(-1) })
			if math.is_finite(adj) {
				sm := series_sum_midpoint_sign(sum_buf, sum_n, m_norm, adj, count_f)
				is_odd := (math.f64_bits(m_norm) & u64(1)) == 1
				if (s0 > 0 && (sm > 0 || (sm == 0 && is_odd)))
					|| (s0 < 0 && (sm < 0 || (sm == 0 && is_odd))) {
					mean = adj
				}
			}
		}
	}

	mut unc := uncertainty.Uncertainty{}
	if cfg.uncertainty_mode == .min_max_interval {
		iv := uncertainty.new_interval(min_val, max_val) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'invalid min_max_interval bounds')
		}
		unc = uncertainty.from_interval(iv) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'invalid interval uncertainty')
		}
	} else if cfg.uncertainty_mode == .sample_std_dev || cfg.uncertainty_mode == .standard_error {
		mut sigma := 0.0
		if !shift_overflow {
			mut scale := 1.0
			if max_abs_shift > 1e100 || (max_abs_shift > 0.0 && max_abs_shift < 1e-100) {
				scale = max_abs_shift
			}
			mut moments := stats.new_moments(.reject) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize moments')
			}
			for i := 0; i < win.count; i++ {
				s := usable_f64_at(win, i, now, cfg.read)!
				if !s.ok {
					continue
				}
				moments.add((s.val - x0) / scale) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'moments add overflow or non-finite value')
				}
			}
			sd_scaled := moments.std_dev(1) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'moments std_dev overflow')
			}
			base_sd := if cfg.uncertainty_mode == .standard_error {
				sd_scaled / math.sqrt(f64(usable_count))
			} else {
				sd_scaled
			}
			sigma = base_sd * scale
		}
		if shift_overflow || !math.is_finite(sigma) {
			// 106-bit exponent-separated variance sum avoids both shift overflow and
			// boundary false overflows near max_f64.
			neg_mean := series_dd_neg(mean_dd)
			mut sum_sq := SeriesDD{}
			for i := 0; i < win.count; i++ {
				s := usable_f64_at(win, i, now, cfg.read)!
				if !s.ok {
					continue
				}
				d := series_dd_add(series_dd_from_f64(s.val), neg_mean)
				sum_sq = series_dd_add(sum_sq, series_dd_mul(d, d))
			}
			denom := if cfg.uncertainty_mode == .standard_error {
				series_dd_mul(series_dd_from_f64(f64(usable_count)), series_dd_from_f64(f64(usable_count - 1)))
			} else {
				series_dd_from_f64(f64(usable_count - 1))
			}
			sigma = series_dd_to_f64_exact(series_dd_sqrt(series_dd_div(sum_sq, denom)))
		}
		if !math.is_finite(sigma) {
			return errors.new_literal(err_overflow, .invalid_input, 'non-finite sample uncertainty')
		}
		unc = uncertainty.from_std_dev(sigma) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'invalid sample uncertainty')
		}
	} else {
		return errors.new_literal(err_invalid_config, .invalid_input, 'unset uncertainty_mode')
	}
	defer {
		unc.destroy()
	}
	return observations.new_estimate[f64](mean, source, model, oldest_ts, win.expected_unit(),
		combined_qual, unc) or { return map_new_estimate_err(err) }
}

// collect_fresh_values_into copies fresh usable observation values from win into caller-provided dst.
// Error-atomic: validates domain, non-future timestamps, and dst capacity before writing any element.
pub fn collect_fresh_values_into[T](win &Window[T], now provenance.SampleTime, mut dst []T, policy observations.ReadPolicy) !int {
	validate_read_window[T](win, now, policy)!
	mut usable := 0
	for i := 0; i < win.count; i++ {
		idx := (win.head + i) % win.cfg.capacity
		obs := &win.buf[idx]
		if !obs.has_value() {
			continue
		}
		age := obs.age_at(now) or { return map_age_err(err) }
		if age > policy.max_age {
			continue
		}
		is_use := obs.quality().is_usable(policy.usability) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
		}
		if !is_use {
			continue
		}
		usable++
	}
	if usable > dst.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'destination slice too small for fresh values')
	}
	mut written := 0
	for i := 0; i < win.count; i++ {
		idx := (win.head + i) % win.cfg.capacity
		obs := &win.buf[idx]
		if !obs.has_value() {
			continue
		}
		age := obs.age_at(now) or { return map_age_err(err) }
		if age > policy.max_age {
			continue
		}
		is_use := obs.quality().is_usable(policy.usability) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
		}
		if !is_use {
			continue
		}
		val := obs.value() or {
			return errors.new_literal(err_invalid_observation, .invalid_input, 'missing usable observation value')
		}
		dst[written] = val
		written++
	}
	return written
}

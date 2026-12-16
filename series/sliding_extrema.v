// Bounded O(1) amortized sliding window extrema (min/max) over finite f64 samples
// backed by dual monotonic ring deques with zero post-init allocations, IEEE-754
// total-order signed-zero determinism (-0.0 < +0.0), and optional monotonic
// time-horizon expiration (TimedSlidingExtrema).
module series

import math
import time
import base.errors
import observations.provenance

// Extrema holds the exact minimum and maximum of active samples in a sliding window.
// Pure value type; 0 heap allocations.
pub struct Extrema {
pub:
	min f64
	max f64
}

// SlidingExtremaConfig declares the fixed maximum window width W for a SlidingExtrema.
// Zero value fails closed via validate().
pub struct SlidingExtremaConfig {
pub:
	window_size int
}

// validate verifies SlidingExtremaConfig invariants without mutating state.
pub fn (c SlidingExtremaConfig) validate() ! {
	if c.window_size < 1 || c.window_size > max_window_capacity {
		return errors.new_literal(err_invalid_config, .invalid_input, 'sliding extrema window_size out of bounds')
	}
}

struct ExtremaNode {
mut:
	seq u64
	val f64
}

// IEEE-754 total-order comparisons on finite f64 where -0.0 < +0.0.
// Avoids cross-TU math.signbit calls on all non-zero floats.
@[inline]
fn extrema_total_ge(a f64, b f64) bool {
	if a != b {
		return a > b
	}
	if a == 0.0 {
		return !(math.signbit(a) && !math.signbit(b))
	}
	return true
}

@[inline]
fn extrema_total_le(a f64, b f64) bool {
	if a != b {
		return a < b
	}
	if a == 0.0 {
		return !(!math.signbit(a) && math.signbit(b))
	}
	return true
}

@[inline]
fn extrema_span(mn f64, mx f64) !f64 {
	d := mx - mn
	if !math.is_finite(d) {
		return errors.new_literal(err_overflow, .invalid_input, 'sliding extrema span overflow')
	}
	return if d <= 0.0 { 0.0 } else { d }
}

// SlidingExtrema maintains the exact running minimum and maximum of a bounded
// count-based sliding window of finite f64 samples in amortized O(1) time per
// push/eviction and O(1) worst-case time per query, with zero post-init heap
// allocations. Signed zeros follow IEEE-754 total order (-0.0 < +0.0), making
// min() and max() invariant to arrival order of equal-magnitude zeros.
// Non-copyable single-owner heap container; call destroy() idempotently under -gc none.
pub struct SlidingExtrema {
	cfg   SlidingExtremaConfig
	valid bool
mut:
	ring       []f64
	min_dq     []ExtremaNode
	max_dq     []ExtremaNode
	head       int
	count      int
	min_head   int
	min_tail   int
	min_len    int
	max_head   int
	max_tail   int
	max_len    int
	oldest_seq u64
	next_seq   u64
	evicted    u64
}

// new_sliding_extrema pre-allocates a fixed-capacity SlidingExtrema after validating cfg.
pub fn new_sliding_extrema(cfg SlidingExtremaConfig) !SlidingExtrema {
	cfg.validate()!
	w := cfg.window_size
	ring := []f64{len: w, cap: w}
	min_dq := []ExtremaNode{len: w, cap: w}
	max_dq := []ExtremaNode{len: w, cap: w}
	return SlidingExtrema{
		cfg:        cfg
		valid:      true
		ring:       ring
		min_dq:     min_dq
		max_dq:     max_dq
		oldest_seq: 1
		next_seq:   1
	}
}

// is_valid reports whether e was validly constructed and not destroyed.
pub fn (e SlidingExtrema) is_valid() bool {
	return e.valid && e.cfg.window_size >= 1 && e.cfg.window_size <= max_window_capacity
		&& e.ring.len == e.cfg.window_size && e.min_dq.len == e.cfg.window_size
		&& e.max_dq.len == e.cfg.window_size
}

// len returns the current number of active samples (0 <= len <= cap).
pub fn (e SlidingExtrema) len() int {
	return e.count
}

// cap returns the fixed maximum window capacity W (0 if uninitialized).
pub fn (e SlidingExtrema) cap() int {
	if !e.is_valid() {
		return 0
	}
	return e.cfg.window_size
}

// is_empty reports whether e holds zero samples.
pub fn (e SlidingExtrema) is_empty() bool {
	return e.count == 0
}

// is_full reports whether e holds cap() active samples.
pub fn (e SlidingExtrema) is_full() bool {
	return e.is_valid() && e.count == e.cfg.window_size
}

// evicted_count returns the cumulative count of samples evicted by full-window push().
pub fn (e SlidingExtrema) evicted_count() u64 {
	return e.evicted
}

// push validates and inserts finite val in amortized O(1) time, automatically
// evicting the oldest active sample when len() == cap().
// Error-atomic: rejects uninitialized state, NaN/Inf, or sequence overflow without mutation.
pub fn (mut e SlidingExtrema) push(val f64) ! {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding extrema is uninitialized')
	}
	if !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'sliding extrema value must be finite')
	}
	if e.next_seq == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'sliding extrema sequence counter overflow')
	}
	w := e.cfg.window_size
	seq := e.next_seq
	e.next_seq++
	if e.count == w {
		evict_seq := e.oldest_seq
		e.oldest_seq++
		e.evicted++
		e.ring[e.head] = val
		e.head++
		if e.head == w {
			e.head = 0
		}
		if e.min_len > 0 && e.min_dq[e.min_head].seq == evict_seq {
			e.min_head++
			if e.min_head == w {
				e.min_head = 0
			}
			e.min_len--
		}
		if e.max_len > 0 && e.max_dq[e.max_head].seq == evict_seq {
			e.max_head++
			if e.max_head == w {
				e.max_head = 0
			}
			e.max_len--
		}
	} else {
		mut tail := e.head + e.count
		if tail >= w {
			tail -= w
		}
		e.ring[tail] = val
		e.count++
	}
	for e.min_len > 0 {
		mut back := e.min_tail - 1
		if back < 0 {
			back = w - 1
		}
		if extrema_total_ge(e.min_dq[back].val, val) {
			e.min_tail = back
			e.min_len--
		} else {
			break
		}
	}
	e.min_dq[e.min_tail] = ExtremaNode{
		seq: seq
		val: val
	}
	e.min_tail++
	if e.min_tail == w {
		e.min_tail = 0
	}
	e.min_len++

	for e.max_len > 0 {
		mut back := e.max_tail - 1
		if back < 0 {
			back = w - 1
		}
		if extrema_total_le(e.max_dq[back].val, val) {
			e.max_tail = back
			e.max_len--
		} else {
			break
		}
	}
	e.max_dq[e.max_tail] = ExtremaNode{
		seq: seq
		val: val
	}
	e.max_tail++
	if e.max_tail == w {
		e.max_tail = 0
	}
	e.max_len++
}

// pop_oldest removes and returns the oldest active sample in O(1) time,
// or none when e is uninitialized or empty.
pub fn (mut e SlidingExtrema) pop_oldest() ?f64 {
	if !e.is_valid() || e.count == 0 {
		return none
	}
	w := e.cfg.window_size
	val := e.ring[e.head]
	evict_seq := e.oldest_seq
	e.oldest_seq++
	e.head++
	if e.head == w {
		e.head = 0
	}
	e.count--
	if e.min_len > 0 && e.min_dq[e.min_head].seq == evict_seq {
		e.min_head++
		if e.min_head == w {
			e.min_head = 0
		}
		e.min_len--
	}
	if e.max_len > 0 && e.max_dq[e.max_head].seq == evict_seq {
		e.max_head++
		if e.max_head == w {
			e.max_head = 0
		}
		e.max_len--
	}
	return val
}

// min returns the exact minimum of active samples in O(1) time.
pub fn (e SlidingExtrema) min() !f64 {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding extrema is uninitialized')
	}
	if e.count == 0 {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'sliding extrema window is empty')
	}
	return e.min_dq[e.min_head].val
}

// max returns the exact maximum of active samples in O(1) time.
pub fn (e SlidingExtrema) max() !f64 {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding extrema is uninitialized')
	}
	if e.count == 0 {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'sliding extrema window is empty')
	}
	return e.max_dq[e.max_head].val
}

// extrema returns both exact minimum and maximum of active samples in O(1) time.
pub fn (e SlidingExtrema) extrema() !Extrema {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding extrema is uninitialized')
	}
	if e.count == 0 {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'sliding extrema window is empty')
	}
	return Extrema{
		min: e.min_dq[e.min_head].val
		max: e.max_dq[e.max_head].val
	}
}

// span returns max() - min() in O(1) time, failing closed with err_overflow on finite overflow.
pub fn (e SlidingExtrema) span() !f64 {
	ext := e.extrema()!
	return extrema_span(ext.min, ext.max)
}

// clear removes all active samples in O(1) time, retaining backing capacity and
// preserving evicted_count().
pub fn (mut e SlidingExtrema) clear() {
	if !e.is_valid() {
		return
	}
	e.head = 0
	e.count = 0
	e.min_head = 0
	e.min_tail = 0
	e.min_len = 0
	e.max_head = 0
	e.max_tail = 0
	e.max_len = 0
	e.oldest_seq = e.next_seq
}

// destroy releases all pre-allocated buffers idempotently under -gc none.
pub fn (mut e SlidingExtrema) destroy() {
	if e.ring.cap > 0 {
		unsafe { e.ring.free() }
	}
	if e.min_dq.cap > 0 {
		unsafe { e.min_dq.free() }
	}
	if e.max_dq.cap > 0 {
		unsafe { e.max_dq.free() }
	}
	e = SlidingExtrema{}
}

// TimedSlidingExtremaConfig configures a bounded monotonic time-horizon extrema tracker.
// Zero value fails closed via validate().
pub struct TimedSlidingExtremaConfig {
pub:
	capacity int
	max_age  time.Duration
	overflow OverflowPolicy
}

// validate verifies capacity, non-negative max_age, and non-.unset overflow policy.
pub fn (c TimedSlidingExtremaConfig) validate() ! {
	if c.capacity < 1 || c.capacity > max_window_capacity {
		return errors.new_literal(err_invalid_config, .invalid_input, 'timed sliding extrema capacity out of bounds')
	}
	if i64(c.max_age) < 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'timed sliding extrema max_age cannot be negative')
	}
	if c.overflow == .unset {
		return errors.new_literal(err_invalid_config, .invalid_input, 'unset timed sliding extrema overflow policy')
	}
}

struct TimedExtremaEntry {
mut:
	val f64
	ts  provenance.SampleTime
}

// TimedSlidingExtrema maintains exact running min() and max() over a bounded,
// single-clock-domain monotonic time horizon [now - max_age, now] in amortized
// O(1) time per sample and expiration, with zero post-init heap allocations.
// Fails closed on clock-domain mismatch, regressive sample timestamps, regressive
// prune instants, future samples, non-finite values, or age overflow without
// partial mutation.
// Non-copyable single-owner heap container; call destroy() idempotently under -gc none.
pub struct TimedSlidingExtrema {
	cfg   TimedSlidingExtremaConfig
	valid bool
mut:
	ring        []TimedExtremaEntry
	min_dq      []ExtremaNode
	max_dq      []ExtremaNode
	head        int
	count       int
	min_head    int
	min_tail    int
	min_len     int
	max_head    int
	max_tail    int
	max_len     int
	oldest_seq  u64
	next_seq    u64
	evicted     u64
	expired     u64
	has_domain  bool
	dom         provenance.ClockDomain
	dom_id      u64
	has_last_ts bool
	last_ts     provenance.SampleTime
	has_last_nw bool
	last_nw     provenance.SampleTime
}

// new_timed_sliding_extrema pre-allocates a bounded TimedSlidingExtrema after validating cfg.
pub fn new_timed_sliding_extrema(cfg TimedSlidingExtremaConfig) !TimedSlidingExtrema {
	cfg.validate()!
	w := cfg.capacity
	ring := []TimedExtremaEntry{len: w, cap: w}
	min_dq := []ExtremaNode{len: w, cap: w}
	max_dq := []ExtremaNode{len: w, cap: w}
	return TimedSlidingExtrema{
		cfg:        cfg
		valid:      true
		ring:       ring
		min_dq:     min_dq
		max_dq:     max_dq
		oldest_seq: 1
		next_seq:   1
	}
}

// is_valid reports whether e was validly constructed and not destroyed.
pub fn (e TimedSlidingExtrema) is_valid() bool {
	return e.valid && e.cfg.capacity >= 1 && e.cfg.capacity <= max_window_capacity
		&& i64(e.cfg.max_age) >= 0 && e.cfg.overflow != .unset && e.ring.len == e.cfg.capacity
		&& e.min_dq.len == e.cfg.capacity && e.max_dq.len == e.cfg.capacity
}

// len returns the current number of active samples (0 <= len <= cap).
pub fn (e TimedSlidingExtrema) len() int {
	return e.count
}

// cap returns the fixed maximum capacity (0 if uninitialized).
pub fn (e TimedSlidingExtrema) cap() int {
	if !e.is_valid() {
		return 0
	}
	return e.cfg.capacity
}

// is_empty reports whether e holds zero active samples.
pub fn (e TimedSlidingExtrema) is_empty() bool {
	return e.count == 0
}

// is_full reports whether e holds cap() active samples.
pub fn (e TimedSlidingExtrema) is_full() bool {
	return e.is_valid() && e.count == e.cfg.capacity
}

// evicted_count returns the cumulative count of samples evicted by capacity overwrite_oldest.
pub fn (e TimedSlidingExtrema) evicted_count() u64 {
	return e.evicted
}

// expired_count returns the cumulative count of samples expired by max_age pruning.
pub fn (e TimedSlidingExtrema) expired_count() u64 {
	return e.expired
}

fn map_timed_extrema_time_err(err IError) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return match c {
		provenance.err_clock_domain_mismatch {
			errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
		}
		provenance.err_future_sample {
			errors.new_literal(err_future_observation, .invalid_input, 'sample timestamp is in the future')
		}
		provenance.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'sample age overflow')
		}
		else {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid sample timestamp')
		}
	}
}

fn (mut e TimedSlidingExtrema) drop_front() {
	w := e.cfg.capacity
	evict_seq := e.oldest_seq
	e.oldest_seq++
	e.head++
	if e.head == w {
		e.head = 0
	}
	e.count--
	if e.min_len > 0 && e.min_dq[e.min_head].seq == evict_seq {
		e.min_head++
		if e.min_head == w {
			e.min_head = 0
		}
		e.min_len--
	}
	if e.max_len > 0 && e.max_dq[e.max_head].seq == evict_seq {
		e.max_head++
		if e.max_head == w {
			e.max_head = 0
		}
		e.max_len--
	}
}

// push validates (val, at), expires any samples older than max_age at at, and
// inserts (val, at) in amortized O(1) time.
// Error-atomic: any validation, clock-domain, monotonicity, overflow, or .reject
// capacity failure leaves all active entries, counters, and monotonic horizons untouched.
pub fn (mut e TimedSlidingExtrema) push(val f64, at provenance.SampleTime) ! {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'timed sliding extrema is uninitialized')
	}
	if !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'timed sliding extrema value must be finite')
	}
	if !at.is_valid() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'sample timestamp must be valid')
	}
	if e.next_seq == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'timed sliding extrema sequence counter overflow')
	}
	if e.has_domain && (at.domain() != e.dom || at.domain_id() != e.dom_id) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'sample clock domain mismatch')
	}
	if e.has_last_ts {
		cmp_ts := at.compare_in_domain(e.last_ts) or { return map_timed_extrema_time_err(err) }
		if cmp_ts < 0 {
			return errors.new_literal(err_non_monotonic_time, .invalid_input, 'sample timestamp is regressive')
		}
	}
	if e.has_last_nw {
		cmp_nw := at.compare_in_domain(e.last_nw) or { return map_timed_extrema_time_err(err) }
		if cmp_nw < 0 {
			return errors.new_literal(err_non_monotonic_time, .invalid_input, 'sample timestamp precedes monotonic prune horizon')
		}
	}
	// Phase 1 (read-only): validate age representability and count entries expiring at `at`.
	w := e.cfg.capacity
	mut to_expire := 0
	if e.count > 0 {
		// Oldest entry bounds max age delta because stored timestamps are non-decreasing.
		_ = e.ring[e.head].ts.age_at(at) or { return map_timed_extrema_time_err(err) }
		for i := 0; i < e.count; i++ {
			mut idx := e.head + i
			if idx >= w {
				idx -= w
			}
			age := e.ring[idx].ts.age_at(at) or { return map_timed_extrema_time_err(err) }
			if age > e.cfg.max_age {
				to_expire++
			} else {
				break
			}
		}
	}
	if e.count - to_expire == w && e.cfg.overflow == .reject {
		return errors.new_literal(err_window_full, .limit_exceeded, 'timed sliding extrema is full under reject overflow policy')
	}

	// Phase 2 (infallible mutation): expire old entries, enforce capacity, push to deques.
	for _ in 0 .. to_expire {
		e.drop_front()
		e.expired++
	}
	if e.count == w {
		e.drop_front()
		e.evicted++
	}
	if !e.has_domain {
		e.has_domain = true
		e.dom = at.domain()
		e.dom_id = at.domain_id()
	}
	e.has_last_ts = true
	e.last_ts = at
	e.has_last_nw = true
	e.last_nw = at

	seq := e.next_seq
	e.next_seq++
	mut tail := e.head + e.count
	if tail >= w {
		tail -= w
	}
	e.ring[tail] = TimedExtremaEntry{
		val: val
		ts:  at
	}
	e.count++

	for e.min_len > 0 {
		mut back := e.min_tail - 1
		if back < 0 {
			back = w - 1
		}
		if extrema_total_ge(e.min_dq[back].val, val) {
			e.min_tail = back
			e.min_len--
		} else {
			break
		}
	}
	e.min_dq[e.min_tail] = ExtremaNode{
		seq: seq
		val: val
	}
	e.min_tail++
	if e.min_tail == w {
		e.min_tail = 0
	}
	e.min_len++

	for e.max_len > 0 {
		mut back := e.max_tail - 1
		if back < 0 {
			back = w - 1
		}
		if extrema_total_le(e.max_dq[back].val, val) {
			e.max_tail = back
			e.max_len--
		} else {
			break
		}
	}
	e.max_dq[e.max_tail] = ExtremaNode{
		seq: seq
		val: val
	}
	e.max_tail++
	if e.max_tail == w {
		e.max_tail = 0
	}
	e.max_len++
}

// prune advances the monotonic time horizon to now and removes all entries with
// age > max_age in amortized O(1) time per expired entry, returning the removed count.
// Locks the clock domain and records the monotonic horizon even when called on a fresh
// or empty tracker (use clear() to reset the domain and horizon).
// Since last_nw >= last_ts is maintained across all push() and prune() calls, any
// timestamp preceding the monotonic horizon (including before the newest stored sample)
// fails closed with err_non_monotonic_time without mutating state.
// Error-atomic: rejects invalid/regressive now, domain mismatch, or age overflow.
pub fn (mut e TimedSlidingExtrema) prune(now provenance.SampleTime) !int {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'timed sliding extrema is uninitialized')
	}
	if !now.is_valid() {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid prune timestamp')
	}
	if e.has_domain && (now.domain() != e.dom || now.domain_id() != e.dom_id) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'prune clock domain mismatch')
	}
	if e.has_last_nw {
		cmp_nw := now.compare_in_domain(e.last_nw) or { return map_timed_extrema_time_err(err) }
		if cmp_nw < 0 {
			return errors.new_literal(err_non_monotonic_time, .invalid_input, 'prune timestamp is regressive')
		}
	}
	w := e.cfg.capacity
	mut to_expire := 0
	if e.count > 0 {
		_ = e.ring[e.head].ts.age_at(now) or { return map_timed_extrema_time_err(err) }
		for i := 0; i < e.count; i++ {
			mut idx := e.head + i
			if idx >= w {
				idx -= w
			}
			age := e.ring[idx].ts.age_at(now) or { return map_timed_extrema_time_err(err) }
			if age > e.cfg.max_age {
				to_expire++
			} else {
				break
			}
		}
	}
	if !e.has_domain {
		e.has_domain = true
		e.dom = now.domain()
		e.dom_id = now.domain_id()
	}
	e.has_last_nw = true
	e.last_nw = now
	for _ in 0 .. to_expire {
		e.drop_front()
		e.expired++
	}
	return to_expire
}

// pop_oldest removes and returns the oldest active sample value in O(1) time,
// or none when e is uninitialized or empty.
pub fn (mut e TimedSlidingExtrema) pop_oldest() ?f64 {
	if !e.is_valid() || e.count == 0 {
		return none
	}
	val := e.ring[e.head].val
	e.drop_front()
	return val
}

// min returns the exact minimum of active samples in O(1) time.
pub fn (e TimedSlidingExtrema) min() !f64 {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'timed sliding extrema is uninitialized')
	}
	if e.count == 0 {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'timed sliding extrema window is empty')
	}
	return e.min_dq[e.min_head].val
}

// max returns the exact maximum of active samples in O(1) time.
pub fn (e TimedSlidingExtrema) max() !f64 {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'timed sliding extrema is uninitialized')
	}
	if e.count == 0 {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'timed sliding extrema window is empty')
	}
	return e.max_dq[e.max_head].val
}

// extrema returns both exact minimum and maximum of active samples in O(1) time.
pub fn (e TimedSlidingExtrema) extrema() !Extrema {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'timed sliding extrema is uninitialized')
	}
	if e.count == 0 {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'timed sliding extrema window is empty')
	}
	return Extrema{
		min: e.min_dq[e.min_head].val
		max: e.max_dq[e.max_head].val
	}
}

// span returns max() - min() in O(1) time, failing closed with err_overflow on finite overflow.
pub fn (e TimedSlidingExtrema) span() !f64 {
	ext := e.extrema()!
	return extrema_span(ext.min, ext.max)
}

// clear removes all active samples and resets the clock-domain lock and monotonic
// time horizon while retaining backing capacity and preserving evicted/expired counters.
pub fn (mut e TimedSlidingExtrema) clear() {
	if !e.is_valid() {
		return
	}
	e.head = 0
	e.count = 0
	e.min_head = 0
	e.min_tail = 0
	e.min_len = 0
	e.max_head = 0
	e.max_tail = 0
	e.max_len = 0
	e.oldest_seq = e.next_seq
	e.has_domain = false
	e.dom = .unset
	e.dom_id = 0
	e.has_last_ts = false
	e.last_ts = provenance.SampleTime{}
	e.has_last_nw = false
	e.last_nw = provenance.SampleTime{}
}

// destroy releases all pre-allocated buffers idempotently under -gc none.
pub fn (mut e TimedSlidingExtrema) destroy() {
	if e.ring.cap > 0 {
		unsafe { e.ring.free() }
	}
	if e.min_dq.cap > 0 {
		unsafe { e.min_dq.free() }
	}
	if e.max_dq.cap > 0 {
		unsafe { e.max_dq.free() }
	}
	e = TimedSlidingExtrema{}
}

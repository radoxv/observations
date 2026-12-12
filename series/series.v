// Module series provides bounded telemetry observation windows (Window[T]),
// explicit overflow and ordering policies, freshness pruning, conservation-checked
// SeriesSummary accounting, and statistical Estimate[f64] reductions backed by kernels.stats.
module series

import math
import time
import base.clock
import base.errors
import kernels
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
	_ = c
	_ = math.is_finite(0.0)
	_ = clock.TimeSource.unset
	_ = kernels.NanPolicy.reject
	_ = stats.new_moments
	_ = uncertainty.UncertaintyKind.unset
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = cfg
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = w
	_ = obs
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// pop removes the oldest observation and transfers ownership to the caller (or none if empty).
// Caller must call destroy() on the returned Observation[T] under -gc none.
pub fn (mut w Window[T]) pop() ?observations.Observation[T] {
	_ = w
	return none
}

// at_clone returns an independent owned clone of the observation at 0 <= index < len (0 = oldest),
// or none when out of bounds or uninitialized. Caller must call destroy() under -gc none.
pub fn (w Window[T]) at_clone(index int) ?observations.Observation[T] {
	_ = w
	_ = index
	return none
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

// prune_older_than destroys and removes every observation older than max_age at now.
// Error-atomic: validates now, max_age, clock domain, and non-future/representable timestamps
// across all entries first (failing closed on future samples with err_future_observation).
// Emptying via prune_older_than preserves the clock-domain lock (call clear() to reset it).
pub fn (mut w Window[T]) prune_older_than(now provenance.SampleTime, max_age time.Duration) !int {
	_ = w
	_ = now
	_ = max_age
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = c
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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

// summarize_f64 classifies every sample in win against now and policy without mutating win.
// Fails closed on invalid win/now/policy, clock domain mismatch, future sample, or age overflow.
pub fn summarize_f64(win &Window[f64], now provenance.SampleTime, policy observations.ReadPolicy) !SeriesSummary {
	_ = win
	_ = now
	_ = policy
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// estimate_mean_f64 reduces fresh usable samples in win into an Estimate[f64] using
// kernels.stats.Moments (Welford online mean/variance) and semilattice quality join.
// Freshness monotonicity: the returned Estimate's SampleTime is the oldest contributing
// usable sample's SampleTime, never rejuvenating near-expired data.
pub fn estimate_mean_f64(win &Window[f64], source provenance.Source, model provenance.ModelRef, now provenance.SampleTime, cfg ReductionConfig) !observations.Estimate[f64] {
	_ = win
	_ = source
	_ = model
	_ = now
	_ = cfg
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// collect_fresh_values_into copies fresh usable observation values from win into caller-provided dst.
// Error-atomic: validates domain, non-future timestamps, and dst capacity before writing any element.
pub fn collect_fresh_values_into[T](win &Window[T], now provenance.SampleTime, mut dst []T, policy observations.ReadPolicy) !int {
	_ = win
	_ = now
	_ = dst
	_ = policy
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

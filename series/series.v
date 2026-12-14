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

fn map_new_estimate_err(err IError) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	if c == observations.err_nan_or_inf || c == observations.err_overflow {
		return errors.new_literal(err_overflow, .invalid_input, 'estimate value or uncertainty overflow')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'failed to construct estimate')
}

// estimate_mean_f64 reduces fresh usable samples in win into an Estimate[f64] using
// centered/scaled kernels.stats.Moments (Welford online mean/variance) and semilattice quality join.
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

	mut mean := 0.0
	mut scale := 1.0
	mut moments := stats.new_moments(.reject) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize moments')
	}
	if !shift_overflow {
		if max_abs_shift > 1e100 || (max_abs_shift > 0.0 && max_abs_shift < 1e-100) {
			scale = max_abs_shift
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
		mean_shift := moments.mean() or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'moments mean overflow')
		}
		mean = x0 + mean_shift * scale
	} else {
		for i := 0; i < win.count; i++ {
			s := usable_f64_at(win, i, now, cfg.read)!
			if !s.ok {
				continue
			}
			mean += s.val / f64(usable_count)
		}
	}
	if !math.is_finite(mean) {
		return errors.new_literal(err_overflow, .invalid_input, 'non-finite mean')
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
		mut sd := 0.0
		if !shift_overflow {
			sd_scaled := moments.std_dev(1) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'moments std_dev overflow')
			}
			sd = sd_scaled * scale
		} else {
			mut half_scale := 0.0
			for i := 0; i < win.count; i++ {
				s := usable_f64_at(win, i, now, cfg.read)!
				if !s.ok {
					continue
				}
				hd := math.abs(s.val / 2.0 - mean / 2.0)
				if hd > half_scale {
					half_scale = hd
				}
			}
			mut scaled_moments := stats.new_moments(.reject) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize moments')
			}
			for i := 0; i < win.count; i++ {
				s := usable_f64_at(win, i, now, cfg.read)!
				if !s.ok {
					continue
				}
				d := if half_scale > 0.0 { (s.val / 2.0 - mean / 2.0) / half_scale } else { 0.0 }
				scaled_moments.add(d) or {
					errors.destroy_error(err)
					return errors.new_literal(err_overflow, .invalid_input, 'moments add overflow or non-finite value')
				}
			}
			sd_scaled := scaled_moments.std_dev(1) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'moments std_dev overflow')
			}
			sd = sd_scaled * half_scale * 2.0
		}
		if !math.is_finite(sd) {
			return errors.new_literal(err_overflow, .invalid_input, 'non-finite sample std_dev')
		}
		if cfg.uncertainty_mode == .standard_error {
			se := sd / math.sqrt(f64(usable_count))
			if !math.is_finite(se) {
				return errors.new_literal(err_overflow, .invalid_input, 'non-finite standard error')
			}
			unc = uncertainty.from_std_dev(se) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'invalid standard error uncertainty')
			}
		} else {
			unc = uncertainty.from_std_dev(sd) or {
				errors.destroy_error(err)
				return errors.new_literal(err_overflow, .invalid_input, 'invalid std_dev uncertainty')
			}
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

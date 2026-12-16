module series

import math
import time
import base.clock
import base.errors
import observations.provenance

fn expect_extrema_err(err IError, expected_code int, expected_cat errors.Code) {
	c := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	assert c == expected_code
	assert cat == expected_cat
}

fn make_extrema_clock() !clock.ManualClock {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	return clock.new_manual_clock(ts, 1_000_000_000)
}

fn test_sliding_extrema_config_and_uninitialized() ! {
	zero_cfg := SlidingExtremaConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		expect_extrema_err(err, err_invalid_config, .invalid_input)
	}
	neg_cfg := SlidingExtremaConfig{
		window_size: -1
	}
	if mut se := new_sliding_extrema(neg_cfg) {
		se.destroy()
		assert false
	} else {
		expect_extrema_err(err, err_invalid_config, .invalid_input)
	}
	too_big := SlidingExtremaConfig{
		window_size: max_window_capacity + 1
	}
	if mut se := new_sliding_extrema(too_big) {
		se.destroy()
		assert false
	} else {
		expect_extrema_err(err, err_invalid_config, .invalid_input)
	}

	mut uninit := SlidingExtrema{}
	assert !uninit.is_valid()
	assert uninit.len() == 0
	assert uninit.cap() == 0
	assert uninit.is_empty()
	assert !uninit.is_full()
	assert uninit.evicted_count() == 0
	assert uninit.pop_oldest() == none
	if _ := uninit.push(1.0) {
		assert false
	} else {
		expect_extrema_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.min() {
		assert false
	} else {
		expect_extrema_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.max() {
		assert false
	} else {
		expect_extrema_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.extrema() {
		assert false
	} else {
		expect_extrema_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.span() {
		assert false
	} else {
		expect_extrema_err(err, err_uninitialized, .invalid_input)
	}
	uninit.clear()
	uninit.destroy()
	uninit.destroy()
}

fn test_sliding_extrema_empty_non_finite_and_error_atomicity() ! {
	mut se := new_sliding_extrema(SlidingExtremaConfig{
		window_size: 3
	})!
	defer {
		se.destroy()
	}
	if _ := se.min() {
		assert false
	} else {
		expect_extrema_err(err, err_insufficient_samples, .invalid_input)
	}
	if _ := se.max() {
		assert false
	} else {
		expect_extrema_err(err, err_insufficient_samples, .invalid_input)
	}
	if _ := se.extrema() {
		assert false
	} else {
		expect_extrema_err(err, err_insufficient_samples, .invalid_input)
	}
	if _ := se.span() {
		assert false
	} else {
		expect_extrema_err(err, err_insufficient_samples, .invalid_input)
	}

	se.push(10.0)!
	se.push(30.0)!
	se.push(20.0)!
	assert se.is_full()
	assert se.min()! == 10.0
	assert se.max()! == 30.0
	assert se.span()! == 20.0

	// Reject NaN, +Inf, -Inf without mutating live window or evicted_count
	bad_vals := [math.nan(), math.inf(1), math.inf(-1)]
	defer {
		unsafe { bad_vals.free() }
	}
	for bv in bad_vals {
		if _ := se.push(bv) {
			assert false
		} else {
			expect_extrema_err(err, err_nan_or_inf, .invalid_input)
		}
		assert se.len() == 3
		assert se.evicted_count() == 0
		assert se.min()! == 10.0
		assert se.max()! == 30.0
	}
}

fn test_sliding_extrema_window1_signed_zero_plateau_and_span_overflow() ! {
	// W = 1 boundary
	mut w1 := new_sliding_extrema(SlidingExtremaConfig{
		window_size: 1
	})!
	defer {
		w1.destroy()
	}
	w1.push(5.0)!
	assert w1.min()! == 5.0
	assert w1.max()! == 5.0
	assert w1.evicted_count() == 0
	w1.push(-3.0)!
	assert w1.min()! == -3.0
	assert w1.max()! == -3.0
	assert w1.evicted_count() == 1
	assert w1.pop_oldest() or { 99.0 } == -3.0
	assert w1.is_empty()

	// Signed-zero IEEE-754 total order: -0.0 < +0.0 regardless of arrival order
	neg_zero := math.copysign(0.0, -1.0)
	pos_zero := 0.0
	mut sz := new_sliding_extrema(SlidingExtremaConfig{
		window_size: 2
	})!
	defer {
		sz.destroy()
	}
	sz.push(neg_zero)!
	assert math.signbit(sz.min()!)
	assert math.signbit(sz.max()!)
	sz.push(pos_zero)!
	assert math.signbit(sz.min()!)
	assert !math.signbit(sz.max()!)

	// Reverse arrival order: [+0.0, -0.0] gives identical min=-0.0, max=+0.0
	sz.clear()
	sz.push(pos_zero)!
	assert !math.signbit(sz.min()!)
	assert !math.signbit(sz.max()!)
	sz.push(neg_zero)!
	assert math.signbit(sz.min()!)
	assert !math.signbit(sz.max()!)

	// Evicting +0.0 leaves only [-0.0, -0.0] -> both -0.0
	sz.push(neg_zero)!
	assert math.signbit(sz.min()!)
	assert math.signbit(sz.max()!)
	assert sz.span()! == 0.0
	assert !math.signbit(sz.span()!)

	// Span overflow on [-max_f64, +max_f64] fails closed with err_overflow
	mut ext := new_sliding_extrema(SlidingExtremaConfig{
		window_size: 2
	})!
	defer {
		ext.destroy()
	}
	ext.push(-math.max_f64)!
	ext.push(math.max_f64)!
	assert ext.min()! == -math.max_f64
	assert ext.max()! == math.max_f64
	if _ := ext.span() {
		assert false
	} else {
		expect_extrema_err(err, err_overflow, .invalid_input)
	}
}

fn test_sliding_extrema_pop_oldest_clear_and_destroy_idempotent() ! {
	mut se := new_sliding_extrema(SlidingExtremaConfig{
		window_size: 4
	})!
	defer {
		se.destroy()
	}
	se.push(40.0)!
	se.push(10.0)!
	se.push(30.0)!
	se.push(20.0)!
	assert se.min()! == 10.0
	assert se.max()! == 40.0
	assert se.pop_oldest() or { -1.0 } == 40.0
	assert se.len() == 3
	assert se.min()! == 10.0
	assert se.max()! == 30.0
	assert se.pop_oldest() or { -1.0 } == 10.0
	assert se.min()! == 20.0
	assert se.max()! == 30.0

	// Trigger capacity eviction then clear preserves evicted_count
	se.push(5.0)!
	se.push(50.0)!
	se.push(25.0)!
	assert se.evicted_count() == 1
	se.clear()
	assert se.is_empty()
	assert se.evicted_count() == 1
	se.push(7.0)!
	assert se.min()! == 7.0
	assert se.max()! == 7.0

	se.destroy()
	se.destroy()
	assert !se.is_valid()
}

fn test_timed_sliding_extrema_horizon_reject_and_fail_closed() ! {
	// Invalid configs fail closed
	zero_cfg := TimedSlidingExtremaConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		expect_extrema_err(err, err_invalid_config, .invalid_input)
	}
	neg_age := TimedSlidingExtremaConfig{
		capacity: 4
		max_age:  -1 * time.millisecond
		overflow: .reject
	}
	if mut te := new_timed_sliding_extrema(neg_age) {
		te.destroy()
		assert false
	} else {
		expect_extrema_err(err, err_invalid_config, .invalid_input)
	}

	mut mc := make_extrema_clock()!
	defer {
		mc.destroy()
	}
	mut mc2 := make_extrema_clock()!
	defer {
		mc2.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(20 * time.millisecond)!
	t20 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(30 * time.millisecond)!
	t50 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(60 * time.millisecond)!
	t110 := provenance.from_instant(mc.monotonic_now()!)!
	t_other := provenance.from_instant(mc2.monotonic_now()!)!

	mut te := new_timed_sliding_extrema(TimedSlidingExtremaConfig{
		capacity: 3
		max_age:  100 * time.millisecond
		overflow: .reject
	})!
	defer {
		te.destroy()
	}

	// Simultaneous timestamps at t0 + third sample at t20 fills capacity=3
	te.push(100.0, t0)!
	te.push(5.0, t0)!
	te.push(50.0, t20)!
	assert te.len() == 3
	assert te.min()! == 5.0
	assert te.max()! == 100.0

	// Reject overflow at t50 (nothing expired since 50 <= 100ms): error-atomic
	if _ := te.push(1.0, t50) {
		assert false
	} else {
		expect_extrema_err(err, err_window_full, .limit_exceeded)
	}
	assert te.len() == 3
	assert te.min()! == 5.0
	assert te.max()! == 100.0

	// Reject clock-domain mismatch
	if _ := te.push(1.0, t_other) {
		assert false
	} else {
		expect_extrema_err(err, err_clock_domain_mismatch, .conflict)
	}

	// Reject regressive sample timestamp (t0 < last_ts=t20)
	if _ := te.push(1.0, t0) {
		assert false
	} else {
		expect_extrema_err(err, err_non_monotonic_time, .invalid_input)
	}

	// Reject regressive / future prune (t0 < last_ts=t20)
	if _ := te.prune(t0) {
		assert false
	} else {
		expect_extrema_err(err, err_non_monotonic_time, .invalid_input)
	}

	// Push at t110: both simultaneous t0 entries expire (age 110 > 100ms), making room cleanly!
	te.push(30.0, t110)!
	assert te.expired_count() == 2
	assert te.evicted_count() == 0
	assert te.len() == 2
	assert te.min()! == 30.0
	assert te.max()! == 50.0

	// Prune at t110 (idempotent) then reject regressive prune at t50
	assert te.prune(t110)! == 0
	if _ := te.prune(t50) {
		assert false
	} else {
		expect_extrema_err(err, err_non_monotonic_time, .invalid_input)
	}

	// Advance past all active entries -> prune empties window
	mc.advance(200 * time.millisecond)!
	t310 := provenance.from_instant(mc.monotonic_now()!)!
	assert te.prune(t310)! == 2
	assert te.is_empty()
	assert te.expired_count() == 4

	// Even when empty, regressive push at t110 (< last_nw=t310) fails closed!
	if _ := te.push(12.0, t110) {
		assert false
	} else {
		expect_extrema_err(err, err_non_monotonic_time, .invalid_input)
	}

	// clear() resets clock domain and horizon while preserving counters
	te.clear()
	assert te.expired_count() == 4
	te.push(9.0, t_other)!
	assert te.min()! == 9.0

	// Fresh (never-pushed) tracker: prune(t110) locks clock domain and monotonic horizon
	mut fresh := new_timed_sliding_extrema(TimedSlidingExtremaConfig{
		capacity: 4
		max_age:  100 * time.millisecond
		overflow: .reject
	})!
	defer {
		fresh.destroy()
	}
	assert fresh.prune(t110)! == 0
	if _ := fresh.push(5.0, t50) {
		assert false
	} else {
		expect_extrema_err(err, err_non_monotonic_time, .invalid_input)
	}
	if _ := fresh.push(5.0, t_other) {
		assert false
	} else {
		expect_extrema_err(err, err_clock_domain_mismatch, .conflict)
	}
	fresh.push(5.0, t110)!
	assert fresh.min()! == 5.0
}

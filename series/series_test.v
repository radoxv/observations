module series

import math
import time
import base.clock
import base.errors
import kernels.units
import observations
import observations.provenance
import observations.quality

fn make_manual_clock() !clock.ManualClock {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	return clock.new_manual_clock(ts, 1_000_000_000)
}

fn expect_err_code(err IError, expected_code int, expected_cat errors.Code) {
	c := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	assert c == expected_code
	assert cat == expected_cat
}

fn test_window_config_and_uninitialized_window() ! {
	mut bad_cap0 := WindowConfig{
		capacity:      0
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	}
	if _ := bad_cap0.validate() {
		assert false
	} else {
		expect_err_code(err, err_invalid_config, .invalid_input)
	}

	bad_cap_hi := WindowConfig{
		capacity:      max_window_capacity + 1
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	}
	if _ := bad_cap_hi.validate() {
		assert false
	} else {
		expect_err_code(err, err_invalid_config, .invalid_input)
	}

	bad_ov := WindowConfig{
		capacity:      4
		overflow:      .unset
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	}
	if _ := bad_ov.validate() {
		assert false
	} else {
		expect_err_code(err, err_invalid_config, .invalid_input)
	}

	bad_ord := WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .unset
		expected_unit: units.unit_celsius()
	}
	if _ := bad_ord.validate() {
		assert false
	} else {
		expect_err_code(err, err_invalid_config, .invalid_input)
	}

	bad_unit := WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.Unit{}
	}
	if _ := bad_unit.validate() {
		assert false
	} else {
		expect_err_code(err, err_invalid_config, .invalid_input)
	}

	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/uninit')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('mean', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut obs := observations.new_observation[f64](1.0, src, t0, units.unit_celsius(), quality.valid())!
	defer {
		obs.destroy()
	}

	mut uninit := Window[f64]{}
	assert !uninit.is_valid()
	assert uninit.cap() == 0
	assert uninit.len() == 0
	assert uninit.pop() == none
	assert uninit.at_clone(0) == none
	assert uninit.latest_clone() == none
	assert uninit.value_at(0) == none
	assert uninit.quality_at(0) == none
	assert uninit.sample_time_at(0) == none
	assert uninit.source_view_at(0) == none

	if _ := uninit.push(obs) {
		assert false
	} else {
		expect_err_code(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.prune_older_than(t0, 10 * time.millisecond) {
		assert false
	} else {
		expect_err_code(err, err_uninitialized, .invalid_input)
	}
	pol := observations.ReadPolicy{
		max_age:   10 * time.millisecond
		usability: .valid_only
	}
	if _ := summarize_f64(&uninit, t0, pol) {
		assert false
	} else {
		expect_err_code(err, err_uninitialized, .invalid_input)
	}
	rcfg := ReductionConfig{
		read:             pol
		min_samples:      1
		uncertainty_mode: .min_max_interval
	}
	if mut est := estimate_mean_f64(&uninit, src, mdl, t0, rcfg) {
		est.destroy()
		assert false
	} else {
		expect_err_code(err, err_uninitialized, .invalid_input)
	}
	mut dst := []f64{len: 2}
	defer {
		unsafe { dst.free() }
	}
	if _ := collect_fresh_values_into[f64](&uninit, t0, mut dst, pol) {
		assert false
	} else {
		expect_err_code(err, err_uninitialized, .invalid_input)
	}
	uninit.clear()
	uninit.destroy()
	uninit.destroy()
}

fn test_window_push_pop_clone_and_policies() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut mc_other := make_manual_clock()!
	defer {
		mc_other.destroy()
	}
	mut src := provenance.new_source('sensor/a')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t1 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t2 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t3 := provenance.from_instant(mc.monotonic_now()!)!
	t_other := provenance.from_instant(mc_other.monotonic_now()!)!

	mut win := new_window[f64](WindowConfig{
		capacity:      2
		overflow:      .reject
		order:         .strictly_increasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win.destroy()
	}

	if _ := win.push(observations.Observation[f64]{}) {
		assert false
	} else {
		expect_err_code(err, err_invalid_observation, .invalid_input)
	}

	mut obs_k := observations.new_observation[f64](273.15, src, t0, units.unit_kelvin(),
		quality.valid())!
	defer {
		obs_k.destroy()
	}
	if _ := win.push(obs_k) {
		assert false
	} else {
		expect_err_code(err, err_unit_mismatch, .invalid_input)
	}

	mut o0 := observations.new_observation[f64](10.0, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		o0.destroy()
	}
	mut o1 := observations.new_observation[f64](20.0, src, t1, units.unit_celsius(),
		quality.valid())!
	defer {
		o1.destroy()
	}
	mut o2 := observations.new_observation[f64](30.0, src, t2, units.unit_celsius(),
		quality.valid())!
	defer {
		o2.destroy()
	}
	mut o3 := observations.new_observation[f64](40.0, src, t3, units.unit_celsius(),
		quality.valid())!
	defer {
		o3.destroy()
	}
	mut o_other := observations.new_observation[f64](99.0, src, t_other, units.unit_celsius(),
		quality.valid())!
	defer {
		o_other.destroy()
	}

	win.push(o1)!
	assert win.len() == 1
	assert !win.is_empty()
	assert !win.is_full()

	if _ := win.push(o_other) {
		assert false
	} else {
		expect_err_code(err, err_clock_domain_mismatch, .conflict)
	}

	if _ := win.push(o1) {
		assert false
	} else {
		expect_err_code(err, err_non_monotonic_time, .invalid_input)
	}

	if _ := win.push(o0) {
		assert false
	} else {
		expect_err_code(err, err_non_monotonic_time, .invalid_input)
	}

	win.push(o2)!
	assert win.is_full()
	assert win.len() == 2

	if _ := win.push(o3) {
		assert false
	} else {
		expect_err_code(err, err_window_full, .limit_exceeded)
	}
	assert win.len() == 2
	assert win.value_at(0) or { -1.0 } == 20.0
	assert win.value_at(1) or { -1.0 } == 30.0
	sv0 := win.source_view_at(0) or { provenance.SourceView{} }
	assert sv0.id == 'sensor/a'

	mut c0 := win.at_clone(0) or { panic('expected clone') }
	assert c0.value() or { -1.0 } == 20.0
	c0.destroy()

	mut cl := win.latest_clone() or { panic('expected latest') }
	assert cl.value() or { -1.0 } == 30.0
	cl.destroy()

	mut p0 := win.pop() or { panic('expected pop') }
	assert p0.value() or { -1.0 } == 20.0
	p0.destroy()

	mut p1 := win.pop() or { panic('expected pop') }
	assert p1.value() or { -1.0 } == 30.0
	p1.destroy()
	assert win.is_empty()

	// Emptying via pop() retains clock-domain lock!
	if _ := win.push(o_other) {
		assert false
	} else {
		expect_err_code(err, err_clock_domain_mismatch, .conflict)
	}

	// Emptying via pop() allows pushing an earlier timestamp in the SAME domain.
	win.push(o0)!
	assert win.len() == 1
}

fn test_window_overwrite_clear_and_unordered_prune() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut mc_other := make_manual_clock()!
	defer {
		mc_other.destroy()
	}
	mut src := provenance.new_source('sensor/b')!
	defer {
		src.destroy()
	}

	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t10 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(70 * time.millisecond)!
	t80 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t90 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t100 := provenance.from_instant(mc.monotonic_now()!)!

	mut win := new_window[f64](WindowConfig{
		capacity:      3
		overflow:      .overwrite_oldest
		order:         .unordered
		expected_unit: units.unit_meter()
	})!
	defer {
		win.destroy()
	}

	mut o_a := observations.new_observation[f64](90.0, src, t90, units.unit_meter(),
		quality.valid())!
	defer {
		o_a.destroy()
	}
	mut o_b := observations.new_observation[f64](10.0, src, t10, units.unit_meter(),
		quality.valid())!
	defer {
		o_b.destroy()
	}
	mut o_c := observations.new_observation[f64](80.0, src, t80, units.unit_meter(),
		quality.valid())!
	defer {
		o_c.destroy()
	}
	mut o_d := observations.new_observation[f64](100.0, src, t100, units.unit_meter(),
		quality.valid())!
	defer {
		o_d.destroy()
	}

	// Push 4 into cap-3 -> o_a evicted, remaining [t10, t80, t100]
	win.push(o_a)!
	win.push(o_b)!
	win.push(o_c)!
	win.push(o_d)!
	assert win.evicted_count() == 1
	assert win.len() == 3

	// Prune at t100 with max_age 50ms -> middle entry t10 (age 90ms) removed, [t80, t100] remain?
	// Wait: let's also test middle entry specifically: push [t90, t10, t80] after clear
	win.clear()
	assert win.len() == 0
	assert win.evicted_count() == 1

	// clear() resets domain lock
	t_other := provenance.from_instant(mc_other.monotonic_now()!)!
	mut o_other := observations.new_observation[f64](5.0, src, t_other, units.unit_meter(),
		quality.valid())!
	defer {
		o_other.destroy()
	}
	win.push(o_other)!
	assert win.len() == 1

	win.clear()
	win.push(o_a)! // t90
	win.push(o_b)! // t10 (middle expired!)
	win.push(o_c)! // t80

	removed := win.prune_older_than(t100, 50 * time.millisecond)!
	assert removed == 1
	assert win.len() == 2
	assert win.value_at(0) or { -1.0 } == 90.0
	assert win.value_at(1) or { -1.0 } == 80.0

	// Prune all remaining entries -> domain lock preserved!
	removed2 := win.prune_older_than(t100, 0 * time.millisecond)!
	assert removed2 == 2
	assert win.len() == 0
	if _ := win.push(o_other) {
		assert false
	} else {
		expect_err_code(err, err_clock_domain_mismatch, .conflict)
	}
	_ = t0
}

fn test_estimate_mean_independent_lifetime_under_lsan() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/est')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('welford', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}

	mc.advance(10 * time.millisecond)!
	t10 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t20 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t30 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(20 * time.millisecond)!
	t50 := provenance.from_instant(mc.monotonic_now()!)!

	mut win := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!

	mut o1 := observations.new_observation[f64](10.0, src, t10, units.unit_celsius(),
		quality.valid())!
	defer {
		o1.destroy()
	}
	mut o2 := observations.new_observation[f64](20.0, src, t20, units.unit_celsius(),
		quality.valid())!
	defer {
		o2.destroy()
	}
	mut o3 := observations.new_observation[f64](30.0, src, t30, units.unit_celsius(),
		quality.valid())!
	defer {
		o3.destroy()
	}
	win.push(o1)!
	win.push(o2)!
	win.push(o3)!

	cfg := ReductionConfig{
		read:             observations.ReadPolicy{
			max_age:   100 * time.millisecond
			usability: .valid_only
		}
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	}
	mut est := estimate_mean_f64(&win, src, mdl, t50, cfg)!
	defer {
		est.destroy()
	}

	// Destroy win BEFORE reading est! Must have zero UAF/leaks under LSan.
	win.destroy()

	assert math.abs((est.value() or { 0.0 }) - 20.0) < 1e-12
	assert est.sample_time().compare_in_domain(t10)! == 0
	mut u := est.uncertainty_copy()!
	defer {
		u.destroy()
	}
	assert math.abs(u.std_dev()! - 10.0) < 1e-12
}

fn test_reduction_config_and_collect_fresh_values() ! {
	bad_rc := ReductionConfig{
		read:             observations.ReadPolicy{
			max_age:   10 * time.millisecond
			usability: .valid_only
		}
		min_samples:      1
		uncertainty_mode: .sample_std_dev
	}
	if _ := bad_rc.validate() {
		assert false
	} else {
		expect_err_code(err, err_invalid_config, .invalid_input)
	}

	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/col')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(20 * time.millisecond)!
	t20 := provenance.from_instant(mc.monotonic_now()!)!

	mut win := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win.destroy()
	}

	mut o1 := observations.new_observation[f64](1.5, src, t0, units.unit_celsius(), quality.valid())!
	defer {
		o1.destroy()
	}
	mut o2 := observations.new_absent_observation[f64](src, t20, units.unit_celsius(),
		quality.unknown(.no_data)!)!
	defer {
		o2.destroy()
	}
	mut o3 := observations.new_observation[f64](3.5, src, t20, units.unit_celsius(), quality.valid())!
	defer {
		o3.destroy()
	}
	win.push(o1)!
	win.push(o2)!
	win.push(o3)!

	pol := observations.ReadPolicy{
		max_age:   50 * time.millisecond
		usability: .valid_only
	}
	mut small_dst := [-99.0]
	defer {
		unsafe { small_dst.free() }
	}
	if _ := collect_fresh_values_into[f64](&win, t20, mut small_dst, pol) {
		assert false
	} else {
		expect_err_code(err, err_out_of_bounds, .invalid_input)
	}
	assert small_dst[0] == -99.0

	mut good_dst := [0.0, 0.0, -1.0]
	defer {
		unsafe { good_dst.free() }
	}
	written := collect_fresh_values_into[f64](&win, t20, mut good_dst, pol)!
	assert written == 2
	assert good_dst[0] == 1.5
	assert good_dst[1] == 3.5
	assert good_dst[2] == -1.0
}

fn test_series_error_codes_and_categories() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/neg')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('neg', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}

	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t10 := provenance.from_instant(mc.monotonic_now()!)!

	mut win := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win.destroy()
	}
	mut o1 := observations.new_observation[f64](10.0, src, t10, units.unit_celsius(),
		quality.valid())!
	defer {
		o1.destroy()
	}
	win.push(o1)!

	pol := observations.ReadPolicy{
		max_age:   50 * time.millisecond
		usability: .valid_only
	}
	rcfg := ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	}

	// err_invalid_policy (200410)
	if _ := win.prune_older_than(t10, -1 * time.millisecond) {
		assert false
	} else {
		expect_err_code(err, err_invalid_policy, .invalid_input)
	}
	if _ := win.prune_older_than(provenance.SampleTime{}, 10 * time.millisecond) {
		assert false
	} else {
		expect_err_code(err, err_invalid_policy, .invalid_input)
	}
	bad_pol := observations.ReadPolicy{
		max_age:   -1 * time.millisecond
		usability: .valid_only
	}
	if _ := summarize_f64(&win, t10, bad_pol) {
		assert false
	} else {
		expect_err_code(err, err_invalid_policy, .invalid_input)
	}
	if _ := summarize_f64(&win, provenance.SampleTime{}, pol) {
		assert false
	} else {
		expect_err_code(err, err_invalid_policy, .invalid_input)
	}
	if mut est := estimate_mean_f64(&win, src, mdl, provenance.SampleTime{}, rcfg) {
		est.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_policy, .invalid_input)
	}

	// err_invalid_model (200411) & err_invalid_source (200412)
	if mut est := estimate_mean_f64(&win, src, provenance.ModelRef{}, t10, rcfg) {
		est.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_model, .invalid_input)
	}
	if mut est := estimate_mean_f64(&win, provenance.Source{}, mdl, t10, rcfg) {
		est.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_source, .invalid_input)
	}

	// err_future_observation (200413)
	if _ := win.prune_older_than(t0, 5 * time.millisecond) {
		assert false
	} else {
		expect_err_code(err, err_future_observation, .invalid_input)
	}
	if _ := summarize_f64(&win, t0, pol) {
		assert false
	} else {
		expect_err_code(err, err_future_observation, .invalid_input)
	}
	if mut est := estimate_mean_f64(&win, src, mdl, t0, rcfg) {
		est.destroy()
		assert false
	} else {
		expect_err_code(err, err_future_observation, .invalid_input)
	}
	mut dst := [0.0, 0.0]
	defer {
		unsafe { dst.free() }
	}
	if _ := collect_fresh_values_into[f64](&win, t0, mut dst, pol) {
		assert false
	} else {
		expect_err_code(err, err_future_observation, .invalid_input)
	}

	// err_insufficient_samples (200407)
	if mut est := estimate_mean_f64(&win, src, mdl, t10, rcfg) {
		est.destroy()
		assert false
	} else {
		expect_err_code(err, err_insufficient_samples, .invalid_input)
	}

	// err_overflow (200414) via device-clock age > max_i64
	mut dev_win := new_window[f64](WindowConfig{
		capacity:      2
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		dev_win.destroy()
	}
	t_dev_old := provenance.from_device_clock(7, 0)!
	t_dev_now := provenance.from_device_clock(7, u64(max_i64) + 1000)!
	mut o_dev := observations.new_observation[f64](1.0, src, t_dev_old, units.unit_celsius(),
		quality.valid())!
	defer {
		o_dev.destroy()
	}
	dev_win.push(o_dev)!
	if _ := dev_win.prune_older_than(t_dev_now, 10 * time.millisecond) {
		assert false
	} else {
		expect_err_code(err, err_overflow, .invalid_input)
	}
	if _ := summarize_f64(&dev_win, t_dev_now, pol) {
		assert false
	} else {
		expect_err_code(err, err_overflow, .invalid_input)
	}
}

fn test_estimate_mean_precision_and_extreme_scales() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/extreme')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('welford', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}

	// 1. Catastrophic cancellation repro: [9007199254740994.0, 9007199254740996.0]
	mut win_prec := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win_prec.destroy()
	}
	mut op1 := observations.new_observation[f64](9007199254740994.0, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		op1.destroy()
	}
	mut op2 := observations.new_observation[f64](9007199254740996.0, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		op2.destroy()
	}
	win_prec.push(op1)!
	win_prec.push(op2)!

	mut est_prec := estimate_mean_f64(&win_prec, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	})!
	defer {
		est_prec.destroy()
	}
	assert est_prec.value() or { 0.0 } == 9007199254740995.0
	mut u_prec := est_prec.uncertainty_copy()!
	defer {
		u_prec.destroy()
	}
	assert math.abs(u_prec.std_dev()! - math.sqrt(2.0)) < 1e-12

	// 2. Extreme scale overflow repro: [-1e200, 1e200]
	mut win_ext := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win_ext.destroy()
	}
	mut oe1 := observations.new_observation[f64](-1e200, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		oe1.destroy()
	}
	mut oe2 := observations.new_observation[f64](1e200, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		oe2.destroy()
	}
	win_ext.push(oe1)!
	win_ext.push(oe2)!

	mut est_iv := estimate_mean_f64(&win_ext, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .min_max_interval
	})!
	defer {
		est_iv.destroy()
	}
	assert est_iv.value() or { 1.0 } == 0.0
	mut u_iv := est_iv.uncertainty_copy()!
	defer {
		u_iv.destroy()
	}
	iv := u_iv.interval()!
	assert iv.lower() == -1e200
	assert iv.upper() == 1e200

	mut est_sd := estimate_mean_f64(&win_ext, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	})!
	defer {
		est_sd.destroy()
	}
	assert est_sd.value() or { 1.0 } == 0.0
	mut u_sd := est_sd.uncertainty_copy()!
	defer {
		u_sd.destroy()
	}
	exp_sd := math.sqrt(2.0) * 1e200
	assert math.abs(u_sd.std_dev()! - exp_sd) / exp_sd < 1e-12
}

fn test_estimate_mean_unordered_non_first_oldest() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/unord')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('welford', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}

	mc.advance(10 * time.millisecond)!
	t10 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t20 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t30 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(20 * time.millisecond)!
	t50 := provenance.from_instant(mc.monotonic_now()!)!

	mut win := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .unordered
		expected_unit: units.unit_celsius()
	})!
	defer {
		win.destroy()
	}
	mut o_mid := observations.new_observation[f64](10.0, src, t20, units.unit_celsius(),
		quality.valid())!
	defer {
		o_mid.destroy()
	}
	mut o_old := observations.new_observation[f64](20.0, src, t10, units.unit_celsius(),
		quality.valid())!
	defer {
		o_old.destroy()
	}
	mut o_new := observations.new_observation[f64](30.0, src, t30, units.unit_celsius(),
		quality.valid())!
	defer {
		o_new.destroy()
	}
	win.push(o_mid)!
	win.push(o_old)!
	win.push(o_new)!

	mut est := estimate_mean_f64(&win, src, mdl, t50, ReductionConfig{
		read:             observations.ReadPolicy{
			max_age:   100 * time.millisecond
			usability: .valid_only
		}
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	})!
	defer {
		est.destroy()
	}
	assert est.sample_time().compare_in_domain(t10)! == 0
	assert est.age_at(t50)! == 40 * time.millisecond
}

fn test_countergreen_window_linear_scale_mismatch() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut src := provenance.new_source('sensor/dist-cg')!
	defer {
		src.destroy()
	}
	mut win := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_meter()
	})!
	defer {
		win.destroy()
	}
	// Same dimension (length) and offset (0.0), different scale (km vs m) -> err_unit_mismatch
	mut obs_km := observations.new_observation[f64](1.0, src, t0, units.unit_kilometer(),
		quality.valid())!
	defer {
		obs_km.destroy()
	}
	if _ := win.push(obs_km) {
		assert false
	} else {
		expect_err_code(err, err_unit_mismatch, .invalid_input)
	}
	assert win.len() == 0
}

fn test_hardening_estimate_mean_standard_error_no_spurious_overflow() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut src := provenance.new_source('sensor/se-ext')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('welford', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}

	// Bug #6: [-1.5e308, +1.5e308] has sd = sqrt(2)*1.5e308 > max_f64 (legitimate overflow
	// for .sample_std_dev), but standard error = 1.5e308 <= max_f64 MUST succeed.
	mut win2 := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win2.destroy()
	}
	mut o_lo := observations.new_observation[f64](-1.5e308, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		o_lo.destroy()
	}
	mut o_hi := observations.new_observation[f64](1.5e308, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		o_hi.destroy()
	}
	win2.push(o_lo)!
	win2.push(o_hi)!

	if mut bad_sd := estimate_mean_f64(&win2, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	})
	{
		bad_sd.destroy()
		assert false
	} else {
		expect_err_code(err, err_overflow, .invalid_input)
	}

	mut est_se := estimate_mean_f64(&win2, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .standard_error
	})!
	defer {
		est_se.destroy()
	}
	assert est_se.value() or { 1.0 } == 0.0
	mut u_se := est_se.uncertainty_copy()!
	got_se := u_se.std_dev()!
	u_se.destroy()
	assert math.abs(got_se - 1.5e308) / 1.5e308 < 1e-12

	// 4 samples [+/-max_f64, +/-max_f64]: true se = max_f64 / sqrt(3) (~0.577*max_f64)
	mut win4 := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win4.destroy()
	}
	mut o_mneg := observations.new_observation[f64](-math.max_f64, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		o_mneg.destroy()
	}
	mut o_mpos := observations.new_observation[f64](math.max_f64, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		o_mpos.destroy()
	}
	win4.push(o_mneg)!
	win4.push(o_mpos)!
	win4.push(o_mneg)!
	win4.push(o_mpos)!

	mut est_se4 := estimate_mean_f64(&win4, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .standard_error
	})!
	defer {
		est_se4.destroy()
	}
	assert est_se4.value() or { 1.0 } == 0.0
	mut u_se4 := est_se4.uncertainty_copy()!
	got_se4 := u_se4.std_dev()!
	u_se4.destroy()
	exp_se4 := math.max_f64 / math.sqrt(3.0)
	assert math.abs(got_se4 - exp_se4) / exp_se4 < 1e-12
}

fn test_hardening_round2_estimate_mean_cancellation_and_boundary_sd() ! {
	mut mc := make_manual_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut src := provenance.new_source('sensor/r2-mean')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('exact', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}

	// Adv #7a: [2^100, 3.0, -2^100] -> exact mean 1.0
	mut win_a := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win_a.destroy()
	}
	for v in [math.ldexp(1.0, 100), 3.0, -math.ldexp(1.0, 100)]! {
		mut o := observations.new_observation[f64](v, src, t0, units.unit_celsius(), quality.valid())!
		win_a.push(o)!
		o.destroy()
	}
	mut est_a := estimate_mean_f64(&win_a, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	})!
	defer {
		est_a.destroy()
	}
	assert (est_a.value() or { 0.0 }) == 1.0

	// Adv #7b: [max_f64, 3.0, -max_f64] -> exact mean 1.0
	mut win_b := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win_b.destroy()
	}
	for v in [math.max_f64, 3.0, -math.max_f64]! {
		mut o := observations.new_observation[f64](v, src, t0, units.unit_celsius(), quality.valid())!
		win_b.push(o)!
		o.destroy()
	}
	mut est_b := estimate_mean_f64(&win_b, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .standard_error
	})!
	defer {
		est_b.destroy()
	}
	assert (est_b.value() or { 0.0 }) == 1.0

	// Adv #9: representable sample std_dev just below max_f64 must not falsely overflow
	// x1 = 0x1.3333333333332p+1023, x2 = -0x1.a0e0999cb4465p+1023
	x1 := math.f64_from_bits(u64(0x7fe3333333333332))
	x2 := -math.f64_from_bits(u64(0x7fea0e0999cb4465))
	mut win_sd := new_window[f64](WindowConfig{
		capacity:      2
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win_sd.destroy()
	}
	mut ox1 := observations.new_observation[f64](x1, src, t0, units.unit_celsius(), quality.valid())!
	defer {
		ox1.destroy()
	}
	mut ox2 := observations.new_observation[f64](x2, src, t0, units.unit_celsius(), quality.valid())!
	defer {
		ox2.destroy()
	}
	win_sd.push(ox1)!
	win_sd.push(ox2)!

	mut est_sd := estimate_mean_f64(&win_sd, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .sample_std_dev
	})!
	defer {
		est_sd.destroy()
	}
	mut u_sd := est_sd.uncertainty_copy()!
	got_sd := u_sd.std_dev()!
	u_sd.destroy()
	exp_sd := math.f64_from_bits(u64(0x7feffffffffffffe))
	assert math.abs(got_sd - exp_sd) / exp_sd < 1e-14

	// Adv-R2 #10 & Rev-R2 L3: 0.5-ULP certified nearest-even mean preserving tails > 110 bits below top
	mut win_t := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win_t.destroy()
	}
	for v in [4.0, math.ldexp(1.0, -51), math.ldexp(1.0, -200), 0.0]! {
		mut o := observations.new_observation[f64](v, src, t0, units.unit_celsius(), quality.valid())!
		win_t.push(o)!
		o.destroy()
	}
	mut est_t := estimate_mean_f64(&win_t, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .min_max_interval
	})!
	defer {
		est_t.destroy()
	}
	assert (est_t.value() or { 0.0 }) == math.nextafter(1.0, math.inf(1))

	mut win_l3 := new_window[f64](WindowConfig{
		capacity:      4
		overflow:      .reject
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer {
		win_l3.destroy()
	}
	for v in [math.max_f64, -math.f64_from_bits(u64(0x7fe1ccf385ebc8a0)), 1.0, math.max_f64 * 0.5]! {
		mut o := observations.new_observation[f64](v, src, t0, units.unit_celsius(), quality.valid())!
		win_l3.push(o)!
		o.destroy()
	}
	mut est_l3 := estimate_mean_f64(&win_l3, src, mdl, t0, ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: .min_max_interval
	})!
	defer {
		est_l3.destroy()
	}
	got_l3_bits := math.f64_bits(est_l3.value() or { 0.0 })
	assert (got_l3_bits & u64(0xffff)) == u64(0x375f)
}

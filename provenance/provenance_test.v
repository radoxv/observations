module provenance

import time
import base.clock
import base.errors

fn make_utc(sec i64, nsec int) !clock.Timestamp {
	return clock.new_timestamp(sec, nsec, 0, .utc_z, 0, .manual)
}

fn test_error_constants() {
	assert err_invalid_source == 200201
	assert err_invalid_clock_domain == 200202
	assert err_invalid_timestamp == 200203
	assert err_clock_domain_mismatch == 200204
	assert err_future_sample == 200205
	assert err_invalid_limit == 200206
	assert err_stale_sample == 200207
	assert err_invalid_model == 200208
	assert err_overflow == 200209
	assert err_uninitialized == 200210
}

fn test_sample_time_zero_value_fails_closed() {
	z := SampleTime{}
	assert !z.is_valid()
	assert z.domain() == .unset
	assert z.domain_id() == 0
	assert z.monotonic_ns() == none
	assert z.wall() == none
	assert !z.same_domain(z)

	if _ := z.compare_in_domain(z) {
		assert false, 'expected err_invalid_timestamp'
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := z.age_at(z) {
		assert false, 'expected err_invalid_timestamp'
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		errors.destroy_error(err)
	}
	if _ := z.is_fresh_at(z, time.second) {
		assert false, 'expected err_invalid_timestamp'
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		errors.destroy_error(err)
	}
	if _ := z.require_fresh_at(z, time.second) {
		assert false, 'expected err_invalid_timestamp'
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		errors.destroy_error(err)
	}
}

fn test_sample_time_constructors_and_accessors() ! {
	// Invalid Instant / Timestamp inputs fail closed
	if _ := from_instant(clock.Instant{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := from_wall(clock.Timestamp{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		errors.destroy_error(err)
	}
	if _ := from_device_clock(0, 123) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_clock_domain
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := from_device_clock_with_wall(0, 123, make_utc(100, 0)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_clock_domain
		errors.destroy_error(err)
	}
	if _ := from_device_clock_with_wall(5, 123, clock.Timestamp{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		errors.destroy_error(err)
	}

	// Process-local monotonic instant (domain_id == 0)
	local_inst := clock.monotonic_now()
	st_local := from_instant(local_inst)!
	assert st_local.is_valid()
	assert st_local.domain() == .monotonic_local
	assert st_local.domain_id() == 0
	assert st_local.monotonic_ns() or { 0 } == local_inst.nanos()
	assert st_local.wall() == none

	w := make_utc(1700000000, 500)!
	st_local_w := from_instant_with_wall(local_inst, w)!
	assert st_local_w.is_valid()
	assert st_local_w.domain() == .monotonic_local
	assert st_local_w.same_domain(st_local)
	got_w := st_local_w.wall() or {
		assert false
		return
	}
	assert got_w.equals_instant(w)

	if _ := from_instant_with_wall(local_inst, clock.Timestamp{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_timestamp
		errors.destroy_error(err)
	}

	// ManualClock (domain_id > 0)
	mut mc := clock.new_manual_clock(w, 1000)!
	defer {
		mc.destroy()
	}
	st_man := from_instant(mc.monotonic_now()!)!
	assert st_man.domain() == .monotonic_manual
	assert st_man.domain_id() == mc.domain_id()
	assert st_man.monotonic_ns() or { 0 } == 1000
	assert !st_man.same_domain(st_local)

	// Wall UTC
	st_wall := from_wall(w)!
	assert st_wall.domain() == .wall_utc
	assert st_wall.domain_id() == 0
	assert st_wall.monotonic_ns() == none
	assert (st_wall.wall() or { clock.Timestamp{} }).equals_instant(w)

	// External device clock
	st_dev := from_device_clock(42, 9999)!
	assert st_dev.domain() == .external_device
	assert st_dev.domain_id() == 42
	assert st_dev.monotonic_ns() or { 0 } == 9999
	assert st_dev.wall() == none

	st_dev_w := from_device_clock_with_wall(42, 10000, w)!
	assert st_dev_w.same_domain(st_dev)
	assert (st_dev_w.wall() or { clock.Timestamp{} }).equals_instant(w)
}

fn run_manual_clock_advance_and_ntp(mut mc clock.ManualClock) ! {
	t0_mono := from_instant(mc.monotonic_now()!)!
	t0_wall := from_wall(mc.now()!)!

	mc.advance(40 * time.nanosecond)!
	t1_mono := from_instant(mc.monotonic_now()!)!
	age0 := t0_mono.age_at(t1_mono)!
	assert age0 == 40 * time.nanosecond
	fresh0 := t0_mono.is_fresh_at(t1_mono, 40 * time.nanosecond)!
	assert fresh0
	req0 := t0_mono.require_fresh_at(t1_mono, 40 * time.nanosecond)!
	assert req0 == 40 * time.nanosecond

	// Exact stale boundary (age == max_age + 1)
	if _ := t0_mono.require_fresh_at(t1_mono, 39 * time.nanosecond) {
		assert false
	} else {
		assert errors.code_of(err) == err_stale_sample
		assert errors.category_of(err) == .timeout
		errors.destroy_error(err)
	}
	assert !t0_mono.is_fresh_at(t1_mono, 39 * time.nanosecond)!

	// Simulate NTP backward jump on wall clock: monotonic remains valid, wall fails with err_future_sample
	mc.set_wall(make_utc(1700000050, 0)!)!
	t1_wall := from_wall(mc.now()!)!
	if _ := t0_wall.age_at(t1_wall) {
		assert false
	} else {
		assert errors.code_of(err) == err_future_sample
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	age1 := t0_mono.age_at(t1_mono)!
	assert age1 == 40 * time.nanosecond
}

fn test_manual_clock_advance_and_ntp_backward_jump() ! {
	w0 := make_utc(1700000100, 0)!
	mut mc := clock.new_manual_clock(w0, 5000)!
	defer {
		mc.destroy()
	}
	run_manual_clock_advance_and_ntp(mut mc)!
}

fn test_domain_mismatch_and_limits() ! {
	w := make_utc(1000, 0)!
	mut mc1 := clock.new_manual_clock(w, 100)!
	defer {
		mc1.destroy()
	}
	mut mc2 := clock.new_manual_clock(w, 100)!
	defer {
		mc2.destroy()
	}
	t_m1 := from_instant(mc1.monotonic_now()!)!
	t_m2 := from_instant(mc2.monotonic_now()!)!
	t_wall := from_wall(w)!
	t_dev1 := from_device_clock(1, 100)!
	t_dev2 := from_device_clock(2, 100)!

	if _ := t_m1.age_at(t_m2) {
		assert false
	} else {
		assert errors.code_of(err) == err_clock_domain_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	if _ := t_m1.compare_in_domain(t_wall) {
		assert false
	} else {
		assert errors.code_of(err) == err_clock_domain_mismatch
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	if _ := t_dev1.age_at(t_dev2) {
		assert false
	} else {
		assert errors.code_of(err) == err_clock_domain_mismatch
		errors.destroy_error(err)
	}

	// Negative limits including min_i64
	for lim in [time.Duration(-1), time.Duration(min_i64)]! {
		if _ := t_m1.is_fresh_at(t_m1, lim) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_limit
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
		if _ := t_m1.require_fresh_at(t_m1, lim) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_limit
			errors.destroy_error(err)
		}
	}
}

fn test_age_overflow_and_extreme_wall_timestamps() ! {
	// Device clock: exact max_i64 succeeds, max_i64 + 1 overflows
	d0 := from_device_clock(7, 10)!
	d_exact := from_device_clock(7, 10 + u64(max_i64))!
	assert d0.age_at(d_exact)! == time.Duration(max_i64)

	d_over := from_device_clock(7, 10 + u64(max_i64) + 1)!
	if _ := d0.age_at(d_over) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// Wall UTC: 1 ns apart near max_i64 seconds must succeed without overflow
	w_near_0 := from_wall(make_utc(max_i64, 0)!)!
	w_near_1 := from_wall(make_utc(max_i64, 1)!)!
	assert w_near_0.compare_in_domain(w_near_1)! == -1
	assert w_near_0.age_at(w_near_1)! == time.Duration(1)

	// Wall UTC: borrow-normalized subtraction across second boundary
	w_b0 := from_wall(make_utc(max_i64 - 1, 999_999_999)!)!
	assert w_b0.age_at(w_near_1)! == time.Duration(2)

	// Wall UTC: delta > max_i64 ns overflows
	w_min := from_wall(make_utc(0, 0)!)!
	w_far := from_wall(make_utc(max_i64 / 1_000_000_000 + 1, 0)!)!
	if _ := w_min.age_at(w_far) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_source_lifecycle_and_validation() ! {
	// Zero-value Source fails closed
	mut z := Source{}
	assert !z.is_valid()
	assert z.id() == ''
	assert z.frame() == ''
	assert z.channel() == ''
	assert !z.equals(z)
	z.destroy()
	z.destroy()

	// Valid construction, view, clone, equals, idempotent destroy
	mut s1 := new_source_with_config(SourceConfig{
		id:      'robot/imu-0'
		frame:   'imu_link'
		channel: '/imu/raw'
	})!
	defer {
		s1.destroy()
	}
	assert s1.is_valid()
	assert s1.id() == 'robot/imu-0'
	assert s1.frame() == 'imu_link'
	assert s1.channel() == '/imu/raw'

	v := s1.view()
	assert v.id == 'robot/imu-0'
	assert v.frame == 'imu_link'
	assert v.channel == '/imu/raw'

	mut s2 := s1.clone()
	assert s1.equals(s2)
	s2.destroy()
	s2.destroy()
	assert !s2.is_valid()
	assert !s1.equals(s2)

	mut s_min := new_source('sensor-1')!
	defer {
		s_min.destroy()
	}
	assert s_min.is_valid()
	assert s_min.frame() == ''
	assert s_min.channel() == ''

	// Invalid configs (including late field failures for 0-leak rollback verification)
	bad_cfgs := [
		SourceConfig{
			id: ''
		},
		SourceConfig{
			id: 'bad\x00id'
		},
		SourceConfig{
			id:    'ok-id'
			frame: 'bad\x07frame'
		},
		SourceConfig{
			id:      'ok-id'
			frame:   'ok-frame'
			channel: 'bad\x7fchan'
		},
	]!
	for cfg in bad_cfgs {
		if _ := cfg.validate() {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_source
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
		if _ := new_source_with_config(cfg) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_source
			errors.destroy_error(err)
		}
	}
}

fn test_model_ref_lifecycle_and_validation() ! {
	mut z := ModelRef{}
	assert !z.is_valid()
	assert z.method() == .unset
	assert !z.equals(z)
	z.destroy()
	z.destroy()

	mut m1 := new_model('ekf_pose', '2.1.0', .kalman_filter)!
	defer {
		m1.destroy()
	}
	assert m1.is_valid()
	assert m1.name() == 'ekf_pose'
	assert m1.version() == '2.1.0'
	assert m1.method() == .kalman_filter

	mv := m1.view()
	assert mv.name == 'ekf_pose'
	assert mv.version == '2.1.0'
	assert mv.method == .kalman_filter

	mut m2 := m1.clone()
	assert m1.equals(m2)
	m2.destroy()
	m2.destroy()
	assert !m2.is_valid()
	assert m2.method() == .unset

	bad_cfgs := [
		ModelConfig{
			name:    'm'
			version: '1.0'
			method:  .unset
		},
		ModelConfig{
			name:    ''
			version: '1.0'
			method:  .direct_measurement
		},
		ModelConfig{
			name:    'ok-name'
			version: 'bad\nver'
			method:  .weighted_fusion
		},
	]!
	for cfg in bad_cfgs {
		if _ := cfg.validate() {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_model
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
		if _ := new_model_with_config(cfg) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_model
			errors.destroy_error(err)
		}
	}
}

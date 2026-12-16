module main

import math
import time
import base.clock
import base.errors
import kernels.units
import observations
import observations.provenance
import observations.quality
import observations.uncertainty

fn expect_batch_err(err IError, code int, cat errors.Code) {
	c := errors.code_of(err)
	ec := errors.category_of(err)
	errors.destroy_error(err)
	assert c == code
	assert ec == cat
}

fn make_batch_clock() !clock.ManualClock {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	return clock.new_manual_clock(ts, 1_000_000_000)
}

fn test_fuse_scalar_estimates_batch_units_quality_oldest_time_and_partitions() ! {
	mut mc := make_batch_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(15 * time.millisecond)!
	t15 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(25 * time.millisecond)!
	t40 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	now := provenance.from_instant(mc.monotonic_now()!)!

	mut src := provenance.new_source('sensor/dist-array')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('rangefinder', '1.0', .direct_measurement)!
	defer {
		mdl.destroy()
	}
	mut f_src := provenance.new_source('sensor/dist-fused')!
	defer {
		f_src.destroy()
	}
	mut f_mdl := provenance.new_model('batch_fusion', '1.0', .weighted_fusion)!
	defer {
		f_mdl.destroy()
	}

	// Mixed units: km (target) + m + m; different timestamps (t15, t0 oldest, t40);
	// different qualities (.valid, .uncertain(.noisy), .valid)
	mut u_km := uncertainty.from_std_dev(0.01)! // 0.01 km = 10 m
	defer {
		u_km.destroy()
	}
	mut u_m := uncertainty.from_std_dev(10.0)! // 10 m = 0.01 km
	defer {
		u_m.destroy()
	}
	mut cov1 := uncertainty.new_isotropic_covariance(1, 100.0)! // 100 m^2 -> std 10 m = 0.01 km
	defer {
		cov1.destroy()
	}
	mut u_cov1 := uncertainty.from_covariance(cov1)!
	defer {
		u_cov1.destroy()
	}

	e0 := observations.new_estimate[f64](1.0, src, mdl, t15, units.unit_kilometer(), quality.valid(),
		u_km)!
	e1 := observations.new_estimate[f64](1030.0, src, mdl, t0, units.unit_meter(), quality.uncertain(.uncalibrated)!,
		u_m)!
	e2 := observations.new_estimate[f64](970.0, src, mdl, t40, units.unit_meter(), quality.valid(),
		u_cov1)!
	mut batch := [e0, e1, e2]
	defer {
		for k := 0; k < batch.len; k++ {
			batch[k].destroy()
		}
		unsafe { batch.free() }
	}

	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .allow_uncertain
	}
	mut fused := observations.fuse_scalar_estimates_batch(batch, f_src, f_mdl, now, pol)!
	defer {
		fused.destroy()
	}
	// Equal converted weights (all 0.01 km): mean = (1.0 + 1.03 + 0.97) / 3 = 1.0 km
	val := fused.value() or { -1.0 }
	assert math.abs(val - 1.0) < 1e-12
	mut fu := fused.uncertainty_copy()!
	fstd := fu.std_dev()!
	fu.destroy()
	assert math.abs(fstd - (0.01 / math.sqrt(3.0))) < 1e-14
	assert fused.unit().scale() == units.unit_kilometer().scale()
	assert fused.quality().status() == .uncertain
	assert fused.quality().reason() == .uncalibrated
	// Freshness monotonicity: oldest timestamp is t0 (from index 1)
	assert fused.sample_time().compare_in_domain(t0)! == 0

	// Partitioned reduction (split [0..1) + [1..3)) must be bit-for-bit identical!
	mut b0 := [batch[0].clone()]
	mut b1 := [batch[1].clone(), batch[2].clone()]
	defer {
		b0[0].destroy()
		b1[0].destroy()
		b1[1].destroy()
		unsafe {
			b0.free()
			b1.free()
		}
	}
	mut p0 := observations.reduce_scalar_estimates_partition(b0, 0, units.unit_kilometer(),
		now, pol)!
	defer {
		p0.destroy()
	}
	mut p1 := observations.reduce_scalar_estimates_partition(b1, 1, units.unit_kilometer(),
		now, pol)!
	defer {
		p1.destroy()
	}
	mut parts := [p0, p1]
	defer {
		unsafe { parts.free() }
	}
	mut fused_p := observations.finalize_scalar_estimate_partitions(parts, f_src, f_mdl)!
	defer {
		fused_p.destroy()
	}
	vp := fused_p.value() or { -1.0 }
	mut fup := fused_p.uncertainty_copy()!
	sp := fup.std_dev()!
	fup.destroy()
	assert math.f64_bits(vp) == math.f64_bits(val)
	assert math.f64_bits(sp) == math.f64_bits(fstd)
	assert fused_p.quality().status() == fused.quality().status()
	assert fused_p.sample_time().compare_in_domain(t0)! == 0
}

fn verify_estimate_worker_split(batch []observations.Estimate[f64], p_cnt int, target_u units.Unit, f_src provenance.Source, f_mdl provenance.ModelRef, t0 provenance.SampleTime, pol observations.ReadPolicy, ref_v f64, ref_s f64) ! {
	n := batch.len
	mut parts := []observations.ScalarEstimateFusionPart{cap: p_cnt}
	defer {
		for k := 0; k < parts.len; k++ {
			parts[k].destroy()
		}
		unsafe { parts.free() }
	}
	for w := 0; w < p_cnt; w++ {
		lo := (w * n) / p_cnt
		hi := ((w + 1) * n) / p_cnt
		if lo < hi {
			// Read-only slice view over batch[lo..hi]: zero cloning, zero leaks!
			part := observations.reduce_scalar_estimates_partition(batch[lo..hi], lo,
				target_u, t0, pol)!
			parts << part
		}
	}
	mut got := observations.finalize_scalar_estimate_partitions(parts, f_src, f_mdl)!
	defer {
		got.destroy()
	}
	gv := got.value() or { -1.0 }
	mut gu := got.uncertainty_copy()!
	gs := gu.std_dev()!
	gu.destroy()
	assert math.f64_bits(gv) == math.f64_bits(ref_v)
	assert math.f64_bits(gs) == math.f64_bits(ref_s)
}

fn test_fuse_scalar_estimates_batch_bit_exact_workers_and_affine_temperature() ! {
	t0 := provenance.from_device_clock(1, 1_000_000_000)!
	mut src := provenance.new_source('sensor/temp-bank')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('rtd', '1.0', .direct_measurement)!
	defer {
		mdl.destroy()
	}
	mut f_src := provenance.new_source('sensor/temp-fused')!
	defer {
		f_src.destroy()
	}
	mut f_mdl := provenance.new_model('temp_batch', '1.0', .weighted_fusion)!
	defer {
		f_mdl.destroy()
	}

	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}
	worker_counts := [1, 2, 4, 8]
	defer {
		unsafe { worker_counts.free() }
	}

	// 1. Mixed affine Celsius + Kelvin temperatures (150 estimates -> exact 298.15 K)
	n_temp := 150
	mut temp_batch := []observations.Estimate[f64]{cap: n_temp}
	defer {
		for k := 0; k < temp_batch.len; k++ {
			temp_batch[k].destroy()
		}
		unsafe { temp_batch.free() }
	}
	for i := 0; i < n_temp; i++ {
		mut u := uncertainty.from_std_dev(0.25 + f64((i / 2) % 5) * 0.1)!
		delta := if (i & 1) == 0 { 0.5 } else { -0.5 }
		if (i % 3) == 0 {
			temp_batch << observations.new_estimate[f64](298.15 + delta, src, mdl, t0,
				units.unit_kelvin(), quality.valid(), u)!
		} else {
			temp_batch << observations.new_estimate[f64](25.0 + delta, src, mdl, t0,
				units.unit_celsius(), quality.valid(), u)!
		}
		u.destroy()
	}
	mut ref_temp := observations.fuse_scalar_estimates_batch(temp_batch, f_src, f_mdl, t0,
		pol)!
	defer {
		ref_temp.destroy()
	}
	ref_tv := ref_temp.value() or { -1.0 }
	mut ref_tu := ref_temp.uncertainty_copy()!
	ref_ts := ref_tu.std_dev()!
	ref_tu.destroy()
	assert math.abs(ref_tv - 298.15) < 1e-12
	for p_cnt in worker_counts {
		verify_estimate_worker_split(temp_batch, p_cnt, units.unit_kelvin(), f_src, f_mdl,
			t0, pol, ref_tv, ref_ts)!
	}

	// 2. Catastrophic cancellation stress: +/-1e14 + 25.0 m across 200 estimates (exact 25.0 m)
	n_can := 200
	mut can_batch := []observations.Estimate[f64]{cap: n_can}
	defer {
		for k := 0; k < can_batch.len; k++ {
			can_batch[k].destroy()
		}
		unsafe { can_batch.free() }
	}
	for i := 0; i < n_can; i++ {
		mut u := uncertainty.from_std_dev(0.5 + f64((i / 2) % 7) * 0.25)!
		base := if (i & 1) == 0 { 1e14 } else { -1e14 }
		can_batch << observations.new_estimate[f64](base + 25.0, src, mdl, t0, units.unit_meter(),
			quality.valid(), u)!
		u.destroy()
	}
	mut ref_can := observations.fuse_scalar_estimates_batch(can_batch, f_src, f_mdl, t0, pol)!
	defer {
		ref_can.destroy()
	}
	ref_cv := ref_can.value() or { -1.0 }
	mut ref_cu := ref_can.uncertainty_copy()!
	ref_cs := ref_cu.std_dev()!
	ref_cu.destroy()
	assert math.abs(ref_cv - 25.0) < 1e-12
	for p_cnt in worker_counts {
		verify_estimate_worker_split(can_batch, p_cnt, units.unit_meter(), f_src, f_mdl, t0,
			pol, ref_cv, ref_cs)!
	}
}

fn test_fuse_scalar_estimates_batch_fail_closed_negative_cases() ! {
	mut mc := make_batch_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(200 * time.millisecond)!
	t_late := provenance.from_instant(mc.monotonic_now()!)!

	mut src := provenance.new_source('sensor/neg')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('m', '1.0', .direct_measurement)!
	defer {
		mdl.destroy()
	}
	pol := observations.ReadPolicy{
		max_age:   50 * time.millisecond
		usability: .valid_only
	}

	// Empty batch -> err_invalid_estimate
	empty := []observations.Estimate[f64]{}
	defer {
		unsafe { empty.free() }
	}
	if mut e := observations.fuse_scalar_estimates_batch(empty, src, mdl, t0, pol) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_invalid_estimate, .invalid_input)
	}

	// Stale estimate -> err_stale_observation
	mut u1 := uncertainty.from_std_dev(1.0)!
	defer {
		u1.destroy()
	}
	mut stale_e := observations.new_estimate[f64](10.0, src, mdl, t0, units.unit_meter(),
		quality.valid(), u1)!
	defer {
		stale_e.destroy()
	}
	mut stale_b := [stale_e.clone()]
	defer {
		stale_b[0].destroy()
		unsafe { stale_b.free() }
	}
	if mut e := observations.fuse_scalar_estimates_batch(stale_b, src, mdl, t_late, pol) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_stale_observation, .timeout)
	}

	// Dimension mismatch -> err_unit_mismatch
	mut temp_e := observations.new_estimate[f64](25.0, src, mdl, t0, units.unit_celsius(),
		quality.valid(), u1)!
	defer {
		temp_e.destroy()
	}
	mut mis_b := [stale_e.clone(), temp_e.clone()]
	defer {
		mis_b[0].destroy()
		mis_b[1].destroy()
		unsafe { mis_b.free() }
	}
	if mut e := observations.fuse_scalar_estimates_batch(mis_b, src, mdl, t0, pol) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_unit_mismatch, .invalid_input)
	}

	// Interval uncertainty rejected -> err_invalid_uncertainty
	mut u_iv := uncertainty.from_interval(uncertainty.new_interval(9.0, 11.0)!)!
	defer {
		u_iv.destroy()
	}
	mut iv_e := observations.new_estimate[f64](10.0, src, mdl, t0, units.unit_meter(),
		quality.valid(), u_iv)!
	defer {
		iv_e.destroy()
	}
	mut iv_b := [iv_e.clone()]
	defer {
		iv_b[0].destroy()
		unsafe { iv_b.free() }
	}
	if mut e := observations.fuse_scalar_estimates_batch(iv_b, src, mdl, t0, pol) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}

	// Zero std_dev rejected -> err_invalid_uncertainty
	mut u_zero := uncertainty.from_std_dev(0.0)!
	defer {
		u_zero.destroy()
	}
	mut z_e := observations.new_estimate[f64](10.0, src, mdl, t0, units.unit_meter(), quality.valid(),
		u_zero)!
	defer {
		z_e.destroy()
	}
	mut z_b := [z_e.clone()]
	defer {
		z_b[0].destroy()
		unsafe { z_b.free() }
	}
	if mut e := observations.fuse_scalar_estimates_batch(z_b, src, mdl, t0, pol) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}

	// Absent estimate rejected -> err_missing_value
	mut abs_e := observations.new_absent_estimate[f64](src, mdl, t0, units.unit_meter(),
		quality.unknown(.no_data)!)!
	defer {
		abs_e.destroy()
	}
	mut abs_b := [abs_e.clone()]
	defer {
		abs_b[0].destroy()
		unsafe { abs_b.free() }
	}
	if mut e := observations.fuse_scalar_estimates_batch(abs_b, src, mdl, t0, pol) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_missing_value, .not_found)
	}

	// M4: extreme unit scale ratios (1e200 <-> 1e-200) convert representable std_dev cleanly
	dim_len := units.unit_meter().dimension()
	u_big := units.new_unit(dim_len, 1e200, 0.0)!
	u_small := units.new_unit(dim_len, 1e-200, 0.0)!
	mut u_std_small := uncertainty.from_std_dev(1e-200)!
	defer {
		u_std_small.destroy()
	}
	mut u_std_big := uncertainty.from_std_dev(1e200)!
	defer {
		u_std_big.destroy()
	}
	mut e_big_to_small := observations.new_estimate[f64](1e-200, src, mdl, t0, u_big,
		quality.valid(), u_std_small)!
	defer {
		e_big_to_small.destroy()
	}
	mut e_small_ref := observations.new_estimate[f64](1e200, src, mdl, t0, u_small, quality.valid(),
		u_std_big)!
	defer {
		e_small_ref.destroy()
	}
	mut ext_fwd := [e_small_ref, e_big_to_small]
	defer {
		unsafe { ext_fwd.free() }
	}
	mut fused_fwd := observations.fuse_scalar_estimates_batch(ext_fwd, src, mdl, t0, pol)!
	defer {
		fused_fwd.destroy()
	}
	assert math.abs((fused_fwd.value() or { 0.0 }) - 1e200) / 1e200 < 1e-14
	mut fu_fwd := fused_fwd.uncertainty_copy()!
	assert math.abs(fu_fwd.std_dev()! - (1e200 / math.sqrt(2.0))) / 1e200 < 1e-14
	fu_fwd.destroy()

	mut ext_rev := [e_big_to_small, e_small_ref]
	defer {
		unsafe { ext_rev.free() }
	}
	mut fused_rev := observations.fuse_scalar_estimates_batch(ext_rev, src, mdl, t0, pol)!
	defer {
		fused_rev.destroy()
	}
	assert math.abs((fused_rev.value() or { 0.0 }) - 1e-200) / 1e-200 < 1e-14
	mut fu_rev := fused_rev.uncertainty_copy()!
	assert math.abs(fu_rev.std_dev()! - (1e-200 / math.sqrt(2.0))) / 1e-200 < 1e-14
	fu_rev.destroy()

	// Rev-7: finalize_scalar_estimate_partitions rejects mismatched policy or mismatched now
	pol_alt := observations.ReadPolicy{
		max_age:   50 * time.millisecond
		usability: .allow_uncertain
	}
	mut p_a := observations.reduce_scalar_estimates_partition(stale_b, 0, units.unit_meter(),
		t0, pol)!
	defer {
		p_a.destroy()
	}
	mut p_b_pol := observations.reduce_scalar_estimates_partition(stale_b, 1, units.unit_meter(),
		t0, pol_alt)!
	defer {
		p_b_pol.destroy()
	}
	mut bad_pol_parts := [p_a, p_b_pol]
	defer {
		unsafe { bad_pol_parts.free() }
	}
	if mut e := observations.finalize_scalar_estimate_partitions(bad_pol_parts, src, mdl) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_invalid_policy, .invalid_input)
	}
	mc.advance(10 * time.millisecond)!
	t_diff := provenance.from_instant(mc.monotonic_now()!)!
	pol_wide := observations.ReadPolicy{
		max_age:   500 * time.millisecond
		usability: .valid_only
	}
	mut p_t0 := observations.reduce_scalar_estimates_partition(stale_b, 0, units.unit_meter(),
		t0, pol_wide)!
	defer {
		p_t0.destroy()
	}
	mut p_td := observations.reduce_scalar_estimates_partition(stale_b, 1, units.unit_meter(),
		t_diff, pol_wide)!
	defer {
		p_td.destroy()
	}
	mut bad_now_parts := [p_t0, p_td]
	defer {
		unsafe { bad_now_parts.free() }
	}
	if mut e := observations.finalize_scalar_estimate_partitions(bad_now_parts, src, mdl) {
		e.destroy()
		assert false
	} else {
		expect_batch_err(err, observations.err_invalid_estimate, .invalid_input)
	}
}

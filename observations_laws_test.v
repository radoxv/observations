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

fn approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_law_absence_distinct_from_zero() ! {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/zero-law')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('const', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	mut obs_zero := observations.new_observation[f64](0.0, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		obs_zero.destroy()
	}
	mut obs_unk := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
		quality.unknown(.no_data)!)!
	defer {
		obs_unk.destroy()
	}
	mut obs_bad := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
		quality.bad(.sensor_fault)!)!
	defer {
		obs_bad.destroy()
	}

	assert obs_zero.has_value()
	assert (obs_zero.value() or { -1.0 }) == 0.0
	assert obs_zero.require_fresh(t0, 10 * time.millisecond)! == 0.0

	assert !obs_unk.has_value()
	assert obs_unk.value() == none
	assert !obs_bad.has_value()
	assert obs_bad.value() == none

	if _ := obs_unk.require_fresh(t0, 10 * time.millisecond) {
		assert false
	} else {
		c := errors.code_of(err)
		errors.destroy_error(err)
		assert c == observations.err_missing_value
	}

	mut unc_zero := uncertainty.from_std_dev(0.1)!
	defer {
		unc_zero.destroy()
	}
	mut est_zero := observations.new_estimate[f64](0.0, src, mdl, t0, units.unit_celsius(),
		quality.valid(), unc_zero)!
	defer {
		est_zero.destroy()
	}
	mut est_unk := observations.new_absent_estimate[f64](src, mdl, t0, units.unit_celsius(),
		quality.unknown(.no_data)!)!
	defer {
		est_unk.destroy()
	}
	assert est_zero.has_value()
	assert est_zero.require_fresh(t0, 10 * time.millisecond)! == 0.0
	assert !est_unk.has_value()
	assert est_unk.value() == none
}

fn test_law_affine_temperature_conversions_and_roundtrip() ! {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/therm')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	// -40 C == -40 F, -273.15 C == 0 K
	mut unc_std := uncertainty.from_std_dev(0.5)!
	defer {
		unc_std.destroy()
	}
	mut obs_c40 := observations.new_observation_with_uncertainty[f64](-40.0, src, t0,
		units.unit_celsius(), quality.valid(), unc_std)!
	defer {
		obs_c40.destroy()
	}
	mut obs_f40 := observations.convert_observation_f64(obs_c40, units.unit_fahrenheit())!
	defer {
		obs_f40.destroy()
	}
	assert approx_eq(obs_f40.value() or { 0.0 }, -40.0, 1e-12)
	mut uf := obs_f40.uncertainty_copy()!
	assert approx_eq(uf.std_dev()!, 0.9, 1e-12) // 0.5 * (9/5)
	uf.destroy()

	mut obs_c_abs := observations.new_observation[f64](-273.15, src, t0, units.unit_celsius(),
		quality.valid())!
	defer {
		obs_c_abs.destroy()
	}
	mut obs_k_abs := observations.convert_observation_f64(obs_c_abs, units.unit_kelvin())!
	defer {
		obs_k_abs.destroy()
	}
	assert approx_eq(obs_k_abs.value() or { 1.0 }, 0.0, 1e-12)

	// Interval round-trip C -> F -> C
	mut unc_iv := uncertainty.from_interval(uncertainty.new_interval(20.0, 25.0)!)!
	defer {
		unc_iv.destroy()
	}
	mut obs_iv_c := observations.new_observation_with_uncertainty[f64](22.5, src, t0,
		units.unit_celsius(), quality.valid(), unc_iv)!
	defer {
		obs_iv_c.destroy()
	}
	mut obs_iv_f := observations.convert_observation_f64(obs_iv_c, units.unit_fahrenheit())!
	defer {
		obs_iv_f.destroy()
	}
	mut iv_f_unc := obs_iv_f.uncertainty_copy()!
	iv_f := iv_f_unc.interval()!
	iv_f_unc.destroy()
	assert approx_eq(iv_f.lower(), 68.0, 1e-12)
	assert approx_eq(iv_f.upper(), 77.0, 1e-12)

	mut obs_iv_rt := observations.convert_observation_f64(obs_iv_f, units.unit_celsius())!
	defer {
		obs_iv_rt.destroy()
	}
	mut iv_rt_unc := obs_iv_rt.uncertainty_copy()!
	iv_rt := iv_rt_unc.interval()!
	iv_rt_unc.destroy()
	assert approx_eq(iv_rt.lower(), 20.0, 1e-12)
	assert approx_eq(iv_rt.upper(), 25.0, 1e-12)
}

fn test_law_linear_r_squared_covariance_physics() ! {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/lidar')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('range', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	mut cov := uncertainty.new_isotropic_covariance(1, 4.0)!
	defer {
		cov.destroy()
	}
	mut unc := uncertainty.from_covariance(cov)!
	defer {
		unc.destroy()
	}
	mut est_m := observations.new_estimate[f64](2500.0, src, mdl, t0, units.unit_meter(),
		quality.valid(), unc)!
	defer {
		est_m.destroy()
	}
	mut est_km := observations.convert_estimate_f64(est_m, units.unit_kilometer())!
	defer {
		est_km.destroy()
	}
	assert approx_eq(est_km.value() or { 0.0 }, 2.5, 1e-12)
	mut ukm := est_km.uncertainty_copy()!
	assert approx_eq(ukm.variance()!, 4e-6, 1e-15)
	ukm.destroy()

	mut est_rt := observations.convert_estimate_f64(est_km, units.unit_meter())!
	defer {
		est_rt.destroy()
	}
	assert approx_eq(est_rt.value() or { 0.0 }, 2500.0, 1e-9)
	mut urt := est_rt.uncertainty_copy()!
	assert approx_eq(urt.variance()!, 4.0, 1e-12)
	urt.destroy()
	assert est_km.model_view().name == 'range'
}

fn test_law_scalar_fusion_commutativity_and_freshness_monotonicity() ! {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut src_a := provenance.new_source('sensor/a')!
	defer {
		src_a.destroy()
	}
	mut src_b := provenance.new_source('sensor/b')!
	defer {
		src_b.destroy()
	}
	mut src_f := provenance.new_source('fusion/out')!
	defer {
		src_f.destroy()
	}
	mut mdl := provenance.new_model('fuse', '1.0', .weighted_fusion)!
	defer {
		mdl.destroy()
	}

	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(40 * time.millisecond)!
	t1 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(20 * time.millisecond)!
	t_now := provenance.from_instant(mc.monotonic_now()!)!

	mut ua := uncertainty.from_std_dev(2.0)!
	defer {
		ua.destroy()
	}
	mut ub := uncertainty.from_std_dev(0.002)! // 2.0 m in km
	defer {
		ub.destroy()
	}

	mut est_a := observations.new_estimate[f64](1000.0, src_a, mdl, t0, units.unit_meter(),
		quality.valid(), ua)!
	defer {
		est_a.destroy()
	}
	mut est_b := observations.new_estimate[f64](1.0, src_b, mdl, t1, units.unit_kilometer(),
		quality.uncertain(.uncalibrated)!, ub)!
	defer {
		est_b.destroy()
	}
	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .allow_uncertain
	}

	mut ab := observations.fuse_scalar_estimates(est_a, est_b, src_f, mdl, t_now, pol)!
	defer {
		ab.destroy()
	}
	mut ba := observations.fuse_scalar_estimates(est_b, est_a, src_f, mdl, t_now, pol)!
	defer {
		ba.destroy()
	}
	mut ba_m := observations.convert_estimate_f64(ba, units.unit_meter())!
	defer {
		ba_m.destroy()
	}

	assert approx_eq(ab.value() or { 0.0 }, ba_m.value() or { -1.0 }, 1e-12)
	mut uab := ab.uncertainty_copy()!
	mut uba := ba_m.uncertainty_copy()!
	std_ab := uab.std_dev()!
	std_ba := uba.std_dev()!
	uab.destroy()
	uba.destroy()
	assert approx_eq(std_ab, std_ba, 1e-12)
	assert std_ab < 2.0
	assert ab.quality().is_uncertain()
	assert ab.sample_time().compare_in_domain(t0)! == 0

	// Advance clock so t0 (oldest contributor) is 101ms old while t1 is only 61ms old.
	mc.advance(41 * time.millisecond)!
	t_expired := provenance.from_instant(mc.monotonic_now()!)!
	if _ := ab.require_fresh_with_policy(t_expired, pol) {
		assert false
	} else {
		c := errors.code_of(err)
		errors.destroy_error(err)
		assert c == observations.err_stale_observation
	}
}

fn test_law_scalar_fusion_unequal_mean_std_cross_unit_oracle() ! {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut src_a := provenance.new_source('sensor/a')!
	defer {
		src_a.destroy()
	}
	mut src_b := provenance.new_source('sensor/b')!
	defer {
		src_b.destroy()
	}
	mut src_f := provenance.new_source('fusion/oracle')!
	defer {
		src_f.destroy()
	}
	mut mdl := provenance.new_model('fuse', '1.0', .weighted_fusion)!
	defer {
		mdl.destroy()
	}

	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t_now := provenance.from_instant(mc.monotonic_now()!)!

	// est_a: 100.0 m, std = 3.0 m (var = 9.0)
	// est_b: 0.25 km (= 250.0 m), std = 0.004 km (= 4.0 m, var = 16.0)
	// Closed-form inverse-variance oracle:
	// w_a = 1/9, w_b = 1/16, w_sum = 25/144
	// fused_var = 144/25 = 5.76 -> fused_std = 2.4 m
	// fused_mean = (100/9 + 250/16) / (25/144) = (1600 + 2250) / 25 = 154.0 m
	mut ua := uncertainty.from_std_dev(3.0)!
	defer {
		ua.destroy()
	}
	mut ub := uncertainty.from_std_dev(0.004)!
	defer {
		ub.destroy()
	}
	mut est_a := observations.new_estimate[f64](100.0, src_a, mdl, t0, units.unit_meter(),
		quality.valid(), ua)!
	defer {
		est_a.destroy()
	}
	mut est_b := observations.new_estimate[f64](0.25, src_b, mdl, t0, units.unit_kilometer(),
		quality.valid(), ub)!
	defer {
		est_b.destroy()
	}
	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}

	mut ab := observations.fuse_scalar_estimates(est_a, est_b, src_f, mdl, t_now, pol)!
	defer {
		ab.destroy()
	}
	assert approx_eq(ab.value() or { 0.0 }, 154.0, 1e-12)
	mut uab := ab.uncertainty_copy()!
	std_ab := uab.std_dev()!
	uab.destroy()
	assert approx_eq(std_ab, 2.4, 1e-12)

	mut ba := observations.fuse_scalar_estimates(est_b, est_a, src_f, mdl, t_now, pol)!
	defer {
		ba.destroy()
	}
	mut ba_m := observations.convert_estimate_f64(ba, units.unit_meter())!
	defer {
		ba_m.destroy()
	}
	assert approx_eq(ba_m.value() or { 0.0 }, 154.0, 1e-12)
	mut uba := ba_m.uncertainty_copy()!
	std_ba := uba.std_dev()!
	uba.destroy()
	assert approx_eq(std_ba, 2.4, 1e-12)
}

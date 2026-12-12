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

fn make_test_clock() !clock.ManualClock {
	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	return clock.new_manual_clock(ts, 1_000_000_000)
}

fn assert_err(err IError, expected_code int, expected_cat errors.Code) {
	c := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	assert c == expected_code
	assert cat == expected_cat
}

fn test_read_policy_validation() ! {
	p_ok := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}
	p_ok.validate()!

	p_neg := observations.ReadPolicy{
		max_age:   -1 * time.nanosecond
		usability: .valid_only
	}
	if _ := p_neg.validate() {
		assert false
	} else {
		assert_err(err, observations.err_invalid_limit, .invalid_input)
	}

	p_unset := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .unset
	}
	if _ := p_unset.validate() {
		assert false
	} else {
		assert_err(err, observations.err_invalid_policy, .invalid_input)
	}

	p_zero := observations.ReadPolicy{}
	if _ := p_zero.validate() {
		assert false
	} else {
		assert_err(err, observations.err_invalid_policy, .invalid_input)
	}
}

fn test_observation_lifecycle_and_sequence() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/temp-1')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	u := units.unit_celsius()

	mut obs := observations.new_observation[f64](21.5, src, t0, u, quality.valid())!
	defer {
		obs.destroy()
	}
	assert obs.is_valid()
	assert obs.has_value()
	assert !obs.has_uncertainty()
	assert obs.value() or { -1.0 } == 21.5
	assert obs.sequence() == none
	assert obs.uncertainty_kind() == none
	assert obs.source_view().id == 'sensor/temp-1'
	assert obs.unit().scale() == u.scale()
	assert obs.quality() == quality.valid()

	mut obs_seq0 := obs.with_sequence(0)!
	defer {
		obs_seq0.destroy()
	}
	assert obs_seq0.sequence() or { u64(999) } == u64(0)

	mut cloned := obs_seq0.clone()
	assert cloned.is_valid()
	assert cloned.sequence() or { u64(999) } == u64(0)
	cloned.destroy()
	cloned.destroy() // idempotent
	assert !cloned.is_valid()

	if _ := cloned.with_sequence(1) {
		assert false
	} else {
		assert_err(err, observations.err_uninitialized, .invalid_input)
	}
	if mut uc := obs.uncertainty_copy() {
		uc.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}
}

fn test_observation_payload_and_unit_validation() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/multi')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	// Invalid unit
	if mut o := observations.new_observation[f64](1.0, src, t0, units.Unit{}, quality.valid()) {
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_unit, .invalid_input)
	}

	// Non-finite f64 and f32
	if mut o := observations.new_observation[f64](math.nan(), src, t0, units.unit_meter(),
		quality.valid())
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_nan_or_inf, .invalid_input)
	}
	if mut o := observations.new_observation[f32](f32(math.inf(1)), src, t0, units.unit_meter(),
		quality.valid())
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_nan_or_inf, .invalid_input)
	}

	// Quantity exact unit agreement
	q_m := units.new_quantity(10.0, units.unit_meter())!
	mut obs_q := observations.new_observation[units.Quantity](q_m, src, t0, units.unit_meter(),
		quality.valid())!
	obs_q.destroy()

	q_km := units.new_quantity(1.0, units.unit_kilometer())!
	if mut o := observations.new_observation[units.Quantity](q_km, src, t0, units.unit_meter(),
		quality.valid())
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_unit_mismatch, .invalid_input)
	}
	if mut o := observations.new_observation[units.Quantity](units.Quantity{}, src, t0,
		units.unit_meter(), quality.valid())
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_unit, .invalid_input)
	}

	// Scalar uncertainty dim == 1 check
	mut cov2 := uncertainty.new_isotropic_covariance(2, 1.0)!
	defer {
		cov2.destroy()
	}
	mut unc2 := uncertainty.from_covariance(cov2)!
	defer {
		unc2.destroy()
	}
	if mut o := observations.new_observation_with_uncertainty[f64](5.0, src, t0, units.unit_meter(),
		quality.valid(), unc2)
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}
}

fn test_observation_absence_freshness_and_errors() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	mut mc_other := make_test_clock()!
	defer {
		mc_other.destroy()
	}
	mut src := provenance.new_source('sensor/a')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(50 * time.millisecond)!
	t_now := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(100 * time.millisecond)!
	t_late := provenance.from_instant(mc.monotonic_now()!)!
	t_other := provenance.from_instant(mc_other.monotonic_now()!)!

	// Absent observation rejects valid quality
	if mut o := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
		quality.valid())
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_observation, .invalid_input)
	}

	mut absent := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
		quality.unknown(.no_data)!)!
	defer {
		absent.destroy()
	}
	assert !absent.has_value()
	assert absent.value() == none

	if _ := absent.require_value(.allow_degraded) {
		assert false
	} else {
		assert_err(err, observations.err_missing_value, .not_found)
	}
	if _ := absent.require_fresh(t_now, 100 * time.millisecond) {
		assert false
	} else {
		assert_err(err, observations.err_missing_value, .not_found)
	}

	// Present uncertain observation
	mut obs := observations.new_observation[f64](0.0, src, t0, units.unit_celsius(),
		quality.uncertain(.uncalibrated)!)!
	defer {
		obs.destroy()
	}
	assert obs.has_value()
	assert obs.value() or { -99.0 } == 0.0

	if _ := obs.require_fresh(t_now, 100 * time.millisecond) {
		assert false
	} else {
		assert_err(err, observations.err_unusable_quality, .invalid_input)
	}
	val := obs.require_fresh_with_policy(t_now, observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .allow_uncertain
	})!
	assert val == 0.0

	// Stale
	if _ := obs.require_fresh_with_policy(t_late, observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .allow_degraded
	})
	{
		assert false
	} else {
		assert_err(err, observations.err_stale_observation, .timeout)
	}

	// Clock domain mismatch
	if _ := obs.require_fresh(t_other, 100 * time.millisecond) {
		assert false
	} else {
		assert_err(err, observations.err_clock_domain_mismatch, .conflict)
	}

	// Future observation
	mut obs_future := observations.new_observation[f64](1.0, src, t_late, units.unit_celsius(),
		quality.valid())!
	defer {
		obs_future.destroy()
	}
	if _ := obs_future.require_fresh(t_now, 100 * time.millisecond) {
		assert false
	} else {
		assert_err(err, observations.err_future_observation, .invalid_input)
	}

	// evaluate_freshness downgrades present but leaves unknown unchanged
	mut eval_obs := obs.evaluate_freshness(t_late, 100 * time.millisecond)!
	defer {
		eval_obs.destroy()
	}
	assert eval_obs.quality().is_stale()

	mut eval_abs := absent.evaluate_freshness(t_late, 100 * time.millisecond)!
	defer {
		eval_abs.destroy()
	}
	assert eval_abs.quality().is_unknown()
}

fn test_estimate_lifecycle_and_fusion_errors() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('est/fusion')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('kalman', '1.0', .kalman_filter)!
	defer {
		mdl.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(20 * time.millisecond)!
	t1 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(10 * time.millisecond)!
	t_now := provenance.from_instant(mc.monotonic_now()!)!

	mut unc_std := uncertainty.from_std_dev(2.0)!
	defer {
		unc_std.destroy()
	}
	mut unc_iv := uncertainty.from_interval(uncertainty.new_interval(1.0, 3.0)!)!
	defer {
		unc_iv.destroy()
	}
	mut unc_zero := uncertainty.from_std_dev(0.0)!
	defer {
		unc_zero.destroy()
	}

	mut est_a := observations.new_estimate[f64](10.0, src, mdl, t0, units.unit_meter(),
		quality.valid(), unc_std)!
	defer {
		est_a.destroy()
	}
	assert est_a.model_view().name == 'kalman'
	mut uc := est_a.uncertainty_copy()!
	assert uc.std_dev()! == 2.0
	uc.destroy()

	mut est_iv := observations.new_estimate[f64](10.0, src, mdl, t1, units.unit_meter(),
		quality.valid(), unc_iv)!
	defer {
		est_iv.destroy()
	}
	mut est_zero := observations.new_estimate[f64](10.0, src, mdl, t1, units.unit_meter(),
		quality.valid(), unc_zero)!
	defer {
		est_zero.destroy()
	}
	mut est_kg := observations.new_estimate[f64](10.0, src, mdl, t1, units.unit_kilogram(),
		quality.valid(), unc_std)!
	defer {
		est_kg.destroy()
	}

	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}

	// Interval rejected in scalar fusion
	if mut f := observations.fuse_scalar_estimates(est_a, est_iv, src, mdl, t_now, pol) {
		f.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}

	// Zero std_dev rejected in scalar fusion
	if mut f := observations.fuse_scalar_estimates(est_a, est_zero, src, mdl, t_now, pol) {
		f.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}

	// Unit mismatch rejected
	if mut f := observations.fuse_scalar_estimates(est_a, est_kg, src, mdl, t_now, pol) {
		f.destroy()
		assert false
	} else {
		assert_err(err, observations.err_unit_mismatch, .invalid_input)
	}

	// Absent estimate has no dummy uncertainty
	mut est_abs := observations.new_absent_estimate[f64](src, mdl, t0, units.unit_meter(),
		quality.bad(.model_diverged)!)!
	defer {
		est_abs.destroy()
	}
	assert !est_abs.has_value()
	assert !est_abs.has_uncertainty()
	assert est_abs.value() == none

	// Estimate evaluate_freshness
	mc.advance(200 * time.millisecond)!
	t_expired := provenance.from_instant(mc.monotonic_now()!)!
	mut est_eval := est_a.evaluate_freshness(t_expired, 100 * time.millisecond)!
	defer {
		est_eval.destroy()
	}
	assert est_eval.quality().is_stale()

	// Uninitialized estimate
	zero_est := observations.Estimate[f64]{}
	if _ := zero_est.age_at(t_now) {
		assert false
	} else {
		assert_err(err, observations.err_uninitialized, .invalid_input)
	}
}

fn test_overflow_error_mapping() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/ovf')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	// Advance by max_i64 ns to trigger overflow on a second advance? Use wall clock or max_f64 uncertainty.
	mut unc_big := uncertainty.from_std_dev(math.max_f64)!
	defer {
		unc_big.destroy()
	}
	mut obs := observations.new_observation_with_uncertainty[f64](1.0, src, t0, units.unit_meter(),
		quality.valid(), unc_big)!
	defer {
		obs.destroy()
	}
	if mut conv := observations.convert_observation_f64(obs, units.unit_millimeter()) {
		conv.destroy()
		assert false
	} else {
		assert_err(err, observations.err_overflow, .invalid_input)
	}

	// map_provenance_err overflow (200015, .invalid_input) through Observation.age_at & Estimate.age_at
	t_dev0 := provenance.from_device_clock(7, 0)!
	t_dev_ovf := provenance.from_device_clock(7, u64(max_i64) + 1)!
	mut obs_dev := observations.new_observation[f64](1.0, src, t_dev0, units.unit_meter(),
		quality.valid())!
	defer {
		obs_dev.destroy()
	}
	if _ := obs_dev.age_at(t_dev_ovf) {
		assert false
	} else {
		assert_err(err, observations.err_overflow, .invalid_input)
	}

	mut mdl := provenance.new_model('ovf-mdl', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	mut unc_ok := uncertainty.from_std_dev(1.0)!
	defer {
		unc_ok.destroy()
	}
	mut est_dev := observations.new_estimate[f64](1.0, src, mdl, t_dev0, units.unit_meter(),
		quality.valid(), unc_ok)!
	defer {
		est_dev.destroy()
	}
	if _ := est_dev.age_at(t_dev_ovf) {
		assert false
	} else {
		assert_err(err, observations.err_overflow, .invalid_input)
	}
}

fn test_invalid_estimate_and_scalar_vector_covariance_guards() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/guards')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('kf', '1.0', .kalman_filter)!
	defer {
		mdl.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut unc1 := uncertainty.from_std_dev(0.5)!
	defer {
		unc1.destroy()
	}

	// Direct err_invalid_estimate (200003, .invalid_input) checks
	assert observations.err_invalid_estimate == 200003
	if mut e := observations.new_estimate[f64](1.0, src, provenance.ModelRef{}, t0, units.unit_meter(),
		quality.valid(), unc1)
	{
		e.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_estimate, .invalid_input)
	}
	if mut e := observations.new_absent_estimate[f64](src, mdl, t0, units.unit_meter(),
		quality.valid())
	{
		e.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_estimate, .invalid_input)
	}

	// 2x2 covariance rejected for integer scalar payloads u8 and i16, accepted for [2]f64
	mut cov2 := uncertainty.new_isotropic_covariance(2, 1.0)!
	defer {
		cov2.destroy()
	}
	mut unc2 := uncertainty.from_covariance(cov2)!
	defer {
		unc2.destroy()
	}

	if mut o := observations.new_observation_with_uncertainty[u8](u8(42), src, t0, units.unit_meter(),
		quality.valid(), unc2)
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}
	if mut o := observations.new_observation_with_uncertainty[i16](i16(-7), src, t0, units.unit_meter(),
		quality.valid(), unc2)
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}
	if mut e := observations.new_estimate[u8](u8(42), src, mdl, t0, units.unit_meter(),
		quality.valid(), unc2)
	{
		e.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}
	if mut e := observations.new_estimate[i16](i16(-7), src, mdl, t0, units.unit_meter(),
		quality.valid(), unc2)
	{
		e.destroy()
		assert false
	} else {
		assert_err(err, observations.err_invalid_uncertainty, .invalid_input)
	}

	mut obs_vec := observations.new_observation_with_uncertainty[[2]f64]([1.0, 2.0]!, src, t0,
		units.unit_meter(), quality.valid(), unc2)!
	defer {
		obs_vec.destroy()
	}
	assert obs_vec.has_uncertainty()
	assert (obs_vec.uncertainty_kind() or { uncertainty.UncertaintyKind.unset }) == .covariance

	mut est_vec := observations.new_estimate[[2]f64]([1.0, 2.0]!, src, mdl, t0, units.unit_meter(),
		quality.valid(), unc2)!
	defer {
		est_vec.destroy()
	}
	assert est_vec.has_uncertainty()
	assert (est_vec.uncertainty_kind() or { uncertainty.UncertaintyKind.unset }) == .covariance
}

fn test_common_offset_and_extreme_scale_interval_conversion() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/affine-extreme')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('affine', '1.0', .sample_statistics)!
	defer {
		mdl.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	// Common offset 2^60, src.scale=1, target.scale=2, val=2.0, interval=[1.0, 3.0] -> 1.0, [0.5, 1.5]
	dim_len := units.unit_meter().dimension()
	common_off := math.pow(2.0, 60)
	u_src := units.new_unit(dim_len, 1.0, common_off)!
	u_dst := units.new_unit(dim_len, 2.0, common_off)!
	mut unc_iv := uncertainty.from_interval(uncertainty.new_interval(1.0, 3.0)!)!
	defer {
		unc_iv.destroy()
	}

	mut obs_aff := observations.new_observation_with_uncertainty[f64](2.0, src, t0, u_src,
		quality.valid(), unc_iv)!
	defer {
		obs_aff.destroy()
	}
	mut obs_aff_conv := observations.convert_observation_f64(obs_aff, u_dst)!
	defer {
		obs_aff_conv.destroy()
	}
	assert obs_aff_conv.value() or { -1.0 } == 1.0
	mut u_obs_iv := obs_aff_conv.uncertainty_copy()!
	iv_obs := u_obs_iv.interval()!
	u_obs_iv.destroy()
	assert iv_obs.lower() == 0.5
	assert iv_obs.upper() == 1.5

	mut est_aff := observations.new_estimate[f64](2.0, src, mdl, t0, u_src, quality.valid(),
		unc_iv)!
	defer {
		est_aff.destroy()
	}
	mut est_aff_conv := observations.convert_estimate_f64(est_aff, u_dst)!
	defer {
		est_aff_conv.destroy()
	}
	assert est_aff_conv.value() or { -1.0 } == 1.0
	mut u_est_iv := est_aff_conv.uncertainty_copy()!
	iv_est := u_est_iv.interval()!
	u_est_iv.destroy()
	assert iv_est.lower() == 0.5
	assert iv_est.upper() == 1.5

	// Extreme-scale interval [0, 1e-200] from scale=1e200 to scale=1e-200 -> [0, 1e200]
	u_big := units.new_unit(dim_len, 1e200, 0.0)!
	u_small := units.new_unit(dim_len, 1e-200, 0.0)!
	mut unc_ext := uncertainty.from_interval(uncertainty.new_interval(0.0, 1e-200)!)!
	defer {
		unc_ext.destroy()
	}
	mut obs_ext := observations.new_observation_with_uncertainty[f64](0.0, src, t0, u_big,
		quality.valid(), unc_ext)!
	defer {
		obs_ext.destroy()
	}
	mut obs_ext_conv := observations.convert_observation_f64(obs_ext, u_small)!
	defer {
		obs_ext_conv.destroy()
	}
	mut u_ext_out := obs_ext_conv.uncertainty_copy()!
	iv_ext := u_ext_out.interval()!
	u_ext_out.destroy()
	assert iv_ext.lower() == 0.0
	assert math.abs(iv_ext.upper() - 1e200) / 1e200 < 1e-12
}

fn test_countergreen_quantity_offset_and_sequence_preservation() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mc.advance(200 * time.millisecond)!
	t_late := provenance.from_instant(mc.monotonic_now()!)!
	mut src := provenance.new_source('sensor/temp-cg')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('cg_model', '1.0', .direct_measurement)!
	defer {
		mdl.destroy()
	}
	mut unc := uncertainty.from_std_dev(0.25)!
	defer {
		unc.destroy()
	}

	// Same dimension and scale (1.0), different affine offset (Kelvin vs Celsius) -> err_unit_mismatch
	q_kelvin := units.new_quantity(298.15, units.unit_kelvin())!
	if mut o := observations.new_observation[units.Quantity](q_kelvin, src, t0, units.unit_celsius(),
		quality.valid())
	{
		o.destroy()
		assert false
	} else {
		assert_err(err, observations.err_unit_mismatch, .invalid_input)
	}
	if mut e := observations.new_estimate[units.Quantity](q_kelvin, src, mdl, t0,
		units.unit_celsius(), quality.valid(), unc)
	{
		e.destroy()
		assert false
	} else {
		assert_err(err, observations.err_unit_mismatch, .invalid_input)
	}

	// convert_observation_f64 and evaluate_freshness must preserve sequence() (0 and non-zero)
	mut obs_raw := observations.new_observation_with_uncertainty[f64](25.0, src, t0,
		units.unit_celsius(), quality.valid(), unc)!
	defer {
		obs_raw.destroy()
	}
	mut obs_seq := obs_raw.with_sequence(42)!
	defer {
		obs_seq.destroy()
	}
	mut conv := observations.convert_observation_f64(obs_seq, units.unit_kelvin())!
	defer {
		conv.destroy()
	}
	assert conv.sequence() or { u64(999) } == u64(42)

	mut evaluated := obs_seq.evaluate_freshness(t_late, 50 * time.millisecond)!
	defer {
		evaluated.destroy()
	}
	assert evaluated.quality().is_stale()
	assert evaluated.sequence() or { u64(999) } == u64(42)
	assert evaluated.has_uncertainty()

	// Absent observation/estimate conversion preserves absence on compatible units and rejects mismatch
	mut abs_obs := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
		quality.unknown(.no_data)!)!
	defer {
		abs_obs.destroy()
	}
	mut abs_conv := observations.convert_observation_f64(abs_obs, units.unit_kelvin())!
	defer {
		abs_conv.destroy()
	}
	assert !abs_conv.has_value()
	assert abs_conv.value() == none
	if mut bad_c := observations.convert_observation_f64(abs_obs, units.unit_meter()) {
		bad_c.destroy()
		assert false
	} else {
		assert_err(err, observations.err_unit_mismatch, .invalid_input)
	}
}

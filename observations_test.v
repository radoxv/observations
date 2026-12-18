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

fn test_hardening_extreme_unit_conversion_and_pair_fusion() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut src := provenance.new_source('sensor/ext-unit')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('ext_mdl', '1.0', .weighted_fusion)!
	defer {
		mdl.destroy()
	}
	dim_len := units.unit_meter().dimension()

	// Bug #5a: subnormal unit scale ratio (1e-162 / 1.5e161) must not lose ~26% precision on val
	u_sub_src := units.new_unit(dim_len, 1e-162, 0.0)!
	u_sub_dst := units.new_unit(dim_len, 1.5e161, 0.0)!
	mut u_sub_std := uncertainty.from_std_dev(1e308)!
	defer {
		u_sub_std.destroy()
	}
	mut obs_sub := observations.new_observation_with_uncertainty[f64](1e308, src, t0, u_sub_src,
		quality.valid(), u_sub_std)!
	defer {
		obs_sub.destroy()
	}
	mut obs_sub_conv := observations.convert_observation_f64(obs_sub, u_sub_dst)!
	defer {
		obs_sub_conv.destroy()
	}
	expected_sub := (1.0 / 1.5) * 1e-15
	got_sub_v := obs_sub_conv.value() or { 0.0 }
	assert math.abs(got_sub_v - expected_sub) / expected_sub < 1e-14
	mut u_sub_out := obs_sub_conv.uncertainty_copy()!
	got_sub_s := u_sub_out.std_dev()!
	u_sub_out.destroy()
	assert math.abs(got_sub_s - expected_sub) / expected_sub < 1e-14

	// Bug #5b: extreme scale ratios (1e200 <-> 1e-200) must convert representable std_dev,
	// exact zero std_dev, representable 1x1 covariance, and succeed in fuse_scalar_estimates.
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
	mut est_big := observations.new_estimate[f64](1e-200, src, mdl, t0, u_big, quality.valid(),
		u_std_small)!
	defer {
		est_big.destroy()
	}
	mut est_small := observations.new_estimate[f64](1e200, src, mdl, t0, u_small, quality.valid(),
		u_std_big)!
	defer {
		est_small.destroy()
	}
	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}
	mut fused_pair := observations.fuse_scalar_estimates(est_small, est_big, src, mdl, t0, pol)!
	defer {
		fused_pair.destroy()
	}
	assert math.abs((fused_pair.value() or { 0.0 }) - 1e200) / 1e200 < 1e-14
	mut u_fp := fused_pair.uncertainty_copy()!
	assert math.abs(u_fp.std_dev()! - (1e200 / math.sqrt(2.0))) / 1e200 < 1e-14
	u_fp.destroy()

	// Exact zero std_dev remains 0.0 across extreme scale ratios
	mut u_zero := uncertainty.from_std_dev(0.0)!
	defer {
		u_zero.destroy()
	}
	mut obs_z := observations.new_observation_with_uncertainty[f64](0.0, src, t0, u_big,
		quality.valid(), u_zero)!
	defer {
		obs_z.destroy()
	}
	mut obs_z_conv := observations.convert_observation_f64(obs_z, u_small)!
	defer {
		obs_z_conv.destroy()
	}
	mut u_z_out := obs_z_conv.uncertainty_copy()!
	assert u_z_out.std_dev()! == 0.0
	u_z_out.destroy()

	// Representable 1x1 covariance across ratio > max_f64 (2^513 / 2^-513 = 2^1026 = +Inf):
	// 2^-1050 * (2^1026)^2 = 2^1002 (exact) and round-trip back to 2^-1050.
	u_c_src := units.new_unit(dim_len, math.ldexp(1.0, 513), 0.0)!
	u_c_dst := units.new_unit(dim_len, math.ldexp(1.0, -513), 0.0)!
	mut cov_tiny := uncertainty.new_isotropic_covariance(1, math.ldexp(1.0, -1050))!
	defer {
		cov_tiny.destroy()
	}
	mut u_cov_tiny := uncertainty.from_covariance(cov_tiny)!
	defer {
		u_cov_tiny.destroy()
	}
	mut obs_cov := observations.new_observation_with_uncertainty[f64](0.0, src, t0, u_c_src,
		quality.valid(), u_cov_tiny)!
	defer {
		obs_cov.destroy()
	}
	mut obs_cov_conv := observations.convert_observation_f64(obs_cov, u_c_dst)!
	defer {
		obs_cov_conv.destroy()
	}
	mut u_cc := obs_cov_conv.uncertainty_copy()!
	got_var := u_cc.variance()!
	u_cc.destroy()
	assert got_var == math.ldexp(1.0, 1002)

	mut obs_cov_rt := observations.convert_observation_f64(obs_cov_conv, u_c_src)!
	defer {
		obs_cov_rt.destroy()
	}
	mut u_rt := obs_cov_rt.uncertainty_copy()!
	rt_var := u_rt.variance()!
	u_rt.destroy()
	assert rt_var == math.ldexp(1.0, -1050)

	// Bug #5c: strictly positive std_dev underflowing to 0.0 must fail closed with err_overflow
	mut obs_uf := observations.new_observation_with_uncertainty[f64](1.0, src, t0, u_small,
		quality.valid(), u_std_small)!
	defer {
		obs_uf.destroy()
	}
	if mut bad_uf := observations.convert_observation_f64(obs_uf, units.unit_meter()) {
		bad_uf.destroy()
		assert false
	} else {
		assert_err(err, observations.err_overflow, .invalid_input)
	}
}

fn test_hardening_round2_directed_interval_affine_cancellation_and_subnormal_unit_conv() ! {
	mut mc := make_test_clock()!
	defer {
		mc.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut src := provenance.new_source('sensor/r2-unit')!
	defer {
		src.destroy()
	}
	mut mdl := provenance.new_model('r2_mdl', '1.0', .weighted_fusion)!
	defer {
		mdl.destroy()
	}
	dim_len := units.unit_meter().dimension()

	// Adv #4 / Rev M2: converted intervals MUST outward-enclose exact converted endpoints.
	u1 := units.new_unit(dim_len, 1.0, 0.0)!
	u3 := units.new_unit(dim_len, 3.0, 0.0)!
	mut u_iv1 := uncertainty.from_interval(uncertainty.new_interval(1.0, 1.0)!)!
	defer {
		u_iv1.destroy()
	}
	mut obs_iv1 := observations.new_observation_with_uncertainty[f64](1.0, src, t0, u1,
		quality.valid(), u_iv1)!
	defer {
		obs_iv1.destroy()
	}
	mut obs_iv1_c := observations.convert_observation_f64(obs_iv1, u3)!
	defer {
		obs_iv1_c.destroy()
	}
	mut u_iv1_out := obs_iv1_c.uncertainty_copy()!
	iv1_out := u_iv1_out.interval()!
	u_iv1_out.destroy()
	// Exact 1/3 lies strictly between 0x1.5555555555555p-2 and nextafter(..., +Inf)
	third_lo := 1.0 / 3.0
	third_hi := math.nextafter(third_lo, math.inf(1))
	assert iv1_out.lower() == third_lo
	assert iv1_out.upper() == third_hi

	// Adv #5a: affine cancellation val = src.scale = 1 + eps, target.offset = 1 + 2*eps -> exact eps^2 = 2^-104
	eps := math.ldexp(1.0, -52)
	u_af_src := units.new_unit(dim_len, 1.0 + eps, 0.0)!
	u_af_dst := units.new_unit(dim_len, 1.0, 1.0 + 2.0 * eps)!
	mut obs_af := observations.new_observation[f64](1.0 + eps, src, t0, u_af_src, quality.valid())!
	defer {
		obs_af.destroy()
	}
	mut obs_af_c := observations.convert_observation_f64(obs_af, u_af_dst)!
	defer {
		obs_af_c.destroy()
	}
	assert (obs_af_c.value() or { 0.0 }) == math.ldexp(1.0, -104)

	// Adv #5b: avoidable offset subtraction overflow: (0 + max_f64 - (-max_f64)) / max_f64 == 2.0
	u_off_src := units.new_unit(dim_len, 1.0, math.max_f64)!
	u_off_dst := units.new_unit(dim_len, math.max_f64, -math.max_f64)!
	mut obs_off := observations.new_observation[f64](0.0, src, t0, u_off_src, quality.valid())!
	defer {
		obs_off.destroy()
	}
	mut obs_off_c := observations.convert_observation_f64(obs_off, u_off_dst)!
	defer {
		obs_off_c.destroy()
	}
	assert (obs_off_c.value() or { 0.0 }) == 2.0

	// Adv #10: single-rounded std_dev conversion preserves exact min_sub
	min_sub := math.f64_from_bits(u64(1))
	u_m10_src := units.new_unit(dim_len, (1.0 + eps) * math.ldexp(1.0, -538), 0.0)!
	u_m10_dst := units.new_unit(dim_len, 1.0 + 2.0 * eps, 0.0)!
	mut u_std_m10 := uncertainty.from_std_dev((1.0 + eps) * math.ldexp(1.0, -537))!
	defer {
		u_std_m10.destroy()
	}
	mut obs_m10 := observations.new_observation_with_uncertainty[f64](0.0, src, t0, u_m10_src,
		quality.valid(), u_std_m10)!
	defer {
		obs_m10.destroy()
	}
	mut obs_m10_c := observations.convert_observation_f64(obs_m10, u_m10_dst)!
	defer {
		obs_m10_c.destroy()
	}
	mut u_m10_out := obs_m10_c.uncertainty_copy()!
	assert u_m10_out.std_dev()! == min_sub
	u_m10_out.destroy()

	// Rev L3: fuse_scalar_estimates agrees with batch fusion on 1x1 covariance whose variance*r^2 underflows
	// while std*r = 1e-180 is normal!
	u_e80 := units.new_unit(dim_len, 1e-80, 0.0)!
	mut cov_1e200 := uncertainty.new_isotropic_covariance(1, 1e-200)!
	defer {
		cov_1e200.destroy()
	}
	mut u_c1 := uncertainty.from_covariance(cov_1e200)!
	defer {
		u_c1.destroy()
	}
	mut u_s180 := uncertainty.from_std_dev(1e-180)!
	defer {
		u_s180.destroy()
	}
	mut est_m := observations.new_estimate[f64](0.0, src, mdl, t0, units.unit_meter(),
		quality.valid(), u_s180)!
	defer {
		est_m.destroy()
	}
	mut est_e80 := observations.new_estimate[f64](0.0, src, mdl, t0, u_e80, quality.valid(),
		u_c1)!
	defer {
		est_e80.destroy()
	}
	pol := observations.ReadPolicy{
		max_age:   100 * time.millisecond
		usability: .valid_only
	}
	mut fused_l3 := observations.fuse_scalar_estimates(est_m, est_e80, src, mdl, t0, pol)!
	defer {
		fused_l3.destroy()
	}
	mut u_l3 := fused_l3.uncertainty_copy()!
	exp_l3 := 1e-180 / math.sqrt(2.0)
	assert math.abs(u_l3.std_dev()! - exp_l3) / exp_l3 < 1e-14
	u_l3.destroy()

	// Adv-R2 #7: exact 0.5-ULP covariance scaling preserves min_sub on cubic tie above u/2
	u_c7_src := units.new_unit(dim_len, (1.0 + eps) * math.ldexp(1.0, -537), 0.0)!
	u_c7_dst := units.new_unit(dim_len, 1.0 + 3.0 * eps, 0.0)!
	mut cov_c7 := uncertainty.new_isotropic_covariance(1, (1.0 + 4.0 * eps) * 0.5)!
	defer {
		cov_c7.destroy()
	}
	mut u_c7 := uncertainty.from_covariance(cov_c7)!
	defer {
		u_c7.destroy()
	}
	mut obs_c7 := observations.new_observation_with_uncertainty[f64](0.0, src, t0, u_c7_src,
		quality.valid(), u_c7)!
	defer {
		obs_c7.destroy()
	}
	mut obs_c7_c := observations.convert_observation_f64(obs_c7, u_c7_dst)!
	defer {
		obs_c7_c.destroy()
	}
	mut u_c7_out := obs_c7_c.uncertainty_copy()!
	assert u_c7_out.variance()! == min_sub
	u_c7_out.destroy()

	// Adv-R2 #10: exact 0.5-ULP nearest rounding on deep-tail offset and 3*(1/5) -> exact 0.6
	u_t10_src := units.new_unit(dim_len, 1.0, math.ldexp(1.0, -53))!
	u_t10_dst := units.new_unit(dim_len, 1.0, -math.ldexp(1.0, -200))!
	mut obs_t10 := observations.new_observation[f64](1.0, src, t0, u_t10_src, quality.valid())!
	defer {
		obs_t10.destroy()
	}
	mut obs_t10_c := observations.convert_observation_f64(obs_t10, u_t10_dst)!
	defer {
		obs_t10_c.destroy()
	}
	assert (obs_t10_c.value() or { 0.0 }) == math.nextafter(1.0, math.inf(1))

	u5 := units.new_unit(dim_len, 5.0, 0.0)!
	mut u_s3 := uncertainty.from_std_dev(3.0)!
	defer {
		u_s3.destroy()
	}
	mut obs_s3 := observations.new_observation_with_uncertainty[f64](3.0, src, t0, u1,
		quality.valid(), u_s3)!
	defer {
		obs_s3.destroy()
	}
	mut obs_s3_c := observations.convert_observation_f64(obs_s3, u5)!
	defer {
		obs_s3_c.destroy()
	}
	mut u_s3_out := obs_s3_c.uncertainty_copy()!
	assert u_s3_out.std_dev()! == 0.6
	u_s3_out.destroy()

	// Adv-R4 #6: overflow midpoint certification (max_f64 + 2^970 - 1 rounds to finite max_f64)
	u_ov_src := units.new_unit(dim_len, 1.0, math.ldexp(1.0, 970))!
	u_ov_dst := units.new_unit(dim_len, 1.0, 1.0)!
	mut obs_ov := observations.new_observation[f64](math.max_f64, src, t0, u_ov_src,
		quality.valid())!
	defer {
		obs_ov.destroy()
	}
	mut obs_ov_c := observations.convert_observation_f64(obs_ov, u_ov_dst)!
	defer {
		obs_ov_c.destroy()
	}
	assert (obs_ov_c.value() or { 0.0 }) == math.max_f64
}

struct ObservationsTsanArg {
	worker_id int
mut:
	ok bool
}

fn observations_tsan_worker(raw voidptr) bool {
	mut arg := unsafe { &ObservationsTsanArg(raw) }
	mut mc := make_test_clock() or {
		errors.destroy_error(err)
		return false
	}
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/tsan') or {
		errors.destroy_error(err)
		return false
	}
	defer {
		src.destroy()
	}
	u_m := units.unit_meter()
	u_km := units.unit_kilometer()
	for i := 0; i < 32; i++ {
		t0 := provenance.from_instant(mc.monotonic_now() or {
			errors.destroy_error(err)
			return false
		}) or {
			errors.destroy_error(err)
			return false
		}
		val := f64(1000 * (arg.worker_id + 1) + i)
		mut obs := observations.new_observation[f64](val, src, t0, u_m, quality.valid()) or {
			errors.destroy_error(err)
			return false
		}
		mut conv := observations.convert_observation_f64(obs, u_km) or {
			obs.destroy()
			errors.destroy_error(err)
			return false
		}
		obs.destroy()
		got := conv.value() or {
			conv.destroy()
			return false
		}
		conv.destroy()
		if math.abs(got - val * 0.001) > 1e-12 {
			return false
		}
	}
	arg.ok = true
	return true
}

fn test_concurrent_observation_conversions_tsan() {
	worker_count := 4
	mut args := []ObservationsTsanArg{len: worker_count, cap: worker_count, init: ObservationsTsanArg{
		worker_id: index
	}}
	defer {
		unsafe { args.free() }
	}
	mut threads := []thread bool{cap: worker_count}
	for i := 0; i < worker_count; i++ {
		threads << spawn observations_tsan_worker(voidptr(unsafe { &args[i] }))
	}
	mut results := threads.wait()
	defer {
		unsafe {
			threads.free()
			results.free()
		}
	}
	assert results.len == worker_count
	for i := 0; i < worker_count; i++ {
		assert results[i] && args[i].ok
	}
}

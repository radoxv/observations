module main

import time
import base.clock
import base.errors
import drift_v
import kernels.units
import math
import observations
import observations.provenance
import observations.quality
import observations.uncertainty
import x.json2

fn when_f64_core(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	v := ctx.when_any(case_id, key)!
	return match v {
		f64 { v }
		i64 { f64(v) }
		int { f64(v) }
		else { error('when."${key}" is not a number') }
	}
}

fn when_i64_core(ctx &drift_v.DriftContext, case_id string, key string) !i64 {
	v := ctx.when_any(case_id, key)!
	return match v {
		i64 { v }
		int { i64(v) }
		f64 { i64(v) }
		else { error('when."${key}" is not an integer') }
	}
}

fn run_core_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''

	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/core-1')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	match op {
		'obs_require_fresh_ok' {
			v := when_f64_core(ctx, case_id, 'float_input')!
			adv_ms := when_i64_core(ctx, case_id, 'int_input')!
			lim_ms := when_i64_core(ctx, case_id, 'int_limit')!
			mut obs := observations.new_observation[f64](v, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				obs.destroy()
			}
			mc.advance(time.Duration(adv_ms) * time.millisecond)!
			t_now := provenance.from_instant(mc.monotonic_now()!)!
			float_out = obs.require_fresh(t_now, time.Duration(lim_ms) * time.millisecond)!
			default_seq := obs.sequence()
			mut obs_seq0 := obs.with_sequence(0)!
			defer {
				obs_seq0.destroy()
			}
			s0 := obs_seq0.sequence() or { u64(999) }
			def_s := if default_seq == none { 'none' } else { 'some' }
			text_out = 'seq0=some(${s0})|default=${def_s}'
		}
		'obs_unknown_require_fresh' {
			mut absent := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
				quality.unknown(.no_data)!)!
			defer {
				absent.destroy()
			}
			mut valid_zero := observations.new_observation[f64](0.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				valid_zero.destroy()
			}
			bool_out = absent.has_value()
			bool_sec = valid_zero.has_value()
			if _ := absent.require_fresh(t0, 100 * time.millisecond) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'obs_absent_ctor_rejects_valid' {
			if mut o := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
				quality.valid())
			{
				o.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'obs_nan_rejected' {
			if mut o := observations.new_observation[f64](math.nan(), src, t0, units.unit_celsius(),
				quality.valid())
			{
				o.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'obs_stale_rejected' {
			mut obs := observations.new_observation[f64](12.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				obs.destroy()
			}
			mc.advance(200 * time.millisecond)!
			t_late := provenance.from_instant(mc.monotonic_now()!)!
			if _ := obs.require_fresh(t_late, 100 * time.millisecond) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'obs_domain_mismatch' {
			mut mc2 := clock.new_manual_clock(ts, 1_000_000_000)!
			defer {
				mc2.destroy()
			}
			t_other := provenance.from_instant(mc2.monotonic_now()!)!
			mut obs := observations.new_observation[f64](12.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				obs.destroy()
			}
			if _ := obs.require_fresh(t_other, 100 * time.millisecond) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'obs_evaluate_freshness' {
			mut obs := observations.new_observation[f64](12.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				obs.destroy()
			}
			mut abs_obs := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
				quality.unknown(.no_data)!)!
			defer {
				abs_obs.destroy()
			}
			mc.advance(200 * time.millisecond)!
			t_late := provenance.from_instant(mc.monotonic_now()!)!
			mut ev_obs := obs.evaluate_freshness(t_late, 100 * time.millisecond)!
			defer {
				ev_obs.destroy()
			}
			mut ev_abs := abs_obs.evaluate_freshness(t_late, 100 * time.millisecond)!
			defer {
				ev_abs.destroy()
			}
			text_out = 'expired=${ev_obs.quality().status()}|unknown=${ev_abs.quality().status()}'
		}
		'obs_convert_affine_c_to_k' {
			v := when_f64_core(ctx, case_id, 'float_input')!
			sd := when_f64_core(ctx, case_id, 'float_arg')!
			mut unc_sd := uncertainty.from_std_dev(sd)!
			defer {
				unc_sd.destroy()
			}
			mut obs_sd := observations.new_observation_with_uncertainty[f64](v, src, t0,
				units.unit_celsius(), quality.valid(), unc_sd)!
			defer {
				obs_sd.destroy()
			}
			mut conv_sd := observations.convert_observation_f64(obs_sd, units.unit_kelvin())!
			defer {
				conv_sd.destroy()
			}
			float_out = conv_sd.value() or { 0.0 }
			mut u_sd_out := conv_sd.uncertainty_copy()!
			float_sec = u_sd_out.std_dev()!
			u_sd_out.destroy()

			mut unc_iv := uncertainty.from_interval(uncertainty.new_interval(v - sd, v + sd)!)!
			defer {
				unc_iv.destroy()
			}
			mut obs_iv := observations.new_observation_with_uncertainty[f64](v, src, t0,
				units.unit_celsius(), quality.valid(), unc_iv)!
			defer {
				obs_iv.destroy()
			}
			mut conv_iv := observations.convert_observation_f64(obs_iv, units.unit_kelvin())!
			defer {
				conv_iv.destroy()
			}
			mut u_iv_out := conv_iv.uncertainty_copy()!
			iv_k := u_iv_out.interval()!
			u_iv_out.destroy()
			text_out = 'iv=[${iv_k.lower():.2f},${iv_k.upper():.2f}]'
		}
		'obs_convert_m_to_km_cov' {
			v := when_f64_core(ctx, case_id, 'float_input')!
			var := when_f64_core(ctx, case_id, 'float_arg')!
			mut cov := uncertainty.new_isotropic_covariance(1, var)!
			defer {
				cov.destroy()
			}
			mut unc_cov := uncertainty.from_covariance(cov)!
			defer {
				unc_cov.destroy()
			}
			mut obs := observations.new_observation_with_uncertainty[f64](v, src, t0,
				units.unit_meter(), quality.valid(), unc_cov)!
			defer {
				obs.destroy()
			}
			mut conv := observations.convert_observation_f64(obs, units.unit_kilometer())!
			defer {
				conv.destroy()
			}
			float_out = conv.value() or { 0.0 }
			mut u_out := conv.uncertainty_copy()!
			float_sec = u_out.variance()!
			u_out.destroy()
		}
		'est_rejects_multidim_cov' {
			mut mdl := provenance.new_model('kf', '1.0', .kalman_filter)!
			defer {
				mdl.destroy()
			}
			mut cov2 := uncertainty.new_isotropic_covariance(2, 1.0)!
			defer {
				cov2.destroy()
			}
			mut unc2 := uncertainty.from_covariance(cov2)!
			defer {
				unc2.destroy()
			}
			if mut est := observations.new_estimate[f64](1.0, src, mdl, t0, units.unit_meter(),
				quality.valid(), unc2)
			{
				est.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'est_absent_no_dummy' {
			mut mdl := provenance.new_model('kf', '1.0', .kalman_filter)!
			defer {
				mdl.destroy()
			}
			mut est := observations.new_absent_estimate[f64](src, mdl, t0, units.unit_meter(),
				quality.unknown(.no_data)!)!
			defer {
				est.destroy()
			}
			bool_out = est.has_value()
			bool_sec = est.has_uncertainty()
		}
		'est_fuse_km_and_m_oldest_time' {
			mut mdl := provenance.new_model('fuse', '1.0', .weighted_fusion)!
			defer {
				mdl.destroy()
			}
			mc.advance(20 * time.millisecond)!
			t1 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(10 * time.millisecond)!
			t_now := provenance.from_instant(mc.monotonic_now()!)!
			mut ua := uncertainty.from_std_dev(2.0)!
			defer {
				ua.destroy()
			}
			mut ub := uncertainty.from_std_dev(0.002)!
			defer {
				ub.destroy()
			}
			mut est_a := observations.new_estimate[f64](1000.0, src, mdl, t0, units.unit_meter(),
				quality.valid(), ua)!
			defer {
				est_a.destroy()
			}
			mut est_b := observations.new_estimate[f64](1.0, src, mdl, t1, units.unit_kilometer(),
				quality.uncertain(.uncalibrated)!, ub)!
			defer {
				est_b.destroy()
			}
			pol := observations.ReadPolicy{
				max_age:   100 * time.millisecond
				usability: .allow_uncertain
			}
			mut fused := observations.fuse_scalar_estimates(est_a, est_b, src, mdl, t_now,
				pol)!
			defer {
				fused.destroy()
			}
			float_out = fused.value() or { 0.0 }
			mut u_fused := fused.uncertainty_copy()!
			fused_std := u_fused.std_dev()!
			u_fused.destroy()
			bool_out = math.abs(fused_std - math.sqrt(2.0)) < 1e-12
			oldest_ok := fused.sample_time().compare_in_domain(t0)! == 0
			text_out = 'status=${fused.quality().status()}|oldest_ts=${oldest_ok}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['float_secondary'] = json2.Any(float_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs_json := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs_json.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs_json)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs_json)!
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_observations_core_contract() ! {
	cases := [
		'observation-require-fresh-accepts-valid-reading',
		'observation-unknown-distinct-from-zero',
		'observation-absent-ctor-rejects-valid-quality',
		'observation-non-finite-f64-rejected',
		'observation-stale-rejected',
		'observation-clock-domain-mismatch-rejected',
		'observation-evaluate-freshness-downgrades-expired-only',
		'observation-affine-celsius-to-kelvin-preserves-std-dev-and-shifts-interval',
		'observation-linear-meter-to-km-scales-covariance-by-ratio-squared',
		'estimate-scalar-rejects-multidim-covariance',
		'estimate-absent-allows-no-dummy-uncertainty',
		'estimate-scalar-fusion-converts-units-combines-quality-and-preserves-oldest-time',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'observations-core'
		test:     'tools.drift.tests.observations_core_drift_test#test_observations_core_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_core_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}

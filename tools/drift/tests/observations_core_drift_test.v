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

fn check_core_split_bit_exact(batch []observations.Estimate[f64], p_cnt int, target_u units.Unit, src provenance.Source, mdl provenance.ModelRef, now provenance.SampleTime, pol observations.ReadPolicy, ref_v f64, ref_s f64, ref_q quality.Quality, ref_oldest provenance.SampleTime) !bool {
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
			parts << observations.reduce_scalar_estimates_partition(batch[lo..hi], lo,
				target_u, now, pol)!
		}
	}
	mut got := observations.finalize_scalar_estimate_partitions(parts, src, mdl)!
	defer {
		got.destroy()
	}
	mut gu := got.uncertainty_copy()!
	gs := gu.std_dev()!
	gu.destroy()
	q := got.quality()
	oldest_eq := got.sample_time().compare_in_domain(ref_oldest)! == 0
	return math.f64_bits(got.value() or { 0.0 }) == math.f64_bits(ref_v)
		&& math.f64_bits(gs) == math.f64_bits(ref_s) && q.status() == ref_q.status()
		&& q.reason() == ref_q.reason() && q.flags() == ref_q.flags() && oldest_eq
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
		'est_fuse_batch_units_quality_oldest' {
			mut mdl := provenance.new_model('fuse_batch', '1.0', .weighted_fusion)!
			defer {
				mdl.destroy()
			}
			mc.advance(15 * time.millisecond)!
			t15 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(25 * time.millisecond)!
			t40 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(10 * time.millisecond)!
			t_now := provenance.from_instant(mc.monotonic_now()!)!
			mut u_km := uncertainty.from_std_dev(0.01)!
			defer {
				u_km.destroy()
			}
			mut u_m := uncertainty.from_std_dev(10.0)!
			defer {
				u_m.destroy()
			}
			mut cov1 := uncertainty.new_isotropic_covariance(1, 100.0)!
			defer {
				cov1.destroy()
			}
			mut u_cov1 := uncertainty.from_covariance(cov1)!
			defer {
				u_cov1.destroy()
			}
			e0 := observations.new_estimate[f64](1.0, src, mdl, t15, units.unit_kilometer(),
				quality.valid(), u_km)!
			e1 := observations.new_estimate[f64](1030.0, src, mdl, t0, units.unit_meter(),
				quality.uncertain(.uncalibrated)!, u_m)!
			e2 := observations.new_estimate[f64](970.0, src, mdl, t40, units.unit_meter(),
				quality.valid(), u_cov1)!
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
			mut fused := observations.fuse_scalar_estimates_batch(batch, src, mdl, t_now,
				pol)!
			defer {
				fused.destroy()
			}
			float_out = fused.value() or { 0.0 }
			mut fu := fused.uncertainty_copy()!
			float_sec = fu.std_dev()!
			fu.destroy()
			bool_out = fused.unit().scale() == units.unit_kilometer().scale()
			oldest_ok := fused.sample_time().compare_in_domain(t0)! == 0
			text_out = 'status=${fused.quality().status()}|oldest_ts=${oldest_ok}'
		}
		'est_fuse_batch_partition_bit_exact' {
			mut mdl := provenance.new_model('fuse_part', '1.0', .weighted_fusion)!
			defer {
				mdl.destroy()
			}
			mc.advance(10 * time.millisecond)!
			t10 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(10 * time.millisecond)!
			t20 := provenance.from_instant(mc.monotonic_now()!)!
			pol := observations.ReadPolicy{
				max_age:   100 * time.millisecond
				usability: .allow_uncertain
			}
			q_unc_a := quality.uncertain(.uncalibrated)!.with_flags(quality.flag_interpolated)!
			q_unc_b := quality.uncertain(.saturated)!.with_flags(quality.flag_clamped)!
			n := 150
			mut t_batch := []observations.Estimate[f64]{cap: n}
			mut c_batch := []observations.Estimate[f64]{cap: n}
			defer {
				for k := 0; k < t_batch.len; k++ {
					t_batch[k].destroy()
				}
				for k := 0; k < c_batch.len; k++ {
					c_batch[k].destroy()
				}
				unsafe {
					t_batch.free()
					c_batch.free()
				}
			}
			for i := 0; i < n; i++ {
				mut u := uncertainty.from_std_dev(0.25 + f64((i / 2) % 5) * 0.1)!
				// Vary timestamps and qualities across partition boundaries (oldest t0 at index 91).
				ts_i := if i == 91 {
					t0
				} else if (i % 2) == 0 {
					t10
				} else {
					t20
				}
				q_i := if i == 23 {
					q_unc_a
				} else if i == 117 {
					q_unc_b
				} else {
					quality.valid()
				}
				delta := if (i & 1) == 0 { 0.5 } else { -0.5 }
				if (i % 3) == 0 {
					t_batch << observations.new_estimate[f64](298.15 + delta, src, mdl,
						ts_i, units.unit_kelvin(), q_i, u)!
				} else {
					t_batch << observations.new_estimate[f64](25.0 + delta, src, mdl, ts_i,
						units.unit_celsius(), q_i, u)!
				}
				base := if (i & 1) == 0 { 1e14 } else { -1e14 }
				c_batch << observations.new_estimate[f64](base + 25.0, src, mdl, ts_i,
					units.unit_meter(), q_i, u)!
				u.destroy()
			}
			mut ref_t := observations.fuse_scalar_estimates_batch(t_batch, src, mdl, t20,
				pol)!
			defer {
				ref_t.destroy()
			}
			mut ref_c := observations.fuse_scalar_estimates_batch(c_batch, src, mdl, t20,
				pol)!
			defer {
				ref_c.destroy()
			}
			tv := ref_t.value() or { 0.0 }
			mut tu := ref_t.uncertainty_copy()!
			ts_val := tu.std_dev()!
			tu.destroy()
			cv := ref_c.value() or { 0.0 }
			mut cu := ref_c.uncertainty_copy()!
			cs_val := cu.std_dev()!
			cu.destroy()

			mut t_exact := ref_t.sample_time().compare_in_domain(t0)! == 0
				&& ref_t.quality().flags() == (quality.flag_interpolated | quality.flag_clamped)
			mut c_exact := ref_c.sample_time().compare_in_domain(t0)! == 0
				&& ref_c.quality().flags() == (quality.flag_interpolated | quality.flag_clamped)
			splits := [1, 2, 4, 8]!
			for p_cnt in splits {
				if !check_core_split_bit_exact(t_batch, p_cnt, units.unit_kelvin(), src,
					mdl, t20, pol, tv, ts_val, ref_t.quality(), t0)!
				{
					t_exact = false
				}
				if !check_core_split_bit_exact(c_batch, p_cnt, units.unit_meter(), src,
					mdl, t20, pol, cv, cs_val, ref_c.quality(), t0)!
				{
					c_exact = false
				}
			}
			float_out = tv
			float_sec = cv
			bool_out = t_exact
			bool_sec = c_exact
		}
		'est_fuse_batch_negative' {
			mut mdl := provenance.new_model('fuse_neg', '1.0', .weighted_fusion)!
			defer {
				mdl.destroy()
			}
			mc.advance(200 * time.millisecond)!
			t_late := provenance.from_instant(mc.monotonic_now()!)!
			pol := observations.ReadPolicy{
				max_age:   50 * time.millisecond
				usability: .valid_only
			}
			empty := []observations.Estimate[f64]{}
			defer {
				unsafe { empty.free() }
			}
			if mut e := observations.fuse_scalar_estimates_batch(empty, src, mdl, t0, pol) {
				e.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut u1 := uncertainty.from_std_dev(1.0)!
			defer {
				u1.destroy()
			}
			mut u_iv := uncertainty.from_interval(uncertainty.new_interval(9.0, 11.0)!)!
			defer {
				u_iv.destroy()
			}
			mut m_est := observations.new_estimate[f64](10.0, src, mdl, t0, units.unit_meter(),
				quality.valid(), u1)!
			defer {
				m_est.destroy()
			}
			mut c_est := observations.new_estimate[f64](25.0, src, mdl, t0, units.unit_celsius(),
				quality.valid(), u1)!
			defer {
				c_est.destroy()
			}
			mut iv_est := observations.new_estimate[f64](10.0, src, mdl, t0, units.unit_meter(),
				quality.valid(), u_iv)!
			defer {
				iv_est.destroy()
			}
			mut abs_est := observations.new_absent_estimate[f64](src, mdl, t0, units.unit_meter(),
				quality.unknown(.no_data)!)!
			defer {
				abs_est.destroy()
			}
			mut b_stale := [m_est]
			mut b_unit := [m_est, c_est]
			mut b_iv := [iv_est]
			mut b_abs := [abs_est]
			defer {
				unsafe {
					b_stale.free()
					b_unit.free()
					b_iv.free()
					b_abs.free()
				}
			}
			mut stale_c := 0
			if mut e := observations.fuse_scalar_estimates_batch(b_stale, src, mdl, t_late,
				pol)
			{
				e.destroy()
			} else {
				stale_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut unit_c := 0
			if mut e := observations.fuse_scalar_estimates_batch(b_unit, src, mdl, t0, pol) {
				e.destroy()
			} else {
				unit_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut iv_c := 0
			if mut e := observations.fuse_scalar_estimates_batch(b_iv, src, mdl, t0, pol) {
				e.destroy()
			} else {
				iv_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut abs_c := 0
			if mut e := observations.fuse_scalar_estimates_batch(b_abs, src, mdl, t0, pol) {
				e.destroy()
			} else {
				abs_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'stale=${stale_c}|unit=${unit_c}|iv=${iv_c}|abs=${abs_c}'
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
			obs_map.free()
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
		'estimate-scalar-batch-fusion-converts-units-joins-quality-and-preserves-oldest-time',
		'estimate-scalar-batch-fusion-partition-bit-exact-invariance',
		'estimate-scalar-batch-fusion-rejects-empty-stale-unit-mismatch-and-interval',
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

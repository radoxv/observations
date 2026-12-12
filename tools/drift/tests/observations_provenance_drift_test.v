module main

import drift_v
import base.clock
import base.errors
import observations.provenance
import time
import x.json2

fn run_provenance_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut bool_out := false
	mut text_out := ''

	w0 := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!

	match op {
		'manual_fresh_age' {
			age_ns := ctx.when_int(case_id, 'int_input')!
			lim_ns := ctx.when_int(case_id, 'int_limit')!
			mut mc := clock.new_manual_clock(w0, 1000)!
			defer {
				mc.destroy()
			}
			t0 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(time.Duration(age_ns))!
			t1 := provenance.from_instant(mc.monotonic_now()!)!
			observed_age := t0.require_fresh_at(t1, time.Duration(lim_ns))!
			int_out = i64(observed_age)
			bool_out = t0.is_fresh_at(t1, time.Duration(lim_ns))!
		}
		'manual_stale_rejected' {
			age_ns := ctx.when_int(case_id, 'int_input')!
			lim_ns := ctx.when_int(case_id, 'int_limit')!
			mut mc := clock.new_manual_clock(w0, 1000)!
			defer {
				mc.destroy()
			}
			t0 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(time.Duration(age_ns))!
			t1 := provenance.from_instant(mc.monotonic_now()!)!
			if _ := t0.require_fresh_at(t1, time.Duration(lim_ns)) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'future_sample_rejected' {
			mut mc := clock.new_manual_clock(w0, 1000)!
			defer {
				mc.destroy()
			}
			t0 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(50 * time.nanosecond)!
			t1 := provenance.from_instant(mc.monotonic_now()!)!
			if _ := t1.age_at(t0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'domain_mismatch_manual_wall' {
			mut mc := clock.new_manual_clock(w0, 1000)!
			defer {
				mc.destroy()
			}
			t_man := provenance.from_instant(mc.monotonic_now()!)!
			t_wall := provenance.from_wall(w0)!
			if _ := t_man.age_at(t_wall) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'domain_mismatch_two_manuals' {
			mut mc1 := clock.new_manual_clock(w0, 1000)!
			defer {
				mc1.destroy()
			}
			mut mc2 := clock.new_manual_clock(w0, 1000)!
			defer {
				mc2.destroy()
			}
			t1 := provenance.from_instant(mc1.monotonic_now()!)!
			t2 := provenance.from_instant(mc2.monotonic_now()!)!
			if _ := t1.age_at(t2) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'device_clock_zero_id' {
			if _ := provenance.from_device_clock(0, 100) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'negative_max_age' {
			t0 := provenance.from_device_clock(1, 100)!
			t1 := provenance.from_device_clock(1, 120)!
			if _ := t0.is_fresh_at(t1, time.Duration(-1)) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'age_overflow' {
			t0 := provenance.from_device_clock(1, 10)!
			t1 := provenance.from_device_clock(1, 10 + u64(max_i64) + 1)!
			if _ := t0.age_at(t1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'source_identity' {
			id_arg := ctx.when_str(case_id, 'text_arg')!
			mut s1 := provenance.new_source_with_config(provenance.SourceConfig{
				id:      id_arg
				frame:   'imu_link'
				channel: '/imu/raw'
			})!
			defer {
				s1.destroy()
			}
			mut s2 := s1.clone()
			defer {
				s2.destroy()
			}
			bool_out = s1.equals(s2)
			text_out = 'id=${s1.id()}|frame=${s1.frame()}|ch=${s1.channel()}'
		}
		'source_empty' {
			if mut s := provenance.new_source('') {
				s.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'model_unset_method' {
			if mut m := provenance.new_model('ekf', '1.0', .unset) {
				m.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_observations_provenance_contract() ! {
	cases := [
		'manual-clock-sample-time-age-and-freshness',
		'stale-sample-rejected-by-require-fresh',
		'future-sample-rejected-atomically',
		'clock-domain-mismatch-manual-vs-wall-rejected',
		'distinct-manual-clock-domains-rejected',
		'external-device-clock-zero-id-rejected',
		'negative-freshness-limit-rejected',
		'age-overflow-above-max-i64-rejected',
		'source-valid-identity-and-equals',
		'source-empty-rejected',
		'model-ref-unset-method-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'observations-provenance'
		test:     'tools.drift.tests.observations_provenance_drift_test#test_observations_provenance_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_provenance_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}

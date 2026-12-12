module main

import base.errors
import drift_v
import observations.quality
import x.json2

fn run_quality_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut bool_out := false
	mut bool_sec := false
	mut int_out := 0
	mut text_out := ''

	match op {
		'valid_with_flags' {
			q := quality.valid_with_flags(quality.flag_synthetic | quality.flag_filtered)!
			bool_out = q.is_nominal() && q.has_value()
			bool_sec = q.has_flag(quality.flag_synthetic) && q.has_flag(quality.flag_filtered)
				&& !q.has_flag(quality.flag_clamped)
			int_out = q.severity()
		}
		'absent_have_no_value' {
			qu := quality.unknown(.no_data)!
			qb := quality.bad(.sensor_fault)!
			bool_out = qu.has_value()
			bool_sec = qb.has_value()
			text_out = 'unknown=${qu.severity()}|bad=${qb.severity()}'
		}
		'invalid_status_reason_pair' {
			if _ := quality.new_quality(.valid, .sensor_fault, quality.flag_none) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'unset_status' {
			if _ := quality.new_quality(.unset, .no_data, quality.flag_none) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'unknown_flags' {
			if _ := quality.valid_with_flags(u32(1) << 10) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'usability_matrix_4x5' {
			qu := quality.uncertain(.uncalibrated)!
			qs := quality.stale(.expired)!
			qk := quality.unknown(.no_data)!
			qb := quality.bad(.sensor_fault)!
			qs_set := [quality.valid(), qu, qs, qk, qb]
			policies := [
				quality.UsabilityPolicy.valid_only,
				.allow_uncertain,
				.allow_stale,
				.allow_degraded,
			]
			prefixes := ['vo', 'au', 'as', 'ad']
			mut rows := []string{cap: 4}
			defer {
				unsafe { rows.free() }
			}
			for pi, pol in policies {
				mut bits := ''
				for q in qs_set {
					usable := q.is_usable(pol)!
					next_bits := bits + if usable { '1' } else { '0' }
					unsafe { bits.free() }
					bits = next_bits
				}
				rows << '${prefixes[pi]}=${bits}'
				unsafe { bits.free() }
			}
			text_out = rows.join('|')
		}
		'unset_usability_policy' {
			if _ := quality.valid().is_usable(.unset) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'mark_stale_monotonic' {
			sv := quality.valid().mark_stale(.expired)!
			su := quality.unknown(.no_data)!.mark_stale(.expired)!
			sb := quality.bad(.sensor_fault)!.mark_stale(.expired)!
			mut ok_err := 0
			if _ := quality.bad(.sensor_fault)!.mark_stale(.ok) {
			} else {
				ok_err = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'valid->${sv.status()}|unknown->${su.status()}|bad->${sb.status()}|ok_err=${ok_err}'
		}
		'combine_semilattice' {
			a := quality.uncertain(.uncalibrated)!.with_flags(quality.flag_filtered)!
			b := quality.stale(.expired)!.with_flags(quality.flag_interpolated)!
			id_ok := quality.combine(a, quality.valid())! == a
				&& quality.combine(quality.valid(), a)! == a
			ab := quality.combine(a, b)!
			ba := quality.combine(b, a)!
			comm_ok := ab == ba
				&& ab.flags() == (quality.flag_filtered | quality.flag_interpolated)
			bool_out = id_ok
			bool_sec = comm_ok
			int_out = ab.severity()
		}
		'combine_uninitialized' {
			if _ := quality.combine(quality.Quality{}, quality.valid()) {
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
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['int_output'] = json2.Any(int_out)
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

fn test_observations_quality_contract() ! {
	cases := [
		'valid-quality-nominal-and-flags',
		'unknown-and-bad-have-no-value',
		'inconsistent-valid-with-fault-reason-rejected',
		'unset-status-rejected',
		'unknown-flag-bits-rejected',
		'usability-policy-matrix-all-four-policies',
		'usability-policy-unset-fails-closed',
		'mark-stale-preserves-higher-severity-and-rejects-ok-reason',
		'combine-semilattice-identity-and-commutativity',
		'combine-uninitialized-fails-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'observations-quality'
		test:     'tools.drift.tests.observations_quality_drift_test#test_observations_quality_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_quality_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}

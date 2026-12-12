module main

import drift_v
import base.errors
import math
import observations.uncertainty
import x.json2

fn when_f64_unc(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	v := ctx.when_any(case_id, key)!
	return match v {
		f64 { v }
		i64 { f64(v) }
		int { f64(v) }
		else { error('when."${key}" is not a number') }
	}
}

fn run_uncertainty_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''

	match op {
		'interval_negative_scale' {
			lo := when_f64_unc(ctx, case_id, 'float_input')!
			hi := when_f64_unc(ctx, case_id, 'float_arg')!
			iv := uncertainty.new_interval(lo, hi)!
			scaled := iv.scale(-2.0)!
			float_out = scaled.lower()
			float_sec = scaled.upper()
			bool_out = iv.contains(iv.midpoint()) && scaled.contains(scaled.midpoint())
		}
		'interval_reversed' {
			if _ := uncertainty.new_interval(4.0, 1.0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'interval_nan' {
			if _ := uncertainty.new_interval(math.nan(), 1.0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'cov_asymmetric' {
			cfg := uncertainty.CovarianceConfig{}
			mut mat := [1.0, 0.5, 0.0, 1.0]
			defer {
				unsafe { mat.free() }
			}
			if mut c := uncertainty.new_covariance(2, mat, cfg) {
				c.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'cov_non_psd' {
			cfg := uncertainty.CovarianceConfig{}
			mut mat := [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
			defer {
				unsafe { mat.free() }
			}
			if mut c := uncertainty.new_covariance(3, mat, cfg) {
				c.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'cov_mahalanobis_2x2' {
			mut diag := [4.0, 9.0]
			defer {
				unsafe { diag.free() }
			}
			mut c := uncertainty.new_diagonal_covariance(diag)!
			defer {
				c.destroy()
			}
			mut r := [2.0, 3.0]
			defer {
				unsafe { r.free() }
			}
			float_out = c.mahalanobis_sq(r)!
		}
		'cov_singular_mahalanobis' {
			cfg := uncertainty.CovarianceConfig{}
			mut mat := [1.0, 1.0, 1.0, 1.0]
			defer {
				unsafe { mat.free() }
			}
			mut c := uncertainty.new_covariance(2, mat, cfg)!
			defer {
				c.destroy()
			}
			mut r := [1.0, 1.0]
			defer {
				unsafe { r.free() }
			}
			if _ := c.mahalanobis_sq(r) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'cov_propagate_linear' {
			cfg := uncertainty.CovarianceConfig{
				sym_tol: 1e-12
				psd_tol: 1e-12
			}
			mut diag := [2.0, 3.0]
			defer {
				unsafe { diag.free() }
			}
			mut c := uncertainty.new_diagonal_covariance(diag)!
			defer {
				c.destroy()
			}
			mut jac := [1.0, 2.0, 1.0, 1.0]
			defer {
				unsafe { jac.free() }
			}
			mut prop := c.propagate_linear(jac, 2, cfg)!
			defer {
				prop.destroy()
			}
			float_out = prop.at(0, 0)!
			float_sec = prop.at(1, 1)!
		}
		'kind_mismatch' {
			iv := uncertainty.new_interval(1.0, 2.0)!
			mut u := uncertainty.from_interval(iv)!
			defer {
				u.destroy()
			}
			if _ := u.std_dev() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'fuse_scalar_analytic_and_large' {
			fm, fs := uncertainty.fuse_scalar_gaussian(10.0, 2.0, 20.0, 4.0)!
			float_out = fm
			float_sec = fs
			fm_big, fs_big := uncertainty.fuse_scalar_gaussian(1.0, 1e200, 3.0, 1e200)!
			bool_out = math.is_finite(fm_big) && math.is_finite(fs_big)
				&& math.abs(fm_big - 2.0) < 1e-12 && fs_big <= 1e200
		}
		'fuse_cov_joseph_analytic' {
			cfg := uncertainty.CovarianceConfig{
				sym_tol: 1e-12
				psd_tol: 1e-12
			}
			mut ma := [1.0, 2.0]
			mut mb := [2.0, 2.0]
			defer {
				unsafe {
					ma.free()
					mb.free()
				}
			}
			mut ca := uncertainty.new_isotropic_covariance(2, 1.0)!
			defer {
				ca.destroy()
			}
			mut cb_diag := [4.0, 1.0]
			defer {
				unsafe { cb_diag.free() }
			}
			mut cb := uncertainty.new_diagonal_covariance(cb_diag)!
			defer {
				cb.destroy()
			}
			mut fm, mut fc := uncertainty.fuse_covariance_gaussian(ma, ca, mb, cb, cfg)!
			defer {
				unsafe { fm.free() }
				fc.destroy()
			}
			float_out = fm[0]
			float_sec = fc.at(0, 0)!
			m1 := fm[1]
			v1 := fc.at(1, 1)!
			text_out = 'm1=${m1:.6f}|v1=${v1:.6f}'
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

fn test_observations_uncertainty_contract() ! {
	cases := [
		'interval-bounds-midpoint-and-negative-scale-flip',
		'interval-reversed-bounds-rejected',
		'interval-nan-bound-rejected',
		'covariance-asymmetric-rejected',
		'covariance-non-psd-rejected',
		'covariance-mahalanobis-matches-analytic-2x2',
		'covariance-singular-mahalanobis-rejected',
		'covariance-linear-jacobian-propagation',
		'uncertainty-kind-mismatch-interval-vs-std-dev-rejected',
		'scalar-gaussian-fusion-analytic-and-large-scale',
		'covariance-gaussian-fusion-joseph-form-matches-analytic',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'observations-uncertainty'
		test:     'tools.drift.tests.observations_uncertainty_drift_test#test_observations_uncertainty_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_uncertainty_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}

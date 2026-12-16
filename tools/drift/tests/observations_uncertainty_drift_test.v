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

fn check_unc_split_bit_exact(means []f64, stds []f64, p_cnt int, ref_m f64, ref_s f64) !bool {
	n := means.len
	mut parts := []uncertainty.ScalarFusionPart{cap: p_cnt}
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
			parts << uncertainty.reduce_scalar_gaussian_partition(means[lo..hi], stds[lo..hi],
				lo)!
		}
	}
	pm, ps := uncertainty.finalize_scalar_gaussian_partitions(parts)!
	return math.f64_bits(pm) == math.f64_bits(ref_m)
		&& math.f64_bits(ps) == math.f64_bits(ref_s)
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
		'chol_rank1_update_downdate_analytic' {
			cfg := uncertainty.CovarianceConfig{
				sym_tol: 1e-12
				psd_tol: 1e-12
			}
			mut mat := [4.0, 2.0, 2.0, 5.0]
			mut v := [1.0, 1.0]
			mut r := [1.5, -2.25]
			defer {
				unsafe {
					mat.free()
					v.free()
					r.free()
				}
			}
			mut cov := uncertainty.new_covariance(2, mat, cfg)!
			defer {
				cov.destroy()
			}
			mut f0 := uncertainty.cholesky_from_covariance(cov)!
			defer {
				f0.destroy()
			}
			mut f_up := uncertainty.cholesky_rank1_update(f0, 1.0, v)!
			defer {
				f_up.destroy()
			}
			mut f_dn := uncertainty.cholesky_rank1_downdate(f0, 1.0, v)!
			defer {
				f_dn.destroy()
			}
			mut c_up := f_up.to_covariance(cfg)!
			defer {
				c_up.destroy()
			}
			mut c_dn := f_dn.to_covariance(cfg)!
			defer {
				c_dn.destroy()
			}
			float_out = c_up.at(0, 0)!
			float_sec = c_dn.at(1, 1)!
			// Verify immutability of cov and f0 + round-trip + Mahalanobis parity
			mut f_rt := uncertainty.cholesky_rank1_downdate(f_up, 1.0, v)!
			defer {
				f_rt.destroy()
			}
			bool_out = cov.at(0, 0)! == 4.0 && math.abs(f0.at(0, 0)! - 2.0) < 1e-14
				&& math.abs(f_rt.at(1, 1)! - 2.0) < 1e-13
			bool_sec = math.abs(f_up.mahalanobis_sq(r)! - c_up.mahalanobis_sq(r)!) < 1e-13
		}
		'chol_rank1_downdate_error_separation' {
			mut cov := uncertainty.new_isotropic_covariance(2, 1.0)!
			defer {
				cov.destroy()
			}
			mut f := uncertainty.cholesky_from_covariance(cov)!
			defer {
				f.destroy()
			}
			mut e0 := [1.0, 0.0]
			mut diag_v := [1.0, 1.0]
			mut huge_v := [1e200, 0.0]
			mut nan_v := [math.nan(), 0.0]
			defer {
				unsafe {
					e0.free()
					diag_v.free()
					huge_v.free()
					nan_v.free()
				}
			}
			if mut u := uncertainty.cholesky_rank1_downdate(f, 2.0, e0) {
				u.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut sing_c := 0
			if mut u := uncertainty.cholesky_rank1_downdate(f, 1.0, e0) {
				u.destroy()
			} else {
				sing_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut cancel_c := 0
			if mut u := uncertainty.cholesky_rank1_downdate(f, 0.5 - 1e-15, diag_v) {
				u.destroy()
			} else {
				cancel_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut ovf_c := 0
			if mut u := uncertainty.cholesky_rank1_downdate(f, 1e308, huge_v) {
				u.destroy()
			} else {
				ovf_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut nan_c := 0
			if mut u := uncertainty.cholesky_rank1_downdate(f, 1.0, nan_v) {
				u.destroy()
			} else {
				nan_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut f_ip := f.clone()
			defer {
				f_ip.destroy()
			}
			mut ip_err := 0
			if _ := f_ip.rank1_downdate_in_place(2.0, e0) {
			} else {
				ip_err = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut all_entries_unchanged := ip_err == uncertainty.err_not_psd
			for r_i := 0; r_i < 2; r_i++ {
				for c_i := 0; c_i < 2; c_i++ {
					if math.f64_bits(f_ip.at(r_i, c_i)!) != math.f64_bits(f.at(r_i, c_i)!) {
						all_entries_unchanged = false
					}
				}
			}
			bool_out = all_entries_unchanged
			text_out = 'sing=${sing_c}|cancel=${cancel_c}|ovf=${ovf_c}|nan=${nan_c}'
		}
		'fuse_scalar_batch_extreme_and_cancel' {
			// Adv CE1: (0,1) + (1e308,1e200) -> 1e-92
			mut ce1_m := [0.0, 1e308]
			mut ce1_s := [1.0, 1e200]
			// Adv CE2: (-1e308,1) + (+1e308,1) -> 0.0
			mut ce2_m := [-1e308, 1e308]
			mut ce2_s := [1.0, 1.0]
			// Catastrophic cancellation: 256 pairs of +/-1e15 + 0.25 -> exact 0.25
			mut cm := []f64{len: 512, cap: 512}
			mut cs := []f64{len: 512, cap: 512}
			defer {
				unsafe {
					ce1_m.free()
					ce1_s.free()
					ce2_m.free()
					ce2_s.free()
					cm.free()
					cs.free()
				}
			}
			for i := 0; i < 512; i++ {
				cm[i] = (if (i & 1) == 0 { 1e15 } else { -1e15 }) + 0.25
				cs[i] = 1.0 + f64((i / 2) % 7) * 0.1
			}
			m1, s1 := uncertainty.fuse_scalar_gaussian_batch(ce1_m, ce1_s)!
			m2, s2 := uncertainty.fuse_scalar_gaussian_batch(ce2_m, ce2_s)!
			mc_val, sc_val := uncertainty.fuse_scalar_gaussian_batch(cm, cs)!
			float_out = mc_val
			float_sec = m2
			bool_out = math.abs(m1 - 1e-92) / 1e-92 < 1e-14 && math.abs(s1 - 1.0) < 1e-15
			bool_secondary_val := math.abs(s2 - (1.0 / math.sqrt(2.0))) < 1e-14 && sc_val > 0.0
				&& math.is_finite(sc_val)
			bool_sec = bool_secondary_val
		}
		'fuse_scalar_batch_partition_bit_exact' {
			n := 200
			mut means := []f64{len: n, cap: n}
			mut stds := []f64{len: n, cap: n}
			defer {
				unsafe {
					means.free()
					stds.free()
				}
			}
			for i := 0; i < n; i++ {
				means[i] = (if (i & 1) == 0 { 1e14 } else { -1e14 }) + 0.375
				stds[i] = 0.5 + f64((i / 2) % 5) * 0.25
			}
			ref_m, ref_s := uncertainty.fuse_scalar_gaussian_batch(means, stds)!
			mut matched := 0
			splits := [1, 2, 4, 8]!
			for p_cnt in splits {
				if check_unc_split_bit_exact(means, stds, p_cnt, ref_m, ref_s)! {
					matched++
				}
			}
			float_out = ref_m
			bool_out = matched == 4
			text_out = 'matched=${matched}/4'
		}
		'fuse_scalar_batch_negative' {
			mut one := [1.0]
			mut z_s := [0.0]
			mut empty := []f64{}
			defer {
				unsafe {
					one.free()
					z_s.free()
					empty.free()
				}
			}
			if _, _ := uncertainty.fuse_scalar_gaussian_batch(one, z_s) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut p0 := uncertainty.reduce_scalar_gaussian_partition(one, one, 0)!
			defer {
				p0.destroy()
			}
			mut p2 := uncertainty.reduce_scalar_gaussian_partition(one, one, 2)!
			defer {
				p2.destroy()
			}
			mut gap_parts := [p0, p2]
			defer {
				unsafe { gap_parts.free() }
			}
			mut gap_c := 0
			if _, _ := uncertainty.finalize_scalar_gaussian_partitions(gap_parts) {
			} else {
				gap_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut emp_c := 0
			if _, _ := uncertainty.fuse_scalar_gaussian_batch(empty, empty) {
			} else {
				emp_c = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'gap=${gap_c}|empty=${emp_c}'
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
			obs_map.free()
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
		'cholesky-rank1-update-and-downdate-preserve-immutability-and-analytic-factor',
		'cholesky-rank1-downdate-rejects-non-psd-separately-from-singular-and-overflow',
		'scalar-gaussian-batch-extreme-dynamic-range-and-cancellation',
		'scalar-gaussian-batch-partition-bit-exact-invariance',
		'scalar-gaussian-batch-rejects-zero-variance-and-non-contiguous-partitions',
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

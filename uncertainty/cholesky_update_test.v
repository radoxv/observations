module uncertainty

import math
import base.errors

fn expect_chol_err(err IError, expected int) {
	c := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	assert c == expected
	assert cat == .invalid_input
}

fn test_cholesky_factor_uninitialized_and_singular_covariance() ! {
	mut uninit := CholeskyFactor{}
	assert !uninit.is_valid()
	assert uninit.dim() == 0
	if _ := uninit.at(0, 0) {
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}
	mut dst := [0.0]
	defer {
		unsafe { dst.free() }
	}
	if _ := uninit.copy_into(mut dst) {
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}
	if mut c := uninit.to_covariance(CovarianceConfig{}) {
		c.destroy()
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}
	if _ := uninit.mahalanobis_sq(dst) {
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}
	if _ := uninit.mahalanobis(dst) {
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}
	if mut u := cholesky_rank1_update(uninit, 1.0, dst) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}
	if mut u := cholesky_rank1_downdate(uninit, 1.0, dst) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}
	uninit.destroy()
	uninit.destroy()

	// Uninitialized Covariance -> err_uninitialized
	if mut f := cholesky_from_covariance(Covariance{}) {
		f.destroy()
		assert false
	} else {
		expect_chol_err(err, err_uninitialized)
	}

	// PSD singular Covariance -> err_singular_covariance
	sing_mat := [1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe { sing_mat.free() }
	}
	mut sing_cov := new_covariance(2, sing_mat, CovarianceConfig{})!
	defer {
		sing_cov.destroy()
	}
	if mut f := cholesky_from_covariance(sing_cov) {
		f.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}
}

fn test_cholesky_rank1_analytic_2x2_immutability_and_mahalanobis() ! {
	// P = [[4, 2], [2, 5]], L = [[2, 0], [1, 2]]
	mat := [4.0, 2.0, 2.0, 5.0]
	defer {
		unsafe { mat.free() }
	}
	mut cov := new_covariance(2, mat, CovarianceConfig{})!
	defer {
		cov.destroy()
	}
	mut f0 := cholesky_from_covariance(cov)!
	defer {
		f0.destroy()
	}
	assert f0.is_valid()
	assert f0.dim() == 2
	assert math.abs(f0.at(0, 0)! - 2.0) < 1e-14
	assert f0.at(0, 1)! == 0.0
	assert math.abs(f0.at(1, 0)! - 1.0) < 1e-14
	assert math.abs(f0.at(1, 1)! - 2.0) < 1e-14

	// Update with alpha = 1.0, v = [1.0, 1.0] -> P_up = [[5, 3], [3, 6]]
	v := [1.0, 1.0]
	defer {
		unsafe { v.free() }
	}
	mut f_up := cholesky_rank1_update(f0, 1.0, v)!
	defer {
		f_up.destroy()
	}
	// Verify f0 and cov were NOT mutated
	assert math.abs(f0.at(0, 0)! - 2.0) < 1e-14
	assert cov.at(0, 0)! == 4.0

	mut cov_up := f_up.to_covariance(CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	})!
	defer {
		cov_up.destroy()
	}
	assert math.abs(cov_up.at(0, 0)! - 5.0) < 1e-13
	assert math.abs(cov_up.at(0, 1)! - 3.0) < 1e-13
	assert math.abs(cov_up.at(1, 1)! - 6.0) < 1e-13

	// Downdate with alpha = 1.0, v = [1.0, 1.0] -> P_dn = [[3, 1], [1, 4]]
	mut f_dn := cholesky_rank1_downdate(f0, 1.0, v)!
	defer {
		f_dn.destroy()
	}
	assert f_dn.at(0, 1)! == 0.0
	mut cov_dn := f_dn.to_covariance(CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	})!
	defer {
		cov_dn.destroy()
	}
	assert math.abs(cov_dn.at(0, 0)! - 3.0) < 1e-13
	assert math.abs(cov_dn.at(0, 1)! - 1.0) < 1e-13
	assert math.abs(cov_dn.at(1, 1)! - 4.0) < 1e-13

	// Round-trip: downdate(f_up, 1.0, v) recovers f0
	mut f_rt := cholesky_rank1_downdate(f_up, 1.0, v)!
	defer {
		f_rt.destroy()
	}
	assert math.abs(f_rt.at(0, 0)! - 2.0) < 1e-13
	assert math.abs(f_rt.at(1, 0)! - 1.0) < 1e-13
	assert math.abs(f_rt.at(1, 1)! - 2.0) < 1e-13

	// O(d^2) Mahalanobis on CholeskyFactor matches O(d^3) Covariance.mahalanobis_sq
	r := [1.5, -2.25]
	defer {
		unsafe { r.free() }
	}
	d2_fac := f_up.mahalanobis_sq(r)!
	d2_cov := cov_up.mahalanobis_sq(r)!
	assert math.abs(d2_fac - d2_cov) < 1e-13
	assert math.abs(f_up.mahalanobis(r)! - cov_up.mahalanobis(r)!) < 1e-13
}

fn test_cholesky_rank1_error_separation_non_spd_vs_singular_vs_overflow_vs_nan() ! {
	mut cov := new_isotropic_covariance(2, 1.0)!
	defer {
		cov.destroy()
	}
	mut f := cholesky_from_covariance(cov)!
	defer {
		f.destroy()
	}

	e0 := [1.0, 0.0]
	bad_len := [1.0]
	nan_v := [math.nan(), 0.0]
	inf_v := [math.inf(1), 0.0]
	huge_v := [1e200, 0.0]
	diag_v := [1.0, 1.0]
	defer {
		unsafe {
			e0.free()
			bad_len.free()
			nan_v.free()
			inf_v.free()
			huge_v.free()
			diag_v.free()
		}
	}

	// 1. Negative alpha -> err_negative_uncertainty
	if mut u := cholesky_rank1_update(f, -0.5, e0) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_negative_uncertainty)
	}
	if mut u := cholesky_rank1_downdate(f, -0.5, e0) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_negative_uncertainty)
	}

	// 2. NaN / Inf inputs -> err_nan_or_inf
	if mut u := cholesky_rank1_update(f, math.nan(), e0) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_nan_or_inf)
	}
	if mut u := cholesky_rank1_downdate(f, 1.0, nan_v) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_nan_or_inf)
	}
	if mut u := cholesky_rank1_downdate(f, 1.0, inf_v) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_nan_or_inf)
	}

	// 3. Dimension mismatch -> err_dimension_mismatch
	if mut u := cholesky_rank1_update(f, 1.0, bad_len) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_dimension_mismatch)
	}

	// 4. Numerical overflow (sqrt(1e308) * 1e200 = +Inf) -> err_overflow (NOT err_not_psd!)
	if mut u := cholesky_rank1_update(f, 1e308, huge_v) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_overflow)
	}
	if mut u := cholesky_rank1_downdate(f, 1e308, huge_v) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_overflow)
	}

	// 5. Strictly non-PSD downdate (I_2 - 2 * e0 e0^T = diag(-1, 1)) -> err_not_psd
	if mut u := cholesky_rank1_downdate(f, 2.0, e0) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// 6. Exact PSD rank-deficient downdate (I_2 - 1 * e0 e0^T = diag(0, 1)) -> err_singular_covariance
	if mut u := cholesky_rank1_downdate(f, 1.0, e0) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}

	// 7. Near-singular cancellation below chol_cancel_eps (1e-13):
	// P = I_2, v = [1, 1], alpha = 0.5 - 1e-15 -> P_new has diag_rem / a_11 ~ 4e-15 <= chol_cancel_eps
	if mut u := cholesky_rank1_downdate(f, 0.5 - 1e-15, diag_v) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}

	// 8. Just above chol_cancel_eps (fallback succeeds cleanly!):
	// alpha = 0.5 - 1e-11 -> diag_rem / a_11 ~ 4e-11 >> chol_cancel_eps (1e-13)
	mut f_near := cholesky_rank1_downdate(f, 0.5 - 1e-11, diag_v)!
	defer {
		f_near.destroy()
	}
	assert f_near.is_valid()
	assert f_near.at(1, 1)! > 0.0

	// 9. Error-atomicity of in-place downdate on failure
	mut f_ip := f.clone()
	defer {
		f_ip.destroy()
	}
	if _ := f_ip.rank1_downdate_in_place(2.0, e0) {
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}
	assert f_ip.at(0, 0)! == 1.0
	assert f_ip.at(1, 0)! == 0.0
	assert f_ip.at(1, 1)! == 1.0

	// 10. alpha == 0.0 is identity
	mut f_id := cholesky_rank1_update(f, 0.0, e0)!
	defer {
		f_id.destroy()
	}
	assert f_id.at(0, 0)! == 1.0 && f_id.at(1, 1)! == 1.0
	mut f_id_dn := cholesky_rank1_downdate(f, 0.0, e0)!
	defer {
		f_id_dn.destroy()
	}
	assert f_id_dn.at(0, 0)! == 1.0 && f_id_dn.at(1, 1)! == 1.0

	// 11. Rank-1 update enforces chol_cancel_eps consistently with cholesky_from_covariance
	big_diag := [1e7, 1e7]
	defer {
		unsafe { big_diag.free() }
	}
	if mut u := cholesky_rank1_update(f, 1.0, big_diag) {
		u.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}
}

fn test_cholesky_rank1_adversarial_precision_regressions() ! {
	// B1: 4x4 ill-conditioned bidiagonal L (unit diagonal, subdiagonal b=1000090).
	// P = L * L^T has diag [1, b^2+1, b^2+1, b^2+1] and adjacent off-diagonals b.
	b := 1000090.0
	b2p1 := b * b + 1.0
	p4 := [
		1.0,
		b,
		0.0,
		0.0,
		b,
		b2p1,
		b,
		0.0,
		0.0,
		b,
		b2p1,
		b,
		0.0,
		0.0,
		b,
		b2p1,
	]
	v_pd := [0.625, 625056.25, 0.0, 0.0]
	v_npd := [0.3, 300027.0, 0.0, 0.0]
	defer {
		unsafe {
			p4.free()
			v_pd.free()
			v_npd.free()
		}
	}
	mut cov4 := new_covariance(4, p4, CovarianceConfig{})!
	defer {
		cov4.destroy()
	}
	mut l4 := cholesky_from_covariance(cov4)!
	defer {
		l4.destroy()
	}
	// B1a: exact ||p||^2 = 1.1 * 0.625^2 = 0.4296875 -> strictly PD, must succeed!
	mut l4_pd := cholesky_rank1_downdate(l4, 1.1, v_pd)!
	defer {
		l4_pd.destroy()
	}
	assert math.abs(l4_pd.at(0, 0)! * l4_pd.at(0, 0)! - 0.5703125) < 1e-14
	assert math.abs(l4_pd.at(3, 3)! - 1.0) < 1e-12

	// B1b: exact binary64 0.3 produces |p[3]| ~= 11.105 -> strictly non-PSD, must fail closed!
	if mut bad := cholesky_rank1_downdate(l4, 1.0, v_npd) {
		bad.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// B2: 1x1 exact negative variance -1.286e-17 that naive rounded triple-product sees as +1.11e-16
	mut cov1 := new_isotropic_covariance(1, 1.0)!
	defer {
		cov1.destroy()
	}
	mut l1 := cholesky_from_covariance(cov1)!
	defer {
		l1.destroy()
	}
	v_b2 := [0.0019]
	defer {
		unsafe { v_b2.free() }
	}
	if mut bad := cholesky_rank1_downdate(l1, 277008.3102493075, v_b2) {
		bad.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}
	// Positive twin slightly below 1/0.0019^2 (rho_sq ~= 1e-10 > chol_cancel_eps) succeeds
	mut ok_b2 := cholesky_rank1_downdate(l1, 277008.3102, v_b2)!
	defer {
		ok_b2.destroy()
	}
	assert ok_b2.at(0, 0)! > 0.0

	// M1: subnormal downdate vector v=[1e-310] must succeed (no 1.0/max_p overflow)
	v_sub := [1e-310]
	defer {
		unsafe { v_sub.free() }
	}
	mut l_sub := cholesky_rank1_downdate(l1, 1.0, v_sub)!
	defer {
		l_sub.destroy()
	}
	assert l_sub.at(0, 0)! == 1.0

	// M2: near-boundary alpha = 0.999999999 must achieve < 1e-13 relative variance residual
	v_one := [1.0]
	defer {
		unsafe { v_one.free() }
	}
	mut l_m2 := cholesky_rank1_downdate(l1, 0.999999999, v_one)!
	defer {
		l_m2.destroy()
	}
	got_var := l_m2.at(0, 0)! * l_m2.at(0, 0)!
	exp_var := 1.0 - 0.999999999
	assert math.abs(got_var - exp_var) / exp_var < 1e-13

	// M3: small-scale negative variance (1e-300 - 1.001 * 1e-300 = -1e-303) -> err_not_psd
	mut cov_tiny := new_isotropic_covariance(1, 1e-300)!
	defer {
		cov_tiny.destroy()
	}
	mut l_tiny := cholesky_from_covariance(cov_tiny)!
	defer {
		l_tiny.destroy()
	}
	v_tiny := [1e-150]
	defer {
		unsafe { v_tiny.free() }
	}
	if mut bad := cholesky_rank1_downdate(l_tiny, 1.001, v_tiny) {
		bad.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}
}

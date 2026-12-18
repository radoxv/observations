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

fn test_hardening_cholesky_forward_solve_underflow_scaled_givens_and_neg_rho() ! {
	// Adv #1: 59-dim bidiagonal L where L[0,0] = 2^500, L[i,i] = 1, L[i,i-1] = 960.
	// v = [2^-576, 0, ..., 0], alpha = 2^1022 -> q[0] = 2^-1076 underflows f64 to 0,
	// yet q[i] = (-960)^i * 2^-1076 grows so alpha * ||q||^2 ~= 601961 > 1 (indefinite!).
	d := 59
	l00 := math.ldexp(1.0, 500)
	b := 960.0
	mut p_mat := []f64{len: d * d, cap: d * d}
	defer {
		unsafe { p_mat.free() }
	}
	p_mat[0] = l00 * l00
	p_mat[1] = l00 * b
	p_mat[d] = l00 * b
	for i := 1; i < d; i++ {
		p_mat[i * d + i] = b * b + 1.0
		if i + 1 < d {
			p_mat[i * d + (i + 1)] = b
			p_mat[(i + 1) * d + i] = b
		}
	}
	mut cov59 := new_covariance(d, p_mat, CovarianceConfig{})!
	defer {
		cov59.destroy()
	}
	mut l59 := cholesky_from_covariance(cov59)!
	defer {
		l59.destroy()
	}
	mut v59 := []f64{len: d, cap: d}
	defer {
		unsafe { v59.free() }
	}
	v59[0] = math.ldexp(1.0, -576)

	// Indefinite downdate MUST fail closed with err_not_psd (not silently return unchanged L!)
	if mut bad_dn := cholesky_rank1_downdate(l59, math.ldexp(1.0, 1022), v59) {
		bad_dn.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}
	// Mahalanobis on BOTH CholeskyFactor and Covariance must not underflow to 0.0
	d2_fac := l59.mahalanobis_sq(v59)!
	d2_cov := cov59.mahalanobis_sq(v59)!
	exp_d2 := 1.3394078346476803e-302
	assert math.abs(d2_fac - exp_d2) / exp_d2 < 1e-12
	assert math.abs(d2_cov - exp_d2) / exp_d2 < 1e-12
	d_fac := l59.mahalanobis(v59)!
	d_cov := cov59.mahalanobis(v59)!
	assert math.abs(d_fac - math.sqrt(exp_d2)) / math.sqrt(exp_d2) < 1e-12
	assert math.abs(d_cov - math.sqrt(exp_d2)) / math.sqrt(exp_d2) < 1e-12

	// Adv #11: L = diag(2^500, 2^500), v = [2^-600, 2^499], alpha = 1.0 -> off-diagonal +/-2^-601
	mut cov_sc := new_isotropic_covariance(2, math.ldexp(1.0, 1000))!
	defer {
		cov_sc.destroy()
	}
	mut l_sc := cholesky_from_covariance(cov_sc)!
	defer {
		l_sc.destroy()
	}
	v_sc := [math.ldexp(1.0, -600), math.ldexp(1.0, 499)]
	defer {
		unsafe { v_sc.free() }
	}
	mut l_sc_up := cholesky_rank1_update(l_sc, 1.0, v_sc)!
	defer {
		l_sc_up.destroy()
	}
	exp_off := math.ldexp(1.0, -601)
	assert math.abs(l_sc_up.at(1, 0)! - exp_off) / exp_off < 1e-12

	mut l_sc_dn := cholesky_rank1_downdate(l_sc, 1.0, v_sc)!
	defer {
		l_sc_dn.destroy()
	}
	assert math.abs(l_sc_dn.at(1, 0)! - (-exp_off)) / exp_off < 1e-12

	// Adv #12: L = I_2, alpha = 1, v = [1, 2^-45] -> exact rho_sq = -2^-90 < 0 -> err_not_psd
	mut cov_i2 := new_isotropic_covariance(2, 1.0)!
	defer {
		cov_i2.destroy()
	}
	mut l_i2 := cholesky_from_covariance(cov_i2)!
	defer {
		l_i2.destroy()
	}
	v_neg := [1.0, math.ldexp(1.0, -45)]
	defer {
		unsafe { v_neg.free() }
	}
	if mut bad_rho := cholesky_rank1_downdate(l_i2, 1.0, v_neg) {
		bad_rho.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Adv-R2 #9: L = I_2, alpha = 1, v = [1, 2^-48] -> exact rho = -2^-96 -> err_not_psd
	v_neg48 := [1.0, math.ldexp(1.0, -48)]
	defer {
		unsafe { v_neg48.free() }
	}
	if mut bad_rho48 := cholesky_rank1_downdate(l_i2, 1.0, v_neg48) {
		bad_rho48.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Adv-R2 #4: L = I_2, alpha = 2^-200, v = [2^-1000, 2^600] -> off-diagonal ~= 2^-600
	v_r2_up := [math.ldexp(1.0, -1000), math.ldexp(1.0, 600)]
	defer {
		unsafe { v_r2_up.free() }
	}
	mut l_r2_up := cholesky_rank1_update(l_i2, math.ldexp(1.0, -200), v_r2_up)!
	defer {
		l_r2_up.destroy()
	}
	exp_r2_off := math.ldexp(1.0, -600)
	assert math.abs(l_r2_up.at(1, 0)! - exp_r2_off) / exp_r2_off < 1e-12

	// Adv-R2 #1: 15x15 L with L[2,0]=1, L[2,1]=-1, L[i,i-1]=1024 for i=3..14,
	// v=[0.5, 0.5, 2^-120, 0, ...] -> exact q[14]=1, ||q||^2 ~= 1.500000953675226 > 1.
	n15 := 15
	mut l15_raw := []f64{len: n15 * n15, cap: n15 * n15}
	defer {
		unsafe { l15_raw.free() }
	}
	for i := 0; i < n15; i++ {
		l15_raw[i * n15 + i] = 1.0
	}
	l15_raw[2 * n15 + 0] = 1.0
	l15_raw[2 * n15 + 1] = -1.0
	for i := 3; i < n15; i++ {
		l15_raw[i * n15 + (i - 1)] = 1024.0
	}
	mut p15 := []f64{len: n15 * n15, cap: n15 * n15}
	defer {
		unsafe { p15.free() }
	}
	for i := 0; i < n15; i++ {
		for j := 0; j < n15; j++ {
			mut s := 0.0
			for k := 0; k < n15; k++ {
				s += l15_raw[i * n15 + k] * l15_raw[j * n15 + k]
			}
			p15[i * n15 + j] = s
		}
	}
	mut cov15 := new_covariance(n15, p15, CovarianceConfig{})!
	defer {
		cov15.destroy()
	}
	mut l15 := cholesky_from_covariance(cov15)!
	defer {
		l15.destroy()
	}
	mut v15 := []f64{len: n15, cap: n15}
	defer {
		unsafe { v15.free() }
	}
	v15[0] = 0.5
	v15[1] = 0.5
	v15[2] = math.ldexp(1.0, -120)
	if mut bad15 := cholesky_rank1_downdate(l15, 1.0, v15) {
		bad15.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}
	d2_15_fac := l15.mahalanobis_sq(v15)!
	d2_15_cov := cov15.mahalanobis_sq(v15)!
	assert math.abs(d2_15_fac - 1.500000953675226) < 1e-12
	assert math.abs(d2_15_cov - 1.500000953675226) < 1e-12

	// Adv-R4 #5: L = I_2, alpha = 1, v = [1, 2^-54] -> exact rho = -2^-108 -> err_not_psd
	v_neg54 := [1.0, math.ldexp(1.0, -54)]
	defer {
		unsafe { v_neg54.free() }
	}
	if mut bad_rho54 := cholesky_rank1_downdate(l_i2, 1.0, v_neg54) {
		bad_rho54.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Adv-R4 #4: intermediate Givens underflow with diag(L)=[2^500, 2^-500, 1], L[1,0]=2^-500,
	// v=[2^-100, 0, 2^500], alpha=1 -> L'[2,1] ~= -2^-100
	l3_a4 := [math.ldexp(1.0, 500), 0.0, 0.0, math.ldexp(1.0, -500), math.ldexp(1.0, -500), 0.0,
		0.0, 0.0, 1.0]
	mut p3_a4 := []f64{len: 9, cap: 9}
	defer {
		unsafe {
			l3_a4.free()
			p3_a4.free()
		}
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			mut s := 0.0
			for k := 0; k < 3; k++ {
				s += l3_a4[i * 3 + k] * l3_a4[j * 3 + k]
			}
			p3_a4[i * 3 + j] = s
		}
	}
	mut cov3_a4 := new_covariance(3, p3_a4, CovarianceConfig{})!
	defer {
		cov3_a4.destroy()
	}
	mut l3_fac := cholesky_from_covariance(cov3_a4)!
	defer {
		l3_fac.destroy()
	}
	v3_a4 := [math.ldexp(1.0, -100), 0.0, math.ldexp(1.0, 500)]
	defer {
		unsafe { v3_a4.free() }
	}
	mut l3_up := cholesky_rank1_update(l3_fac, 1.0, v3_a4)!
	defer {
		l3_up.destroy()
	}
	exp_l21 := -math.ldexp(1.0, -100)
	assert math.abs(l3_up.at(2, 1)! - exp_l21) / math.abs(exp_l21) < 1e-12

	// Adv-R4 #2: 8x8 unit-diagonal bidiagonal L with subdiag [-1, -M, ..., -M], M=2^20,
	// v=[0.5, 2^-120, -M/2, 0, ...], alpha=1 -> exact ||q||^2 ~= 1.50000000000091 > 1 -> err_not_psd
	m20 := math.ldexp(1.0, 20)
	n8 := 8
	mut l8_raw := []f64{len: n8 * n8, cap: n8 * n8}
	mut p8 := []f64{len: n8 * n8, cap: n8 * n8}
	defer {
		unsafe {
			l8_raw.free()
			p8.free()
		}
	}
	for i := 0; i < n8; i++ {
		l8_raw[i * n8 + i] = 1.0
	}
	l8_raw[1 * n8 + 0] = -1.0
	for i := 2; i < n8; i++ {
		l8_raw[i * n8 + (i - 1)] = -m20
	}
	for i := 0; i < n8; i++ {
		for j := 0; j < n8; j++ {
			mut s := 0.0
			for k := 0; k < n8; k++ {
				s += l8_raw[i * n8 + k] * l8_raw[j * n8 + k]
			}
			p8[i * n8 + j] = s
		}
	}
	mut cov8 := new_covariance(n8, p8, CovarianceConfig{})!
	defer {
		cov8.destroy()
	}
	mut l8 := cholesky_from_covariance(cov8)!
	defer {
		l8.destroy()
	}
	mut v8 := []f64{len: n8, cap: n8}
	defer {
		unsafe { v8.free() }
	}
	v8[0] = 0.5
	v8[1] = math.ldexp(1.0, -120)
	v8[2] = -m20 * 0.5
	if mut bad8 := cholesky_rank1_downdate(l8, 1.0, v8) {
		bad8.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}
	d2_8_fac := l8.mahalanobis_sq(v8)!
	d2_8_cov := cov8.mahalanobis_sq(v8)!
	assert math.abs(d2_8_fac - 1.5000000000009095) < 1e-11
	assert math.abs(d2_8_cov - 1.5000000000009095) < 1e-11

	// Adv-R5 #4: R4 #4 fixture with v0 = 2^-600 (s = wk/r rounds to 0) -> L'[2,1] ~= -2^-600
	v3_a54 := [math.ldexp(1.0, -600), 0.0, math.ldexp(1.0, 500)]
	defer {
		unsafe { v3_a54.free() }
	}
	mut l3_up54 := cholesky_rank1_update(l3_fac, 1.0, v3_a54)!
	defer {
		l3_up54.destroy()
	}
	exp_l21_54 := -math.ldexp(1.0, -600)
	assert math.abs(l3_up54.at(2, 1)! - exp_l21_54) / math.abs(exp_l21_54) < 1e-12

	// Adv-R5 #5 & Rev-R5 LOW: non-unit subdiagonal exact tiny negative rho -> err_not_psd
	mut l_sub41 := [1.0, 0.0, math.ldexp(1.0, -41), 1.0]
	mut p_sub41 := [1.0, math.ldexp(1.0, -41), math.ldexp(1.0, -41), 1.0 + math.ldexp(1.0, -82)]
	defer {
		unsafe {
			l_sub41.free()
			p_sub41.free()
		}
	}
	mut c_sub41 := new_covariance(2, p_sub41, CovarianceConfig{})!
	defer {
		c_sub41.destroy()
	}
	mut f_sub41 := cholesky_from_covariance(c_sub41)!
	defer {
		f_sub41.destroy()
	}
	v_sub41 := [math.ldexp(1.0, -40), 1.0]
	defer {
		unsafe { v_sub41.free() }
	}
	if mut bad41 := cholesky_rank1_downdate(f_sub41, 1.0, v_sub41) {
		bad41.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Adv-R5 #1: 9x9 non-dyadic L00=3, L20=3, L21=1, subsequent subdiag -2^20, v=[1, 2^-108, 1, 0, ...]
	// Exact q8 = -4096, ||q||^2 ~= 16777216.111 >> 1 -> MUST return err_not_psd!
	n9 := 9
	mut l9_raw := []f64{len: n9 * n9, cap: n9 * n9}
	mut p9 := []f64{len: n9 * n9, cap: n9 * n9}
	defer {
		unsafe {
			l9_raw.free()
			p9.free()
		}
	}
	for i := 0; i < n9; i++ {
		l9_raw[i * n9 + i] = 1.0
	}
	l9_raw[0] = 3.0
	l9_raw[2 * n9 + 0] = 3.0
	l9_raw[2 * n9 + 1] = 1.0
	for i := 3; i < n9; i++ {
		l9_raw[i * n9 + (i - 1)] = -m20
	}
	for i := 0; i < n9; i++ {
		for j := 0; j < n9; j++ {
			mut s := 0.0
			for k := 0; k < n9; k++ {
				s += l9_raw[i * n9 + k] * l9_raw[j * n9 + k]
			}
			p9[i * n9 + j] = s
		}
	}
	mut cov9 := new_covariance(n9, p9, CovarianceConfig{})!
	defer {
		cov9.destroy()
	}
	mut l9 := cholesky_from_covariance(cov9)!
	defer {
		l9.destroy()
	}
	mut v9 := []f64{len: n9, cap: n9}
	defer {
		unsafe { v9.free() }
	}
	v9[0] = 1.0
	v9[1] = math.ldexp(1.0, -108)
	v9[2] = 1.0
	if mut bad9 := cholesky_rank1_downdate(l9, 1.0, v9) {
		bad9.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Adv-R5 #2: 64x64 unit-diagonal L with 17-term cancellation (> 16-term q_pool cap)
	// Exact ||q||^2 ~= 16.125 > 1 -> MUST return err_not_psd!
	n64 := 64
	mut l64_raw := []f64{len: n64 * n64, cap: n64 * n64}
	mut p64 := []f64{len: n64 * n64, cap: n64 * n64}
	defer {
		unsafe {
			l64_raw.free()
			p64.free()
		}
	}
	for i := 0; i < n64; i++ {
		l64_raw[i * n64 + i] = 1.0
	}
	for j := 0; j <= 16; j++ {
		l64_raw[17 * n64 + j] = -1.0
	}
	for j := 0; j <= 15; j++ {
		l64_raw[18 * n64 + j] = 1.0
	}
	l64_raw[18 * n64 + 17] = -1.0
	for i := 19; i < n64; i++ {
		l64_raw[i * n64 + (i - 1)] = -m20
	}
	for i := 0; i < n64; i++ {
		for j := 0; j < n64; j++ {
			mut s := 0.0
			for k := 0; k < n64; k++ {
				s += l64_raw[i * n64 + k] * l64_raw[j * n64 + k]
			}
			p64[i * n64 + j] = s
		}
	}
	mut cov64_a2 := new_covariance(n64, p64, CovarianceConfig{})!
	defer {
		cov64_a2.destroy()
	}
	mut l64_a2 := cholesky_from_covariance(cov64_a2)!
	defer {
		l64_a2.destroy()
	}
	mut v64_a2 := []f64{len: n64, cap: n64}
	defer {
		unsafe { v64_a2.free() }
	}
	for j := 0; j <= 16; j++ {
		v64_a2[j] = math.ldexp(1.0, -2 - 56 * j)
	}
	if mut bad64 := cholesky_rank1_downdate(l64_a2, 1.0, v64_a2) {
		bad64.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Rev-R5 HIGH (1): 12x12 indefinite downdate (d=7, mult=250 near-boundary) -> MUST reject err_not_psd
	n12 := 12
	mut l12_raw := []f64{len: n12 * n12, cap: n12 * n12}
	mut p12 := []f64{len: n12 * n12, cap: n12 * n12}
	defer {
		unsafe {
			l12_raw.free()
			p12.free()
		}
	}
	for i := 0; i < n12; i++ {
		l12_raw[i * n12 + i] = 1.0
		if i > 0 {
			l12_raw[i * n12 + (i - 1)] = 7.0
		}
	}
	for i := 0; i < n12; i++ {
		for j := 0; j < n12; j++ {
			mut s := 0.0
			for k := 0; k < n12; k++ {
				s += l12_raw[i * n12 + k] * l12_raw[j * n12 + k]
			}
			p12[i * n12 + j] = s
		}
	}
	mut cov12 := new_covariance(n12, p12, CovarianceConfig{})!
	defer {
		cov12.destroy()
	}
	mut l12 := cholesky_from_covariance(cov12)!
	defer {
		l12.destroy()
	}
	// Construct v = L * q_exact with ||q_exact||^2 > 1 slightly so downdate is strictly indefinite
	mut q12_exact := []f64{len: n12, cap: n12}
	mut v12 := []f64{len: n12, cap: n12}
	defer {
		unsafe {
			q12_exact.free()
			v12.free()
		}
	}
	q12_exact[0] = 1.0 / math.ldexp(1.0, 32)
	for i := 1; i < n12; i++ {
		q12_exact[i] = -7.0 * q12_exact[i - 1]
	}
	// Rescale q12_exact so ||q12_exact||^2 = 1.0 + 2^-45 (strictly indefinite, within fast f64 error)
	mut nsq12 := 0.0
	for i := 0; i < n12; i++ {
		nsq12 += q12_exact[i] * q12_exact[i]
	}
	sc12 := math.sqrt((1.0 + math.ldexp(1.0, -45)) / nsq12)
	for i := 0; i < n12; i++ {
		q12_exact[i] *= sc12
	}
	for i := 0; i < n12; i++ {
		mut s := 0.0
		for j := 0; j <= i; j++ {
			s += l12_raw[i * n12 + j] * q12_exact[j]
		}
		v12[i] = s
	}
	if mut bad12 := cholesky_rank1_downdate(l12, 1.0, v12) {
		bad12.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Rev-R5 HIGH (2): valid 56x56 coupled bidiagonal downdate (L[i,i]=1, L[i,i-1]=0.5, rho^2 ~= 0.5) -> MUST succeed
	n56 := 56
	mut l56_raw := []f64{len: n56 * n56, cap: n56 * n56}
	mut p56 := []f64{len: n56 * n56, cap: n56 * n56}
	mut v56 := []f64{len: n56, cap: n56}
	defer {
		unsafe {
			l56_raw.free()
			p56.free()
			v56.free()
		}
	}
	for i := 0; i < n56; i++ {
		l56_raw[i * n56 + i] = 1.0
		if i > 0 {
			l56_raw[i * n56 + (i - 1)] = 0.5
		}
	}
	for i := 0; i < n56; i++ {
		for j := 0; j < n56; j++ {
			mut s := 0.0
			for k := 0; k < n56; k++ {
				s += l56_raw[i * n56 + k] * l56_raw[j * n56 + k]
			}
			p56[i * n56 + j] = s
		}
	}
	v56[0] = math.sqrt(0.5)
	mut cov56 := new_covariance(n56, p56, CovarianceConfig{})!
	defer {
		cov56.destroy()
	}
	mut l56 := cholesky_from_covariance(cov56)!
	defer {
		l56.destroy()
	}
	mut l56_down := cholesky_rank1_downdate(l56, 1.0, v56)!
	defer {
		l56_down.destroy()
	}
	assert l56_down.at(0, 0)! > 0.0
	assert l56_down.at(n56 - 1, n56 - 1)! > 0.0

	// Adv-R6 BLOCKER: 64x64 diag 1, first subdiag 2^-60, remaining subdiags 2^-200,
	// downdate alpha=0.25, v=[1, 1, 0, ...] -> rho_buf needs >160 irreducible terms;
	// must escalate cleanly to exact solve without buffer overflow and succeed (rho^2 ~= 0.5).
	mut p64_b := []f64{len: 64 * 64, cap: 64 * 64}
	mut v64_b := []f64{len: 64, cap: 64}
	defer {
		unsafe {
			p64_b.free()
			v64_b.free()
		}
	}
	s60 := math.ldexp(1.0, -60)
	s200 := math.ldexp(1.0, -200)
	for i := 0; i < 64; i++ {
		p64_b[i * 64 + i] = 1.0
		if i == 1 {
			p64_b[i * 64 + (i - 1)] = s60
			p64_b[(i - 1) * 64 + i] = s60
		} else if i > 1 {
			p64_b[i * 64 + (i - 1)] = s200
			p64_b[(i - 1) * 64 + i] = s200
		}
	}
	v64_b[0] = 1.0
	v64_b[1] = 1.0
	mut cov64_b := new_covariance(64, p64_b, CovarianceConfig{})!
	defer {
		cov64_b.destroy()
	}
	mut l64_b := cholesky_from_covariance(cov64_b)!
	defer {
		l64_b.destroy()
	}
	mut l64_b_down := cholesky_rank1_downdate(l64_b, 0.25, v64_b)!
	defer {
		l64_b_down.destroy()
	}
	assert l64_b_down.at(0, 0)! > 0.0

	// Adv-R6 HIGH #1: n=12 bidiagonal L with diag [3,1,...], subdiag 254, A=L*L^T,
	// residual [1, 85, ...] -> exact q=[1/3, ..., 1/3], ||q||^2 = 4/3 (binary64 gave 1.12e20).
	mut l12_m := []f64{len: 12 * 12, cap: 12 * 12}
	mut p12_m := []f64{len: 12 * 12, cap: 12 * 12}
	mut r12_m := []f64{len: 12, cap: 12}
	defer {
		unsafe {
			l12_m.free()
			p12_m.free()
			r12_m.free()
		}
	}
	for i := 0; i < 12; i++ {
		l12_m[i * 12 + i] = if i == 0 { 3.0 } else { 1.0 }
		if i > 0 {
			l12_m[i * 12 + (i - 1)] = 254.0
		}
		r12_m[i] = if i == 0 { 1.0 } else { 85.0 }
	}
	for i := 0; i < 12; i++ {
		for j := 0; j < 12; j++ {
			mut s := 0.0
			for k := 0; k < 12; k++ {
				s += l12_m[i * 12 + k] * l12_m[j * 12 + k]
			}
			p12_m[i * 12 + j] = s
		}
	}
	mut cov12_m := new_covariance(12, p12_m, CovarianceConfig{})!
	defer {
		cov12_m.destroy()
	}
	mut fac12_m := cholesky_from_covariance(cov12_m)!
	defer {
		fac12_m.destroy()
	}
	d2_fac12 := fac12_m.mahalanobis_sq(r12_m)!
	d2_cov12 := cov12_m.mahalanobis_sq(r12_m)!
	exp_43 := 4.0 / 3.0
	assert math.abs(d2_fac12 - exp_43) < 1e-12
	assert math.abs(d2_cov12 - exp_43) < 1e-12

	// Adv-R6 MEDIUM #1: z=2^-600, L=diag(3,3,3,1) + L[3,0]=3z/2, v=[z,2z,2z,1], alpha=1.
	// Exact rho^2 = -2^-2402 < 0 -> MUST reject with err_not_psd (200307), not err_singular_covariance.
	z600 := math.ldexp(1.0, -600)
	mut p4_m1 := [
		9.0,
		0.0,
		0.0,
		4.5 * z600,
		0.0,
		9.0,
		0.0,
		0.0,
		0.0,
		0.0,
		9.0,
		0.0,
		4.5 * z600,
		0.0,
		0.0,
		1.0,
	]
	v4_m1 := [z600, 2.0 * z600, 2.0 * z600, 1.0]
	defer {
		unsafe {
			p4_m1.free()
			v4_m1.free()
		}
	}
	mut cov4_m1 := new_covariance(4, p4_m1, CovarianceConfig{})!
	defer {
		cov4_m1.destroy()
	}
	mut fac4_m1 := cholesky_from_covariance(cov4_m1)!
	defer {
		fac4_m1.destroy()
	}
	if mut bad4_m1 := cholesky_rank1_downdate(fac4_m1, 1.0, v4_m1) {
		bad4_m1.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Adv-R6 MEDIUM #2: L=I_2, alpha=1, v=[0.9999999999999499, 1.19212759881906e-8]
	// Exact rho^2 > chol_cancel_eps by ~2.065e-32 -> CholDD comparison accepts cleanly.
	p2_i := [1.0, 0.0, 0.0, 1.0]
	v2_m2 := [0.9999999999999499, 1.19212759881906e-8]
	defer {
		unsafe {
			p2_i.free()
			v2_m2.free()
		}
	}
	mut cov2_m2 := new_covariance(2, p2_i, CovarianceConfig{})!
	defer {
		cov2_m2.destroy()
	}
	mut fac2_m2 := cholesky_from_covariance(cov2_m2)!
	defer {
		fac2_m2.destroy()
	}
	mut fac2_m2_down := cholesky_rank1_downdate(fac2_m2, 1.0, v2_m2)!
	defer {
		fac2_m2_down.destroy()
	}
	assert fac2_m2_down.at(0, 0)! > 0.0

	// Adv-R6 LOW #2: L=[[12,0],[1,1]], alpha=1, v=[1, -11.999999999999998]
	// Exact L'[1,0] ~= 1.475184061194667e-16 (binary64 rounded to 0.0).
	p2_l2 := [144.0, 12.0, 12.0, 2.0]
	v2_l2 := [1.0, -11.999999999999998]
	defer {
		unsafe {
			p2_l2.free()
			v2_l2.free()
		}
	}
	mut cov2_l2 := new_covariance(2, p2_l2, CovarianceConfig{})!
	defer {
		cov2_l2.destroy()
	}
	mut fac2_l2 := cholesky_from_covariance(cov2_l2)!
	defer {
		fac2_l2.destroy()
	}
	mut fac2_l2_up := cholesky_rank1_update(fac2_l2, 1.0, v2_l2)!
	defer {
		fac2_l2_up.destroy()
	}
	exp_l10 := 1.475184061194667e-16
	assert math.abs(fac2_l2_up.at(1, 0)! - exp_l10) / exp_l10 < 1e-12
}

fn check_singular_ghost_cov(c_ghost Covariance) ! {
	r_ghost := [1.0, 1.0, 1.0]
	defer {
		unsafe { r_ghost.free() }
	}
	ghost_pd := c_ghost.is_positive_definite(0.0)!
	assert !ghost_pd
	if mut bad_fac := cholesky_from_covariance(c_ghost) {
		bad_fac.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}
	if _ := c_ghost.mahalanobis_sq(r_ghost) {
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}
}

fn test_hardening_round7_singular_ghost_pivot_strict_pd() ! {
	// Adv-R6 HIGH #3: singular rank-2 3x3 [[2,256,0],[256,32770,256],[0,256,32768]]
	// (nullvector [16384,-128,1]) manufactures ghost binary64 Cholesky pivot ~1.19e-7.
	// Must be accepted as PSD, but rejected as NOT strictly PD by is_positive_definite,
	// cholesky_from_covariance, and mahalanobis_sq.
	sing_ghost := [2.0, 256.0, 0.0, 256.0, 32770.0, 256.0, 0.0, 256.0, 32768.0]
	defer {
		unsafe { sing_ghost.free() }
	}
	mut c_ghost := new_covariance(3, sing_ghost, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		c_ghost.destroy()
	}
	check_singular_ghost_cov(c_ghost)!
}

fn test_polish_downdate_exact_rho_vs_cancel_eps() ! {
	// Adv-R7 MEDIUM #4: L = diag(3,1,1,1), alpha = 1,
	// v = [1, 0.9428090415820103, 9.233868111523549e-9, 1.6261209585358824e-16].
	// Exact rho^2 - chol_cancel_eps ~= +2.1487e-48 > 0 (rounds to chol_cancel_eps in 106-bit DD),
	// so exact PsdBigInt comparison inside cholesky_solve_exact_bi MUST accept.
	p4 := [
		9.0,
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
	]
	v4 := [1.0, 0.9428090415820103, 9.233868111523549e-9, 1.6261209585358824e-16]
	defer {
		unsafe {
			p4.free()
			v4.free()
		}
	}
	mut cov4 := new_covariance(4, p4, CovarianceConfig{})!
	defer {
		cov4.destroy()
	}
	mut fac4 := cholesky_from_covariance(cov4)!
	defer {
		fac4.destroy()
	}
	mut fac4_down := cholesky_rank1_downdate(fac4, 1.0, v4)!
	defer {
		fac4_down.destroy()
	}
	for i := 0; i < 4; i++ {
		assert fac4_down.at(i, i)! > 0.0
	}
	// Negative twin: bumping v[3] by 1 ULP drops rho^2 strictly below chol_cancel_eps (still > 0),
	// which MUST be rejected with err_singular_covariance (200308).
	v4_below := [1.0, 0.9428090415820103, 9.233868111523549e-9, math.nextafter(1.6261209585358824e-16,
		1.0)]
	defer {
		unsafe { v4_below.free() }
	}
	if mut bad_below := cholesky_rank1_downdate(fac4, 1.0, v4_below) {
		bad_below.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}
}

fn test_polish_downdate_fast_new_lik_cancellation() ! {
	// Adv-R7 LOW #6: fast downdate cancellation on new_lik:
	// L = [[1, 0], [0.0625, 1]], alpha = 1, v = [0.1875, 0.33333333333333326]
	// must preserve L'[1, 0] == 1.4128359881477375e-17 (not cancel to 0.0).
	p2 := [1.0, 0.0625, 0.0625, 1.0 + 0.0625 * 0.0625]
	v2 := [0.1875, 0.33333333333333326]
	defer {
		unsafe {
			p2.free()
			v2.free()
		}
	}
	mut cov2 := new_covariance(2, p2, CovarianceConfig{})!
	defer {
		cov2.destroy()
	}
	mut fac2 := cholesky_from_covariance(cov2)!
	defer {
		fac2.destroy()
	}
	mut fac2_down := cholesky_rank1_downdate(fac2, 1.0, v2)!
	defer {
		fac2_down.destroy()
	}
	exp_l10 := 1.4128359881477375e-17
	got_l10 := fac2_down.at(1, 0)!
	assert math.abs(got_l10 - exp_l10) / exp_l10 < 1e-12
}

fn test_polish_subnormal_to_covariance_and_157bit_rank1_cancellation() ! {
	// Adv-R1 #3: 64x64 subnormal SPD covariance with diagonal [64u]*63 + [25u] and cross 5u
	// (u = 2^-1074). Each L[63,k]^2 = (25/64)*u underflows individually to 0.0 in binary64,
	// so to_covariance must accumulate in exponent-separated CholDD and reconstruct exact 25u.
	u := math.f64_from_bits(u64(1))
	n64 := 64
	mut sub64 := []f64{len: n64 * n64, cap: n64 * n64}
	defer {
		unsafe { sub64.free() }
	}
	for i := 0; i < n64 - 1; i++ {
		sub64[i * n64 + i] = 64.0 * u
		sub64[i * n64 + (n64 - 1)] = 5.0 * u
		sub64[(n64 - 1) * n64 + i] = 5.0 * u
	}
	sub64[(n64 - 1) * n64 + (n64 - 1)] = 25.0 * u
	exact_cfg := CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	}
	mut cov_sub64 := new_covariance(n64, sub64, exact_cfg)!
	defer {
		cov_sub64.destroy()
	}
	mut fac_sub64 := cholesky_from_covariance(cov_sub64)!
	defer {
		fac_sub64.destroy()
	}
	mut rec_sub64 := fac_sub64.to_covariance(exact_cfg)!
	defer {
		rec_sub64.destroy()
	}
	assert rec_sub64.at(n64 - 1, n64 - 1)! == 25.0 * u

	// Adv-R1 #4: 157-bit cancellation in rank-1 downdate Givens rotation:
	// H = 2^157, a = 0.12500000000000008, P = [[1, a*H], [a*H, 1.015625*H^2]],
	// alpha = 0.9999999999999998, v = [0.5000000000000002, 0.2500000000000001*H]
	// -> exact L'[1, 0] == 1.1547005383792517 (DD gave -1.4e14).
	h157 := math.ldexp(1.0, 157)
	a157 := 0.12500000000000008
	p157 := [1.0, a157 * h157, a157 * h157, 1.015625 * h157 * h157]
	v157 := [0.5000000000000002, 0.2500000000000001 * h157]
	alpha157 := 0.9999999999999998
	defer {
		unsafe {
			p157.free()
			v157.free()
		}
	}
	mut cov157 := new_covariance(2, p157, exact_cfg)!
	defer {
		cov157.destroy()
	}
	mut fac157 := cholesky_from_covariance(cov157)!
	defer {
		fac157.destroy()
	}
	mut fac157_down := cholesky_rank1_downdate(fac157, alpha157, v157)!
	defer {
		fac157_down.destroy()
	}
	exp_l10_157 := 1.1547005383792517
	got_l10_157 := fac157_down.at(1, 0)!
	assert math.abs(got_l10_157 - exp_l10_157) / exp_l10_157 < 1e-14

	// Symmetric rank-1 update twin with negated v[1]: L*L^T + alpha*v_up*v_up^T cancels 154 bits
	// on P'[1,0], giving exact L'[1,0] == (a*H - alpha*v0*|v1|) / sqrt(1 + alpha*v0^2) ~= 0.8944271909999159.
	v157_up := [0.5000000000000002, -0.2500000000000001 * h157]
	defer {
		unsafe { v157_up.free() }
	}
	mut fac157_up := cholesky_rank1_update(fac157, alpha157, v157_up)!
	defer {
		fac157_up.destroy()
	}
	exp_up_l10 := 1.0 / math.sqrt(1.25)
	got_up_l10 := fac157_up.at(1, 0)!
	assert math.abs(got_up_l10 - exp_up_l10) / exp_up_l10 < 1e-12
}

fn test_polish_round2_exact_cov_rank1_shewchuk_to_cov_and_boundary_downdates() ! {
	exact_cfg := CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	}

	// Adv-R2 #1: 6x6 A = 6 * B * B^T (unit lower bidiagonal subdiag 65537), r = B * e_1.
	// Rank-1 updates/downdates on exact_cov factor must preserve exact A +- e_6*e_6^T mahalanobis_sq(r) == 1/6
	// and accept SPD downdate A - r*r^T (instead of returning 200307).
	n6 := 6
	s6 := 65537.0
	mut a6 := []f64{len: n6 * n6, cap: n6 * n6}
	mut e6 := []f64{len: n6, cap: n6}
	mut r6 := []f64{len: n6, cap: n6}
	defer {
		unsafe {
			a6.free()
			e6.free()
			r6.free()
		}
	}
	a6[0] = 6.0
	for i := 1; i < n6; i++ {
		a6[i * n6 + i] = 6.0 * (s6 * s6 + 1.0)
		a6[i * n6 + (i - 1)] = 6.0 * s6
		a6[(i - 1) * n6 + i] = 6.0 * s6
	}
	e6[n6 - 1] = 1.0
	r6[0] = 1.0
	r6[1] = s6
	mut cov6 := new_covariance(n6, a6, exact_cfg)!
	defer {
		cov6.destroy()
	}
	mut fac6 := cholesky_from_covariance(cov6)!
	defer {
		fac6.destroy()
	}
	exp_sixth := 1.0 / 6.0
	mut fac6_up := cholesky_rank1_update(fac6, 1.0, e6)!
	defer {
		fac6_up.destroy()
	}
	assert math.abs(fac6_up.mahalanobis_sq(r6)! - exp_sixth) < 1e-15
	mut fac6_dn := cholesky_rank1_downdate(fac6, 1.0, e6)!
	defer {
		fac6_dn.destroy()
	}
	assert math.abs(fac6_dn.mahalanobis_sq(r6)! - exp_sixth) < 1e-15
	mut fac6_dn_r := cholesky_rank1_downdate(fac6, 1.0, r6)!
	defer {
		fac6_dn_r.destroy()
	}
	// Exact r^T (A - r r^T)^{-1} r = (1/6) / (1 - 1/6) = 1/5 = 0.2.
	assert math.abs(fac6_dn_r.mahalanobis_sq(r6)! - 0.2) < 1e-15

	// Adv-R2 #2: H = 2^60, t = 2^-500 -> to_covariance dot product H^2 + 1 + t^2 - H^2 = 1 + 2^-1000
	// must reconstruct 1.0 via Shewchuk expansion (106-bit DD dropped 1 and returned 0.0).
	h60 := math.ldexp(1.0, 60)
	t500 := math.ldexp(1.0, -500)
	p5 := [
		1.0,
		0.0,
		0.0,
		h60,
		h60,
		0.0,
		1.0,
		0.0,
		1.0,
		1.0,
		0.0,
		0.0,
		1.0,
		t500,
		t500,
		h60,
		1.0,
		t500,
		2.0 * h60 * h60,
		1.0,
		h60,
		1.0,
		t500,
		1.0,
		3.0 * h60 * h60,
	]
	defer {
		unsafe { p5.free() }
	}
	mut cov5 := new_covariance(5, p5, exact_cfg)!
	defer {
		cov5.destroy()
	}
	mut fac5 := cholesky_from_covariance(cov5)!
	defer {
		fac5.destroy()
	}
	mut rec5 := fac5.to_covariance(exact_cfg)!
	defer {
		rec5.destroy()
	}
	assert rec5.at(3, 4)! == 1.0

	// Adv-R2 #3: P = [[1, 3e6], [3e6, 9e12+1]], alpha = 1639/16384, v = [0, 1].
	// Exact second pivot = 14745/16384 < chol_cancel_eps * (9e12 + 14745/16384) -> MUST reject 200308.
	p_a3 := [1.0, 3000000.0, 3000000.0, 9000000000001.0]
	v_a3 := [0.0, 1.0]
	defer {
		unsafe {
			p_a3.free()
			v_a3.free()
		}
	}
	mut cov_a3 := new_covariance(2, p_a3, exact_cfg)!
	defer {
		cov_a3.destroy()
	}
	mut fac_a3 := cholesky_from_covariance(cov_a3)!
	defer {
		fac_a3.destroy()
	}
	if mut bad_a3 := cholesky_rank1_downdate(fac_a3, 1639.0 / 16384.0, v_a3) {
		bad_a3.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}

	// Rev-R2 MEDIUM-1: 5x5 integer covariance with exact last-row pivot ratio 6.5e-14 < chol_cancel_eps
	// MUST reject err_singular_covariance (200308) rather than accepting via binary64 P_new rounding.
	p_m1 := [
		5.0,
		0.0,
		0.0,
		490090.0,
		0.0,
		0.0,
		5.0,
		-5012295.0,
		4818605.0,
		4313855.0,
		0.0,
		-5012295.0,
		5024620233410.0,
		-4830448881840.0,
		-4324463394810.0,
		490090.0,
		4818605.0,
		-4830448881840.0,
		9828459331035.0,
		3523496447750.0,
		0.0,
		4313855.0,
		-4324463394810.0,
		3523496447750.0,
		7633969933675.0,
	]
	v_m1 := [-1.0, -3.0, 5.0, -5.0, 3.0]
	defer {
		unsafe {
			p_m1.free()
			v_m1.free()
		}
	}
	alpha_m1 := math.ldexp(f64(u64(0x1addccacef13b7)), -121 - 52)
	mut cov_m1 := new_covariance(5, p_m1, exact_cfg)!
	defer {
		cov_m1.destroy()
	}
	mut fac_m1 := cholesky_from_covariance(cov_m1)!
	defer {
		fac_m1.destroy()
	}
	if mut bad_m1 := cholesky_rank1_downdate(fac_m1, alpha_m1, v_m1) {
		bad_m1.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}

	// Adv-R2 #4: P = [[9, 3, 0], [3, 2, 0], [0, 0, 2^114]], alpha = 1, v = [1, 1/3, 2^56].
	// Fast forward solve rounded q[1] to 0 -> must escalate to DD and give L'[2, 1] ~= 1.5.
	p_a4 := [9.0, 3.0, 0.0, 3.0, 2.0, 0.0, 0.0, 0.0, math.ldexp(1.0, 114)]
	v_a4 := [1.0, 1.0 / 3.0, math.ldexp(1.0, 56)]
	defer {
		unsafe {
			p_a4.free()
			v_a4.free()
		}
	}
	mut cov_a4 := new_covariance(3, p_a4, exact_cfg)!
	defer {
		cov_a4.destroy()
	}
	mut fac_a4 := cholesky_from_covariance(cov_a4)!
	defer {
		fac_a4.destroy()
	}
	mut fac_a4_dn := cholesky_rank1_downdate(fac_a4, 1.0, v_a4)!
	defer {
		fac_a4_dn.destroy()
	}
	assert math.abs(fac_a4_dn.at(2, 1)! - 1.5) < 1e-12

	// Rev-R2 LOW-1: structural zero L'[2, 0] must stay exact 0.0 (not 5.4e-34 DD noise).
	p_l1 := [1.0, 0.0, 0.0, 0.0, 1.0, 0.3, 0.0, 0.3, 1.09]
	v_l1 := [0.5, 0.7, 0.0]
	defer {
		unsafe {
			p_l1.free()
			v_l1.free()
		}
	}
	mut cov_l1 := new_covariance(3, p_l1, exact_cfg)!
	defer {
		cov_l1.destroy()
	}
	mut fac_l1 := cholesky_from_covariance(cov_l1)!
	defer {
		fac_l1.destroy()
	}
	mut fac_l1_dn := cholesky_rank1_downdate(fac_l1, 0.5, v_l1)!
	defer {
		fac_l1_dn.destroy()
	}
	assert fac_l1_dn.at(2, 0)! == 0.0

	// Rev-R2 HIGH-1: update-then-downdate on I_64 with dense v must stay fast (no 7.9s Bareiss cliff)
	// and recover I_64 within machine precision.
	mut cov_i64 := new_isotropic_covariance(64, 1.0)!
	defer {
		cov_i64.destroy()
	}
	mut fac_i64 := cholesky_from_covariance(cov_i64)!
	defer {
		fac_i64.destroy()
	}
	mut v_i64 := []f64{len: 64, cap: 64}
	defer {
		unsafe { v_i64.free() }
	}
	for i := 0; i < 64; i++ {
		v_i64[i] = math.sin(f64(i + 1) * 1.37) * 0.5
	}
	mut fac_i64_up := cholesky_rank1_update(fac_i64, 1.0, v_i64)!
	defer {
		fac_i64_up.destroy()
	}
	mut fac_i64_rt := cholesky_rank1_downdate(fac_i64_up, 1.0, v_i64)!
	defer {
		fac_i64_rt.destroy()
	}
	for i := 0; i < 64; i++ {
		assert math.abs(fac_i64_rt.at(i, i)! - 1.0) < 1e-13
	}
}

fn test_polish_round3_exact_pbi_chain_det_rho_and_fma_to_cov() ! {
	exact_cfg := CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	}

	// Adv-R3 #1: 6x6 A = 6 * B * B^T (subdiag 65537), r = B * e_0, update/downdate by 2^-20 * e_5 * e_5^T.
	// Resulting entry exceeds 53-bit binary64, so exact_p_bi must persist across operations
	// and keep mahalanobis_sq(r) == 1/6 on both updated and downdated factors.
	n6 := 6
	s6 := 65537.0
	mut a6 := []f64{len: n6 * n6, cap: n6 * n6}
	mut e5 := []f64{len: n6, cap: n6}
	mut r0 := []f64{len: n6, cap: n6}
	defer {
		unsafe {
			a6.free()
			e5.free()
			r0.free()
		}
	}
	a6[0] = 6.0
	for i := 1; i < n6; i++ {
		a6[i * n6 + i] = 6.0 * (s6 * s6 + 1.0)
		a6[i * n6 + (i - 1)] = 6.0 * s6
		a6[(i - 1) * n6 + i] = 6.0 * s6
	}
	e5[n6 - 1] = 1.0
	r0[0] = 1.0
	r0[1] = s6
	alpha_m20 := math.ldexp(1.0, -20)
	mut cov6 := new_covariance(n6, a6, exact_cfg)!
	defer {
		cov6.destroy()
	}
	mut fac6 := cholesky_from_covariance(cov6)!
	defer {
		fac6.destroy()
	}
	exp_sixth := 1.0 / 6.0
	mut fac6_up := cholesky_rank1_update(fac6, alpha_m20, e5)!
	defer {
		fac6_up.destroy()
	}
	assert math.abs(fac6_up.mahalanobis_sq(r0)! - exp_sixth) < 1e-15
	mut fac6_dn := cholesky_rank1_downdate(fac6, alpha_m20, e5)!
	defer {
		fac6_dn.destroy()
	}
	assert math.abs(fac6_dn.mahalanobis_sq(r0)! - exp_sixth) < 1e-15

	// Adv-R3 #4 & #6: A = diag(1, [[2, 2], [2, 2 + 2^-40]]) (exact Bareiss mode factor).
	// #4: v = [1, 0, 0], alpha = 1 - 2^-53 -> exact rho^2 = 2^-53 < chol_cancel_eps -> MUST reject 200308 (both immutable and in-place).
	// #6: v = [1, 1, 0], alpha = 1 -> leading 2x2 is [[0, -1], [-1, 1]] (det = -1 < 0) -> MUST reject 200307 (err_not_psd).
	a_d4 := [
		1.0,
		0.0,
		0.0,
		0.0,
		2.0,
		2.0,
		0.0,
		2.0,
		2.0 + math.ldexp(1.0, -40),
	]
	v_d4 := [1.0, 0.0, 0.0]
	v_d6 := [1.0, 1.0, 0.0]
	defer {
		unsafe {
			a_d4.free()
			v_d4.free()
			v_d6.free()
		}
	}
	mut cov_d4 := new_covariance(3, a_d4, exact_cfg)!
	defer {
		cov_d4.destroy()
	}
	mut fac_d4 := cholesky_from_covariance(cov_d4)!
	defer {
		fac_d4.destroy()
	}
	alpha_d4 := 1.0 - math.ldexp(1.0, -53)
	if mut bad_d4 := cholesky_rank1_downdate(fac_d4, alpha_d4, v_d4) {
		bad_d4.destroy()
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}
	if _ := fac_d4.rank1_downdate_in_place(alpha_d4, v_d4) {
		assert false
	} else {
		expect_chol_err(err, err_singular_covariance)
	}
	assert fac_d4.at(0, 0)! == 1.0
	if mut bad_d6 := cholesky_rank1_downdate(fac_d4, 1.0, v_d6) {
		bad_d6.destroy()
		assert false
	} else {
		expect_chol_err(err, err_not_psd)
	}

	// Adv-R3 #5: H = 2^108, A = [[9,3,0,0],[3,2,1,0],[0,1,2,0],[0,0,0,H^2]],
	// b = 1/3, v = [1, b, nextafter(-b*2^-54, 0), H/2], alpha = 1.
	// Exact q_2 = (4/3)*2^-108 -> downdated L'[3, 2] == -0.75 (DD without per-component err_q check gave -0.5625).
	h108 := math.ldexp(1.0, 108)
	b_third := 1.0 / 3.0
	a_r5 := [
		9.0,
		3.0,
		0.0,
		0.0,
		3.0,
		2.0,
		1.0,
		0.0,
		0.0,
		1.0,
		2.0,
		0.0,
		0.0,
		0.0,
		0.0,
		h108 * h108,
	]
	v_r5 := [1.0, b_third, math.nextafter(-b_third * math.ldexp(1.0, -54), 0.0), 0.5 * h108]
	defer {
		unsafe {
			a_r5.free()
			v_r5.free()
		}
	}
	mut cov_r5 := new_covariance(4, a_r5, exact_cfg)!
	defer {
		cov_r5.destroy()
	}
	mut fac_r5 := cholesky_from_covariance(cov_r5)!
	defer {
		fac_r5.destroy()
	}
	mut fac_r5_dn := cholesky_rank1_downdate(fac_r5, 1.0, v_r5)!
	defer {
		fac_r5_dn.destroy()
	}
	assert math.abs(fac_r5_dn.at(3, 2)! - (-0.75)) < 1e-12

	// Adv-R3 #7: T = 2^27, A = [[1, T-1, T+1], [T-1, 2T^2-2T, -1], [T+1, -1, 3T^2+2T]].
	// Exact factor dot product at [1, 2] is (T-1)*(T+1) - T^2 == -1; to_covariance must reconstruct -1.0 (not 0.0).
	t27 := math.ldexp(1.0, 27)
	a_r7 := [
		1.0,
		t27 - 1.0,
		t27 + 1.0,
		t27 - 1.0,
		2.0 * t27 * t27 - 2.0 * t27,
		-1.0,
		t27 + 1.0,
		-1.0,
		3.0 * t27 * t27 + 2.0 * t27,
	]
	defer {
		unsafe { a_r7.free() }
	}
	mut cov_r7 := new_covariance(3, a_r7, exact_cfg)!
	defer {
		cov_r7.destroy()
	}
	mut fac_r7 := cholesky_from_covariance(cov_r7)!
	defer {
		fac_r7.destroy()
	}
	mut rec_r7 := fac_r7.to_covariance(exact_cfg)!
	defer {
		rec_r7.destroy()
	}
	assert rec_r7.at(1, 2)! == -1.0
}

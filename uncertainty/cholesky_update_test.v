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

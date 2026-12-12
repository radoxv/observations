module uncertainty

import base.errors
import math

fn expect_err_code(err IError, expected int) {
	assert errors.code_of(err) == expected
	assert errors.category_of(err) == .invalid_input
	errors.destroy_error(err)
}

fn test_error_constants_and_interval_basics() ! {
	assert err_invalid_kind == 200301
	assert err_zero_variance == 200314

	// Uninitialized Interval
	zero_iv := Interval{}
	assert !zero_iv.is_valid()
	assert !zero_iv.contains(0.0)
	if _ := zero_iv.width() {
		assert false
	} else {
		expect_err_code(err, err_uninitialized)
	}
	if _ := zero_iv.half_width() {
		assert false
	} else {
		expect_err_code(err, err_uninitialized)
	}

	// NaN / Inf / reversed bounds
	if _ := new_interval(math.nan(), 1.0) {
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	if _ := new_interval(0.0, math.inf(1)) {
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}
	if _ := new_interval(2.0, 1.0) {
		assert false
	} else {
		expect_err_code(err, err_invalid_interval)
	}

	// from_center_half_width
	if _ := from_center_half_width(1.0, -0.1) {
		assert false
	} else {
		expect_err_code(err, err_negative_uncertainty)
	}
	if _ := from_center_half_width(math.max_f64, math.max_f64) {
		assert false
	} else {
		expect_err_code(err, err_overflow)
	}
	iv_cw := from_center_half_width(10.0, 2.5)!
	assert iv_cw.lower() == 7.5
	assert iv_cw.upper() == 12.5
	assert iv_cw.width()! == 5.0
	assert iv_cw.half_width()! == 2.5
	assert iv_cw.midpoint() == 10.0
	assert iv_cw.contains(10.0)
	assert !iv_cw.contains(math.nan())

	// Extreme interval [-max_f64, max_f64] and subnormal point interval
	extreme := new_interval(-math.max_f64, math.max_f64)!
	assert extreme.contains(extreme.midpoint())
	assert extreme.half_width()! == math.max_f64
	if _ := extreme.width() {
		assert false
	} else {
		expect_err_code(err, err_overflow)
	}

	subnormal := 5e-324
	pt := new_interval(subnormal, subnormal)!
	assert pt.contains(pt.midpoint())
	assert pt.midpoint() == subnormal

	// Negative scale flips bounds
	iv := new_interval(1.0, 4.0)!
	scaled := iv.scale(-2.0)!
	assert scaled.lower() == -8.0
	assert scaled.upper() == -2.0
	assert scaled.contains(scaled.midpoint())

	zero_scaled := iv.scale(0.0)!
	assert zero_scaled.lower() == 0.0
	assert zero_scaled.upper() == 0.0

	// Hull, intersect, add, sub
	a := new_interval(1.0, 3.0)!
	b := new_interval(2.0, 5.0)!
	c := new_interval(4.0, 6.0)!
	h := a.hull(c)!
	assert h.lower() == 1.0 && h.upper() == 6.0
	inter := a.intersect(b) or {
		assert false
		Interval{}
	}
	assert inter.lower() == 2.0 && inter.upper() == 3.0
	if _ := a.intersect(c) {
		assert false
	}
	sum := a.add(b)!
	assert sum.lower() == 3.0 && sum.upper() == 8.0
	diff := a.sub(b)!
	assert diff.lower() == -4.0 && diff.upper() == 1.0
}

fn check_rank1_cov_ops(rank1 Covariance) ! {
	assert !rank1.is_positive_definite(0.0)!
	mut r_vec := [1.0, 1.0]
	defer {
		unsafe { r_vec.free() }
	}
	if _ := rank1.mahalanobis_sq(r_vec) {
		assert false
	} else {
		expect_err_code(err, err_singular_covariance)
	}
}

fn check_prop_ops(prop Covariance) ! {
	assert math.abs(prop.at(0, 0)! - 40.0) < 1e-12
	assert math.abs(prop.at(1, 1)! - 13.0) < 1e-12
	assert math.abs(prop.at(0, 1)! - 22.0) < 1e-12
	assert prop.at(0, 1)! == prop.at(1, 0)!
}

fn check_2x2_propagate(cov Covariance, cfg CovarianceConfig) ! {
	mut jac := [1.0, 2.0, 1.0, 1.0]
	defer {
		unsafe { jac.free() }
	}
	mut prop := cov.propagate_linear(jac, 2, cfg)!
	defer {
		prop.destroy()
	}
	check_prop_ops(prop)!
}

fn check_2x2_cov_ops(cov Covariance, cfg CovarianceConfig) ! {
	assert cov.dim() == 2
	assert cov.trace()! == 13.0
	assert cov.std_dev_at(0)! == 2.0
	assert cov.std_dev_at(1)! == 3.0
	assert cov.is_positive_definite(0.0)!

	mut small_dst := []f64{len: 2, cap: 2}
	small_dst[0] = 99.0
	small_dst[1] = 88.0
	if _ := cov.copy_into(mut small_dst) {
		unsafe { small_dst.free() }
		assert false
	} else {
		expect_err_code(err, err_dimension_mismatch)
	}
	assert small_dst[0] == 99.0 && small_dst[1] == 88.0
	unsafe { small_dst.free() }

	mut ok_dst := []f64{len: 4, cap: 4}
	copied := cov.copy_into(mut ok_dst) or {
		unsafe { ok_dst.free() }
		return err
	}
	assert copied == 4
	assert ok_dst[0] == 4.0 && ok_dst[3] == 9.0
	unsafe { ok_dst.free() }

	mut r2 := [2.0, 3.0]
	defer {
		unsafe { r2.free() }
	}
	d2 := cov.mahalanobis_sq(r2)!
	assert math.abs(d2 - 2.0) < 1e-12
	assert math.abs(cov.mahalanobis(r2)! - math.sqrt(2.0)) < 1e-12

	check_2x2_propagate(cov, cfg)!
}

fn check_iso64_ops(iso64 Covariance) ! {
	assert iso64.dim() == 64
	assert math.abs(iso64.trace()! - 128.0) < 1e-12
}

fn test_covariance_validation_and_operations() ! {
	bad_cfg := CovarianceConfig{
		sym_tol: -1e-9
		psd_tol: 0.0
	}
	if _ := bad_cfg.validate() {
		assert false
	} else {
		expect_err_code(err, err_invalid_tolerance)
	}

	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}
	exact_cfg := CovarianceConfig{}

	// Dimension & length errors
	mut empty := []f64{len: 0, cap: 0}
	defer {
		unsafe { empty.free() }
	}
	if _ := new_covariance(0, empty, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_invalid_dimension)
	}
	if _ := new_covariance(max_covariance_dim + 1, empty, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_invalid_dimension)
	}
	mut one_el := [1.0]
	defer {
		unsafe { one_el.free() }
	}
	if _ := new_covariance(2, one_el, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_dimension_mismatch)
	}
	mut nan_mat := [1.0, 0.0, 0.0, math.nan()]
	defer {
		unsafe { nan_mat.free() }
	}
	if _ := new_covariance(2, nan_mat, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_nan_or_inf)
	}

	// Asymmetry rejection
	mut asym := [1.0, 0.5, 0.0, 1.0]
	defer {
		unsafe { asym.free() }
	}
	if _ := new_covariance(2, asym, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_not_symmetric)
	}

	// Negative diagonal, zero-diag nonzero-off-diag, and indefinite residual block
	mut neg_diag := [-0.1, 0.0, 0.0, 1.0]
	defer {
		unsafe { neg_diag.free() }
	}
	if _ := new_covariance(2, neg_diag, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}
	mut zero_diag_off := [0.0, 0.5, 0.5, 1.0]
	defer {
		unsafe { zero_diag_off.free() }
	}
	if _ := new_covariance(2, zero_diag_off, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}
	mut indef_3x3 := [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
	defer {
		unsafe { indef_3x3.free() }
	}
	if _ := new_covariance(3, indef_3x3, exact_cfg) {
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}

	// Rank-1 PSD accepted
	mut rank1_data := [1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe { rank1_data.free() }
	}
	mut rank1 := new_covariance(2, rank1_data, exact_cfg)!
	defer {
		rank1.destroy()
		rank1.destroy() // idempotent
	}
	check_rank1_cov_ops(rank1)!

	// Valid 2x2 PD covariance, copy_into atomicity, trace, add, scale_linear, propagate_linear, mahalanobis
	mut diag_vals := [4.0, 9.0]
	defer {
		unsafe { diag_vals.free() }
	}
	mut cov := new_diagonal_covariance(diag_vals)!
	defer {
		cov.destroy()
	}
	check_2x2_cov_ops(cov, cfg)!

	// Boundary max_covariance_dim = 64
	mut iso64 := new_isotropic_covariance(max_covariance_dim, 2.0)!
	defer {
		iso64.destroy()
	}
	check_iso64_ops(iso64)!
}

fn test_uncertainty_tagged_union_and_gaussian_fusion() ! {
	mut u_std := from_std_dev(3.0)!
	defer {
		u_std.destroy()
	}
	assert u_std.kind() == .scalar_std_dev
	assert u_std.dim() == 1
	assert u_std.std_dev()! == 3.0
	assert u_std.variance()! == 9.0
	assert u_std.variance_at(0)! == 9.0

	mut u_iv := from_interval(new_interval(1.0, 5.0)!)!
	defer {
		u_iv.destroy()
	}
	if _ := u_iv.std_dev() {
		assert false
	} else {
		expect_err_code(err, err_kind_mismatch)
	}
	if _ := u_std.combine_independent(u_iv) {
		assert false
	} else {
		expect_err_code(err, err_kind_mismatch)
	}

	mut u_std2 := from_variance(16.0)!
	defer {
		u_std2.destroy()
	}
	mut u_comb := u_std.combine_independent(u_std2)!
	defer {
		u_comb.destroy()
	}
	assert math.abs(u_comb.std_dev()! - 5.0) < 1e-12

	// 1x1 covariance supports std_dev/variance; 2x2 rejects with err_kind_mismatch
	mut iso1 := new_isotropic_covariance(1, 4.0)!
	mut u_c1 := from_covariance(iso1)!
	iso1.destroy() // u_c1 owns its own clone
	defer {
		u_c1.destroy()
	}
	assert u_c1.std_dev()! == 2.0
	assert u_c1.variance()! == 4.0

	mut iso2 := new_isotropic_covariance(2, 4.0)!
	defer {
		iso2.destroy()
	}
	mut u_c2 := from_covariance(iso2)!
	defer {
		u_c2.destroy()
	}
	if _ := u_c2.std_dev() {
		assert false
	} else {
		expect_err_code(err, err_kind_mismatch)
	}

	// Scalar Gaussian fusion
	if _, _ := fuse_scalar_gaussian(1.0, 0.0, 2.0, 1.0) {
		assert false
	} else {
		expect_err_code(err, err_zero_variance)
	}
	fm, fs := fuse_scalar_gaussian(10.0, 2.0, 20.0, 4.0)!
	assert math.abs(fm - 12.0) < 1e-12
	assert math.abs(fs - math.sqrt(3.2)) < 1e-12

	fm_big, fs_big := fuse_scalar_gaussian(1.0, 1e200, 3.0, 1e200)!
	assert math.is_finite(fm_big) && math.is_finite(fs_big)
	assert math.abs(fm_big - 2.0) < 1e-12

	// Multivariate Gaussian fusion + error atomicity
	mut ma := [1.0, 2.0]
	mut mb := [2.0, 2.0]
	defer {
		unsafe {
			ma.free()
			mb.free()
		}
	}
	mut ca := new_isotropic_covariance(2, 1.0)!
	defer {
		ca.destroy()
	}
	mut cb_diag := [4.0, 1.0]
	defer {
		unsafe { cb_diag.free() }
	}
	mut cb := new_diagonal_covariance(cb_diag)!
	defer {
		cb.destroy()
	}
	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}
	mut out_mean, mut out_cov := fuse_covariance_gaussian(ma, ca, mb, cb, cfg)!
	defer {
		unsafe { out_mean.free() }
		out_cov.destroy()
	}
	assert math.abs(out_mean[0] - 1.2) < 1e-12
	assert math.abs(out_mean[1] - 2.0) < 1e-12
	assert math.abs(out_cov.at(0, 0)! - 0.8) < 1e-12
	assert math.abs(out_cov.at(1, 1)! - 0.5) < 1e-12

	// Error atomicity of fuse_covariance_gaussian_into on singular innovation
	mut zero_cov := new_isotropic_covariance(2, 0.0)!
	defer {
		zero_cov.destroy()
	}
	mut dst_mean := []f64{len: 2, cap: 2}
	dst_mean[0] = 999.0
	dst_mean[1] = 888.0
	defer {
		unsafe { dst_mean.free() }
	}
	if mut fc := fuse_covariance_gaussian_into(ma, zero_cov, mb, zero_cov, mut dst_mean,
		cfg)
	{
		fc.destroy()
		assert false
	} else {
		expect_err_code(err, err_singular_covariance)
	}
	assert dst_mean[0] == 999.0 && dst_mean[1] == 888.0
}

fn check_twos_cov_ops(cov_twos Covariance) ! {
	twos_is_pd := cov_twos.is_positive_definite(0.0)!
	assert !twos_is_pd
	mut r_twos := [0.0, 1.0]
	if _ := cov_twos.mahalanobis_sq(r_twos) {
		unsafe { r_twos.free() }
		assert false
	} else {
		expect_err_code(err, err_singular_covariance)
	}
	unsafe { r_twos.free() }
}

fn check_ones_fusion_singular(cov_ones_a Covariance, cov_ones_b Covariance, cfg CovarianceConfig) {
	mut ma_ones := [1.0, 2.0]
	mut mb_ones := [3.0, 4.0]
	mut dst_ones := [42.0, -77.0]
	if mut fc_sing := fuse_covariance_gaussian_into(ma_ones, cov_ones_a, mb_ones, cov_ones_b, mut
		dst_ones, cfg)
	{
		fc_sing.destroy()
		unsafe {
			ma_ones.free()
			mb_ones.free()
			dst_ones.free()
		}
		assert false
	} else {
		expect_err_code(err, err_singular_covariance)
	}
	assert dst_ones[0] == 42.0 && dst_ones[1] == -77.0
	unsafe {
		ma_ones.free()
		mb_ones.free()
		dst_ones.free()
	}
}

fn check_cov_is_pd(c Covariance, expected bool) ! {
	is_pd := c.is_positive_definite(0.0)!
	assert is_pd == expected
}

fn check_hardening_covariance_cancellation(exact_cfg CovarianceConfig, cfg CovarianceConfig) ! {
	mut twos := [2.0, 2.0, 2.0, 2.0]
	defer {
		unsafe { twos.free() }
	}
	mut cov_twos := new_covariance(2, twos, exact_cfg)!
	defer {
		cov_twos.destroy()
	}
	check_twos_cov_ops(cov_twos)!

	mut ones := [1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe { ones.free() }
	}
	mut cov_ones_a := new_covariance(2, ones, exact_cfg)!
	mut cov_ones_b := new_covariance(2, ones, exact_cfg)!
	defer {
		cov_ones_a.destroy()
		cov_ones_b.destroy()
	}
	check_ones_fusion_singular(cov_ones_a, cov_ones_b, cfg)

	// diag(1.0, 1e-300) remains strictly PD
	mut tiny_diag_vals := [1.0, 1e-300]
	defer {
		unsafe { tiny_diag_vals.free() }
	}
	mut cov_tiny_diag := new_diagonal_covariance(tiny_diag_vals)!
	defer {
		cov_tiny_diag.destroy()
	}
	check_cov_is_pd(cov_tiny_diag, true)!
}

fn check_fusion_bad_cfg(m_big []f64, cov_big Covariance, m_zero []f64, cov_one Covariance) {
	bad_cfg := CovarianceConfig{
		sym_tol: -1.0
		psd_tol: 0.0
	}
	if mut bad_m, mut bad_c := fuse_covariance_gaussian(m_big, cov_big, m_zero, cov_one,
		bad_cfg)
	{
		unsafe { bad_m.free() }
		bad_c.destroy()
		assert false
	} else {
		expect_err_code(err, err_invalid_tolerance)
	}
}

fn check_hardening_fusion_and_propagation(exact_cfg CovarianceConfig) ! {
	big := f64(u64(1) << 60)
	mut cov_big := new_isotropic_covariance(1, big)!
	mut cov_one := new_isotropic_covariance(1, 1.0)!
	defer {
		cov_big.destroy()
		cov_one.destroy()
	}
	mut m_big := [big]
	mut m_zero := [0.0]
	defer {
		unsafe {
			m_big.free()
			m_zero.free()
		}
	}
	mut fm_ab, mut fc_ab := fuse_covariance_gaussian(m_big, cov_big, m_zero, cov_one,
		exact_cfg)!
	mut fm_ba, mut fc_ba := fuse_covariance_gaussian(m_zero, cov_one, m_big, cov_big,
		exact_cfg)!
	defer {
		unsafe {
			fm_ab.free()
			fm_ba.free()
		}
		fc_ab.destroy()
		fc_ba.destroy()
	}
	assert math.abs(fm_ab[0] - 1.0) < 1e-9
	assert math.abs(fm_ba[0] - 1.0) < 1e-9

	// Validation order in fuse_covariance_gaussian
	check_fusion_bad_cfg(m_big, cov_big, m_zero, cov_one)

	// 4. fuse_scalar_gaussian underflow & mean precision
	fm_s1, fs_s1 := fuse_scalar_gaussian(1.0, 1e-200, 2.0, 1e200)!
	assert fs_s1 == 1e-200
	assert fm_s1 == 1.0
	fm_s2, fs_s2 := fuse_scalar_gaussian(fm_s1, fs_s1, 3.0, 1e-200)!
	assert math.is_finite(fm_s2) && math.is_finite(fs_s2)
	fm_s3, fs_s3 := fuse_scalar_gaussian(1e300, 1.0, 0.0, 1e-200)!
	assert math.abs(fm_s3 - 1e-100) <= 1e-115
	assert fs_s3 == 1e-200

	// 5. scale_linear and propagate_linear exponent-safe products
	mut cov_1e300 := new_isotropic_covariance(1, 1e300)!
	defer {
		cov_1e300.destroy()
	}
	mut scaled_1e300 := cov_1e300.scale_linear(1e-200)!
	defer {
		scaled_1e300.destroy()
	}
	scaled_val := scaled_1e300.at(0, 0)!
	assert math.abs(scaled_val - 1e-100) <= 1e-115

	mut d_vals := [1e-200, 1.0]
	defer {
		unsafe { d_vals.free() }
	}
	mut cov_diag := new_diagonal_covariance(d_vals)!
	defer {
		cov_diag.destroy()
	}
	mut jac1 := [1e-200, 1.0, 1e200, 0.0]
	mut jac2 := [1e200, 0.0, 1e-200, 1.0]
	defer {
		unsafe {
			jac1.free()
			jac2.free()
		}
	}
	mut prop1 := cov_diag.propagate_linear(jac1, 2, exact_cfg)!
	mut prop2 := cov_diag.propagate_linear(jac2, 2, exact_cfg)!
	defer {
		prop1.destroy()
		prop2.destroy()
	}
	p1_01 := prop1.at(0, 1)!
	p1_10 := prop1.at(1, 0)!
	p2_01 := prop2.at(0, 1)!
	p2_10 := prop2.at(1, 0)!
	p1_00 := prop1.at(0, 0)!
	p1_11 := prop1.at(1, 1)!
	p2_00 := prop2.at(0, 0)!
	p2_11 := prop2.at(1, 1)!
	assert math.abs(p1_01 - 1e-200) <= 1e-215
	assert p1_01 == p1_10
	assert math.abs(p2_01 - 1e-200) <= 1e-215
	assert p2_10 == p2_01
	assert p1_00 == p2_11
	assert p1_11 == p2_00

	// 6. Unsquared mahalanobis norm via norm_l2
	mut cov_unit := new_isotropic_covariance(1, 1.0)!
	defer {
		cov_unit.destroy()
	}
	mut r_tiny := [1e-200]
	mut r_huge := [1e200]
	defer {
		unsafe {
			r_tiny.free()
			r_huge.free()
		}
	}
	m_tiny := cov_unit.mahalanobis(r_tiny)!
	m_huge := cov_unit.mahalanobis(r_huge)!
	assert m_tiny == 1e-200
	assert m_huge == 1e200
}

fn check_extreme_scale_covariances(exact_cfg CovarianceConfig) ! {
	for scale in [1e-200, 1e-170] {
		mut indef_tiny := [scale, 2.0 * scale, 2.0 * scale, scale]
		if mut bad := new_covariance(2, indef_tiny, exact_cfg) {
			bad.destroy()
			unsafe { indef_tiny.free() }
			assert false
		} else {
			expect_err_code(err, err_not_psd)
		}
		unsafe { indef_tiny.free() }
	}
	mut pd_huge := [2e200, 1e200, 1e200, 2e200]
	defer {
		unsafe { pd_huge.free() }
	}
	mut cov_huge := new_covariance(2, pd_huge, exact_cfg)!
	cov_huge.destroy()

	mut rank1_max := [math.max_f64, math.max_f64, math.max_f64, math.max_f64]
	defer {
		unsafe { rank1_max.free() }
	}
	mut cov_max := new_covariance(2, rank1_max, exact_cfg)!
	defer {
		cov_max.destroy()
	}
	check_cov_is_pd(cov_max, false)!
}

fn test_numerical_hardening_extremes_and_cancellation() ! {
	exact_cfg := CovarianceConfig{}
	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}

	// 1. Pivoted Cholesky Schur update at extreme scales
	check_extreme_scale_covariances(exact_cfg)!

	// 2. Cancellation-aware Cholesky singularity detection
	check_hardening_covariance_cancellation(exact_cfg, cfg)!

	// 3-6. Fusion, scaling, propagation, mahalanobis norm
	check_hardening_fusion_and_propagation(exact_cfg)!

	// 7. Interval.half_width subnormal & outward-rounded enclosures
	p := 5e-324
	iv_sub := new_interval(-p, p)!
	assert iv_sub.half_width()! == p

	big := f64(u64(1) << 60)
	iv_big := from_center_half_width(big, 1.0)!
	assert iv_big.lower() < big && iv_big.upper() > big

	eps_half := math.ldexp(1.0, -53)
	iv_one := new_interval(1.0, 1.0)!
	iv_eps := new_interval(eps_half, eps_half)!
	iv_sum := iv_one.add(iv_eps)!
	assert iv_sum.lower() == 1.0
	assert iv_sum.upper() == 1.0 + math.ldexp(1.0, -52)
}

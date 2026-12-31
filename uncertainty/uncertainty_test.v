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

fn test_gaussian_fusion_at_max_dimension_with_shifted_mean_overlap() ! {
	dim := max_covariance_dim
	mut cov := new_isotropic_covariance(dim, 2.0)!
	defer {
		cov.destroy()
	}
	mut shared_mean := []f64{len: dim + 1, init: f64(index + 1)}
	mean_b := []f64{len: dim, init: 3.0 * f64(index + 1)}
	defer {
		unsafe {
			shared_mean.free()
			mean_b.free()
		}
	}
	mean_a := unsafe { shared_mean[..dim] }
	mut dst := unsafe { shared_mean[1..] }
	mut fused := fuse_covariance_gaussian_into(mean_a, cov, mean_b, cov, mut dst,
		CovarianceConfig{})!
	defer {
		fused.destroy()
	}
	assert shared_mean[0] == 1.0
	assert fused.dim() == dim
	for i in 0 .. dim {
		assert shared_mean[i + 1] == 2.0 * f64(i + 1)
		assert fused.at(i, i)! == 1.0
	}
	assert fused.at(0, dim - 1)! == 0.0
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

fn test_hardening_interval_add_sub_twosum_overflow() ! {
	// Bug #1: Knuth TwoSum overflow in add_down/add_up when |a| < |b| near +/-max_f64.
	// Exact sum of -1.5*ULP(max_f64) + max_f64 = max_f64 - 1.5*ULP; nearest-even rounds UP
	// to max_f64 - 1*ULP, so outward-rounded lower bound MUST step down to max_f64 - 2*ULP.
	half_ulp := math.ldexp(1.0, 970)
	ulp_max := math.ldexp(1.0, 971)
	iv_neg_shift := new_interval(-3.0 * half_ulp, -3.0 * half_ulp)!
	iv_max := new_interval(math.max_f64, math.max_f64)!
	sum_hi := iv_neg_shift.add(iv_max)!
	assert sum_hi.lower() == math.max_f64 - 2.0 * ulp_max
	assert sum_hi.upper() == math.max_f64 - ulp_max

	// Symmetric upper-bound witness via add and sub: +1.5*ULP - max_f64 = -(max_f64 - 1.5*ULP),
	// nearest-even rounds DOWN to -(max_f64 - 1*ULP), so upper bound MUST step up to -(max_f64 - 2*ULP).
	iv_pos_shift := new_interval(3.0 * half_ulp, 3.0 * half_ulp)!
	iv_neg_max := new_interval(-math.max_f64, -math.max_f64)!
	sum_lo := iv_pos_shift.add(iv_neg_max)!
	assert sum_lo.lower() == -(math.max_f64 - ulp_max)
	assert sum_lo.upper() == -(math.max_f64 - 2.0 * ulp_max)

	diff_lo := iv_pos_shift.sub(iv_max)!
	assert diff_lo.lower() == -(math.max_f64 - ulp_max)
	assert diff_lo.upper() == -(math.max_f64 - 2.0 * ulp_max)
}

fn test_hardening_interval_scale_subnormal_underflow() ! {
	// Bug #2: mul_down/mul_up subnormal underflow in Interval.scale.
	min_sub := math.f64_from_bits(u64(1))
	// Total product underflow: [1e-200, 2e-200] * 1e-200 = [1e-400, 2e-400] must enclose > 0
	iv_tiny_pos := new_interval(1e-200, 2e-200)!
	s_tiny_pos := iv_tiny_pos.scale(1e-200)!
	assert s_tiny_pos.lower() == 0.0
	assert s_tiny_pos.upper() == min_sub

	iv_tiny_neg := new_interval(-2e-200, -1e-200)!
	s_tiny_neg := iv_tiny_neg.scale(1e-200)!
	assert s_tiny_neg.lower() == -min_sub
	assert s_tiny_neg.upper() == 0.0

	// Subnormal fma residual underflow: 5*min_sub*0.5 = 2.5*min_sub -> [2*min_sub, 3*min_sub]
	iv_5sub := new_interval(5.0 * min_sub, 5.0 * min_sub)!
	s_5sub := iv_5sub.scale(0.5)!
	assert s_5sub.lower() == 2.0 * min_sub
	assert s_5sub.upper() == 3.0 * min_sub

	// 3*min_sub*0.5 = 1.5*min_sub -> [1*min_sub, 2*min_sub]
	iv_3sub := new_interval(3.0 * min_sub, 3.0 * min_sub)!
	s_3sub := iv_3sub.scale(0.5)!
	assert s_3sub.lower() == min_sub
	assert s_3sub.upper() == 2.0 * min_sub
}

fn test_hardening_scalar_fusion_convexity_and_max_f64() ! {
	// Bug #3: fuse_scalar_gaussian convexity & non-overflow when q < 1.0536e-8 (fl(1 + q^2) == 1.0).
	fm_cvx, fs_cvx := fuse_scalar_gaussian(1.5, 1.0, 1.4, 9.53e7)!
	assert fm_cvx >= 1.4 && fm_cvx <= 1.5
	assert fs_cvx > 0.0 && fs_cvx <= 1.0
	fm_cvx_rev, fs_cvx_rev := fuse_scalar_gaussian(1.4, 9.53e7, 1.5, 1.0)!
	assert math.f64_bits(fm_cvx) == math.f64_bits(fm_cvx_rev)
	assert math.f64_bits(fs_cvx) == math.f64_bits(fs_cvx_rev)

	fm_max, fs_max := fuse_scalar_gaussian(math.max_f64, 1.0, math.max_f64 * 0.99, 9.53e7)!
	assert math.is_finite(fm_max)
	assert fm_max >= math.max_f64 * 0.99 && fm_max <= math.max_f64
	assert fs_max > 0.0 && fs_max <= 1.0

	// Equal-std bit-exact commutativity including opposite-sign extremes
	fm_eq1, fs_eq1 := fuse_scalar_gaussian(-math.max_f64, 2.0, math.max_f64, 2.0)!
	fm_eq2, fs_eq2 := fuse_scalar_gaussian(math.max_f64, 2.0, -math.max_f64, 2.0)!
	assert fm_eq1 == 0.0 && fm_eq2 == 0.0
	assert math.f64_bits(fs_eq1) == math.f64_bits(fs_eq2)
}

fn test_hardening_covariance_scale_linear_subnormal_psd() ! {
	// Bug #4: Covariance.scale_linear must never return a non-PSD / Cauchy-Schwarz-violating matrix
	// under extreme subnormal downscaling.
	exact_cfg := CovarianceConfig{}
	mut m_zero_diag := [1.0, 2.01, 2.01, 4.05]
	defer {
		unsafe { m_zero_diag.free() }
	}
	mut c_zd := new_covariance(2, m_zero_diag, exact_cfg)!
	defer {
		c_zd.destroy()
	}
	if mut bad_sc := c_zd.scale_linear(math.ldexp(1.0, -538)) {
		bad_sc.destroy()
		assert false
	} else {
		expect_err_code(err, err_overflow)
	}

	mut m_indef := [1.0, 1.51, 1.51, 2.30]
	defer {
		unsafe { m_indef.free() }
	}
	mut c_indef := new_covariance(2, m_indef, exact_cfg)!
	defer {
		c_indef.destroy()
	}
	if mut bad_sc2 := c_indef.scale_linear(math.ldexp(1.0, -537)) {
		bad_sc2.destroy()
		assert false
	} else {
		expect_err_code(err, err_overflow)
	}

	// Valid diagonal subnormal scaling remains PSD and succeeds
	mut d_sub := [4.0, 9.0]
	defer {
		unsafe { d_sub.free() }
	}
	mut c_dsub := new_diagonal_covariance(d_sub)!
	defer {
		c_dsub.destroy()
	}
	mut sc_ok := c_dsub.scale_linear(math.ldexp(1.0, -537))!
	defer {
		sc_ok.destroy()
	}
	min_sub := math.f64_from_bits(u64(1))
	assert sc_ok.at(0, 0)! == 4.0 * min_sub
	assert sc_ok.at(1, 1)! == 9.0 * min_sub
}

fn check_scale_linear_exact_psd(c Covariance, factor f64, exact_cfg CovarianceConfig) ! {
	mut sc := c.scale_linear(factor)!
	defer {
		sc.destroy()
	}
	mut buf := []f64{len: 4, cap: 4}
	defer {
		unsafe { buf.free() }
	}
	sc.copy_into(mut buf)!
	mut reval := new_covariance(2, buf, exact_cfg)!
	reval.destroy()
}

fn test_hardening_round2_covariance_psd_scalar_fusion_and_subnormal_rounding() ! {
	exact_cfg := CovarianceConfig{}
	min_sub := math.f64_from_bits(u64(1))

	// Adv #2: indefinite subnormal u*[[1,2],[2,3]] (det = -u^2) MUST be rejected by new_covariance
	// AND by scale_linear on [[1,1.6],[1.6,3]] * (2^-537)^2.
	mut sub_indef := [min_sub, 2.0 * min_sub, 2.0 * min_sub, 3.0 * min_sub]
	defer {
		unsafe { sub_indef.free() }
	}
	if mut bad_sub := new_covariance(2, sub_indef, exact_cfg) {
		bad_sub.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}

	mut m16 := [1.0, 1.6, 1.6, 3.0]
	defer {
		unsafe { m16.free() }
	}
	mut c16 := new_covariance(2, m16, exact_cfg)!
	defer {
		c16.destroy()
	}
	if mut bad_16 := c16.scale_linear(math.ldexp(1.0, -537)) {
		bad_16.destroy()
		assert false
	} else {
		expect_err_code(err, err_overflow)
	}

	// Adv #3 & Rev M1a: normal-range rank-1 scaling & addition preserve exact PSD
	mut r1_139 := [1.0, 3.0, 3.0, 9.0]
	defer {
		unsafe { r1_139.free() }
	}
	mut c_139 := new_covariance(2, r1_139, exact_cfg)!
	defer {
		c_139.destroy()
	}
	factors := [0.1, 0.1274, 0.1822, 0.1959]!
	for factor in factors {
		check_scale_linear_exact_psd(c_139, factor, exact_cfg)!
	}
	mut small_r1 := c_139.scale_linear(math.sqrt(3.0 * math.ldexp(1.0, -55)))!
	defer {
		small_r1.destroy()
	}
	mut sum_r1 := c_139.add(small_r1)!
	defer {
		sum_r1.destroy()
	}
	mut sum_buf := []f64{len: 4, cap: 4}
	defer {
		unsafe { sum_buf.free() }
	}
	sum_r1.copy_into(mut sum_buf)!
	mut sum_reval := new_covariance(2, sum_buf, exact_cfg)!
	sum_reval.destroy()

	// Rev M1b: tolerant covariance built with psd_tol > 0 scales consistently across magnitudes
	tol_cfg := CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 1e-9
	}
	mut m_tol := [1.0, 1.0 + 1e-10, 1.0 + 1e-10, 1.0]
	defer {
		unsafe { m_tol.free() }
	}
	mut c_tol := new_covariance(2, m_tol, tol_cfg)!
	defer {
		c_tol.destroy()
	}
	mut c_tol_500 := c_tol.scale_linear(math.ldexp(1.0, -500))!
	c_tol_500.destroy()
	mut c_tol_515 := c_tol.scale_linear(math.ldexp(1.0, -515))!
	c_tol_515.destroy()

	// Adv #6 & Adv #13: fuse_scalar_gaussian cancellation precision, opposite extremes, +0.0 canon
	fm_can, fs_can := fuse_scalar_gaussian(math.ldexp(1.0, 1000), 1.0, -9.0 * math.ldexp(1.0,
		1000), 3.0)!
	assert fm_can == 0.0
	assert fs_can > 0.0

	eps := math.ldexp(1.0, -52)
	fm_opp, _ := fuse_scalar_gaussian(math.max_f64, 1.0, -math.max_f64, 1.0 + eps)!
	exp_opp := 3.9916806190694387e292
	assert math.abs(fm_opp - exp_opp) / exp_opp < 1e-14

	// Rev L4: unequal std opposite extremes
	fm_un_opp, _ := fuse_scalar_gaussian(-math.max_f64, 1.0, math.max_f64, 3.0)!
	exp_un_opp := -0.8 * math.max_f64
	assert math.abs(fm_un_opp - exp_un_opp) / math.abs(exp_un_opp) < 1e-14

	// Signed-zero bit-exact commutativity
	neg_z := math.copysign(0.0, -1.0)
	fz1, _ := fuse_scalar_gaussian(neg_z, 1.0, 0.0, 2.0)!
	fz2, _ := fuse_scalar_gaussian(0.0, 2.0, neg_z, 1.0)!
	assert math.f64_bits(fz1) == math.f64_bits(0.0)
	assert math.f64_bits(fz2) == math.f64_bits(0.0)

	// Adv #10: single-rounded subnormal mul3_scaled preserves min_sub (no false underflow to 0)
	mut c_sub1 := new_isotropic_covariance(1, 1.1250000000000002)!
	defer {
		c_sub1.destroy()
	}
	mut c_sub1_sc := c_sub1.scale_linear((2.0 / 3.0) * math.ldexp(1.0, -537))!
	defer {
		c_sub1_sc.destroy()
	}
	assert c_sub1_sc.at(0, 0)! == min_sub

	// Rev L1: positive std_dev / 1x1 variance collapsing to 0.0 fails closed with err_overflow
	mut u_tiny := from_std_dev(1e-200)!
	defer {
		u_tiny.destroy()
	}
	if mut bad_u := u_tiny.scale_linear(1e-200) {
		bad_u.destroy()
		assert false
	} else {
		expect_err_code(err, err_overflow)
	}
	mut c_tiny1 := new_isotropic_covariance(1, 1e-200)!
	defer {
		c_tiny1.destroy()
	}
	if mut bad_c1 := c_tiny1.scale_linear(1e-100) {
		bad_c1.destroy()
		assert false
	} else {
		expect_err_code(err, err_overflow)
	}
}

fn test_hardening_round3_bareiss_psd_159bit_fusion_and_isolated_subnormals() ! {
	exact_cfg := CovarianceConfig{}
	min_sub := math.f64_from_bits(u64(1))
	eps := math.ldexp(1.0, -52)

	// Rev-R2 H1a: valid PSD with mixed subnormal and large normal diagonals MUST be accepted
	mut m_h1a := [1e-320, 1e-158, 1e-158, 1e6]
	defer {
		unsafe { m_h1a.free() }
	}
	mut c_h1a := new_covariance(2, m_h1a, exact_cfg)!
	c_h1a.destroy()

	// Rev-R2 H1b: indefinite 3x3 hex matrix MUST be rejected
	f_h1b := [
		math.f64_from_bits(u64(0x5f30000000000000)),
		math.f64_from_bits(u64(0xe058bf3c00000000)),
		math.f64_from_bits(u64(0x8000000000048000)),
		math.f64_from_bits(u64(0xe058bf3c00000000)),
		math.f64_from_bits(u64(0x61832350d4b08000)),
		math.f64_from_bits(u64(0x8000000000038000)),
		math.f64_from_bits(u64(0x8000000000048000)),
		math.f64_from_bits(u64(0x8000000000038000)),
		math.f64_from_bits(u64(0x0000000000010000)),
	]
	defer {
		unsafe { f_h1b.free() }
	}
	if mut bad_h1b := new_covariance(3, f_h1b, exact_cfg) {
		bad_h1b.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}

	// Adv-R2 #2a/b: extreme 2x2 indefinite rejected, extreme rank-1 PSD accepted
	mut m_adv2a := [math.ldexp(1.0, 1022), 1.25 * math.ldexp(1.0, 485), 1.25 * math.ldexp(1.0, 485),
		1.5 * math.ldexp(1.0, -52)]
	defer {
		unsafe { m_adv2a.free() }
	}
	if mut bad2a := new_covariance(2, m_adv2a, exact_cfg) {
		bad2a.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}
	mut m_adv2b := [math.ldexp(1.0, 1022), math.ldexp(1.0, -26), math.ldexp(1.0, -26), min_sub]
	defer {
		unsafe { m_adv2b.free() }
	}
	mut c_adv2b := new_covariance(2, m_adv2b, exact_cfg)!
	c_adv2b.destroy()

	// Adv-R2 #3a/b/c/d: delta=2^-30 indefinite rejected; valid rank-2 [[1,1,3],[1,2,4],[3,4,10]] accepted;
	// 3x3 scale_linear(0.1) and A.add(B) preserve exact PSD.
	d30 := math.ldexp(1.0, -30)
	mut m_d30 := [1.0, d30, 0.0, d30, 1.0, 1.0, 0.0, 1.0, 1.0]
	defer {
		unsafe { m_d30.free() }
	}
	if mut bad_d30 := new_covariance(3, m_d30, exact_cfg) {
		bad_d30.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}
	mut m_r2 := [1.0, 1.0, 3.0, 1.0, 2.0, 4.0, 3.0, 4.0, 10.0]
	defer {
		unsafe { m_r2.free() }
	}
	mut c_r2 := new_covariance(3, m_r2, exact_cfg)!
	c_r2.destroy()

	mut m_3c := [1.0, 3.0, 6.0, 3.0, 10.0, 19.0, 6.0, 19.0, 37.0]
	defer {
		unsafe { m_3c.free() }
	}
	mut c_3c := new_covariance(3, m_3c, exact_cfg)!
	defer {
		c_3c.destroy()
	}
	mut sc_3c := c_3c.scale_linear(0.1)!
	defer {
		sc_3c.destroy()
	}
	mut buf_3c := []f64{len: 9, cap: 9}
	defer {
		unsafe { buf_3c.free() }
	}
	sc_3c.copy_into(mut buf_3c)!
	mut reval_3c := new_covariance(3, buf_3c, exact_cfg)!
	reval_3c.destroy()

	mut m_3d := [1.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 5.0]
	defer {
		unsafe { m_3d.free() }
	}
	mut c_3da := new_covariance(3, m_3d, exact_cfg)!
	defer {
		c_3da.destroy()
	}
	mut c_3db := c_3da.scale_linear(0.7)!
	defer {
		c_3db.destroy()
	}
	mut c_3dsum := c_3da.add(c_3db)!
	defer {
		c_3dsum.destroy()
	}
	mut buf_3d := []f64{len: 9, cap: 9}
	defer {
		unsafe { buf_3d.free() }
	}
	c_3dsum.copy_into(mut buf_3d)!
	mut reval_3d := new_covariance(3, buf_3d, exact_cfg)!
	reval_3d.destroy()

	// Adv-R2 #8: unrelated subnormal block does not block normal-block diagonal repair
	mut m_blk := [1.0, 3.0, 0.0, 3.0, 9.0, 0.0, 0.0, 0.0, math.ldexp(1.0, -1022)]
	defer {
		unsafe { m_blk.free() }
	}
	mut c_blk := new_covariance(3, m_blk, exact_cfg)!
	defer {
		c_blk.destroy()
	}
	mut sc_blk := c_blk.scale_linear(0.1822)!
	sc_blk.destroy()

	// Adv-R2 #11: huge psd_tol metadata on 1x1 covariance does not cause spurious overflow on add/scale
	mut m_one := [1.0]
	defer {
		unsafe { m_one.free() }
	}
	mut c_one_tol := new_covariance(1, m_one, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: math.ldexp(1.0, 1023)
	})!
	defer {
		c_one_tol.destroy()
	}
	mut c_one_add := c_one_tol.add(c_one_tol)!
	assert c_one_add.at(0, 0)! == 2.0
	c_one_add.destroy()
	mut c_one_sc := c_one_tol.scale_linear(2.0)!
	assert c_one_sc.at(0, 0)! == 4.0
	c_one_sc.destroy()

	// Adv-R2 #5: 159-bit triple-product cancellation in fuse_scalar_gaussian
	m_1000 := math.ldexp(1.0, 1000)
	fm_159, _ := fuse_scalar_gaussian(m_1000, 1.0 + eps, -m_1000 * (1.0 + 4.0 * eps),
		1.0 + 3.0 * eps)!
	exp_159 := -2.3460990090014667e254
	assert math.abs(fm_159 - exp_159) / math.abs(exp_159) < 1e-14

	// Rev-R2 L1: exact 159-bit single-rounded mul3_scaled
	got_m3 := mul3_scaled(math.f64_from_bits(u64(0x3fffffffffffffff)), 1.0 + eps, 1.0 + eps)
	assert math.f64_bits(got_m3) == u64(0x4000000000000001)

	// Rev-R3 H1: exact BigInt Bareiss accepts valid 4x4 Gram + 3x3 rank-2 and rejects indefinite 4x4
	mut rev3_w1 := [
		106.0 * (1.0 + eps),
		81.0,
		-15.0,
		52.0,
		81.0,
		97.0,
		-27.0,
		-4.0,
		-15.0,
		-27.0,
		9.0,
		12.0,
		52.0,
		-4.0,
		12.0,
		80.0,
	]
	defer {
		unsafe { rev3_w1.free() }
	}
	mut c_r3w1 := new_covariance(4, rev3_w1, exact_cfg)!
	c_r3w1.destroy()

	mut rev3_w2 := [
		math.f64_from_bits(u64(0x42913ff2e934a800)),
		math.f64_from_bits(u64(0x4158eb7400000000)),
		-math.f64_from_bits(u64(0x42489c978b798000)),
		math.f64_from_bits(u64(0x4158eb7400000000)),
		10.0,
		-math.f64_from_bits(u64(0x412b67a200000000)),
		-math.f64_from_bits(u64(0x42489c978b798000)),
		-math.f64_from_bits(u64(0x412b67a200000000)),
		math.f64_from_bits(u64(0x4255fa0555484000)),
	]
	defer {
		unsafe { rev3_w2.free() }
	}
	mut c_r3w2 := new_covariance(3, rev3_w2, exact_cfg)!
	c_r3w2.destroy()

	mut rev3_w3 := [
		math.f64_from_bits(u64(0x4340000008000002)),
		math.f64_from_bits(u64(0x41b0000005000001)),
		math.f64_from_bits(u64(0x41b0000005000000)),
		math.f64_from_bits(u64(0x4330000014000004)),
		math.f64_from_bits(u64(0x41b0000005000001)),
		math.f64_from_bits(u64(0x433000000800000a)),
		math.f64_from_bits(u64(0x433000000800000a)),
		math.f64_from_bits(u64(0x41a8000006000000)),
		math.f64_from_bits(u64(0x41b0000005000000)),
		math.f64_from_bits(u64(0x433000000800000a)),
		math.f64_from_bits(u64(0x433000000800000a)),
		math.f64_from_bits(u64(0x41a8000006000000)),
		math.f64_from_bits(u64(0x4330000014000004)),
		math.f64_from_bits(u64(0x41a8000006000000)),
		math.f64_from_bits(u64(0x41a8000006000000)),
		math.f64_from_bits(u64(0x433000000800000a)),
	]
	defer {
		unsafe { rev3_w3.free() }
	}
	if mut bad_r3w3 := new_covariance(4, rev3_w3, exact_cfg) {
		bad_r3w3.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}

	// Rev-R3 L2: exact 0.5-ULP nearest-even rounding in fuse_scalar_gaussian
	fm_l2, _ := fuse_scalar_gaussian(-math.ldexp(1.0, 1004), 8.0 * (1.0 - math.ldexp(1.0, -53)),
		min_sub, 8.0)!
	assert math.f64_bits(fm_l2) == math.f64_bits(-math.f64_from_bits(u64(0x7ea0000000000001)))

	// Rev-R4 H1: indefinite 4x4 with exact 4th pivot -3e-16 MUST be rejected (Rump certificate blocks false accept)
	mut rev4_h1 := [
		1.0,
		math.f64_from_bits(u64(0x3fe34c415f381d79)),
		math.f64_from_bits(u64(0x3fe29325593ff3df)),
		math.f64_from_bits(u64(0x3fe30743f4aedd02)),
		math.f64_from_bits(u64(0x3fe34c415f381d79)),
		math.f64_from_bits(u64(0x3fd74686b038f2f6)),
		math.f64_from_bits(u64(0x3fd667432f3194a1)),
		math.f64_from_bits(u64(0x3fd6f350f3c507c7)),
		math.f64_from_bits(u64(0x3fe29325593ff3df)),
		math.f64_from_bits(u64(0x3fd667432f3194a1)),
		math.f64_from_bits(u64(0x3fde4ae04345efcf)),
		math.f64_from_bits(u64(0x3fdbcb42ecc36d58)),
		math.f64_from_bits(u64(0x3fe30743f4aedd02)),
		math.f64_from_bits(u64(0x3fd6f350f3c507c7)),
		math.f64_from_bits(u64(0x3fdbcb42ecc36d58)),
		math.f64_from_bits(u64(0x3fe3cd613e4d24bf)),
	]
	defer {
		unsafe { rev4_h1.free() }
	}
	if mut bad_r4h1 := new_covariance(4, rev4_h1, exact_cfg) {
		bad_r4h1.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}

	// Adv-R4 #1: 5x5 tridiagonal [1, 1, M^2+1, M^2+1, M^2+1], off [2^-60, M, M, M], M=2^24 (det < 0)
	m24 := math.ldexp(1.0, 24)
	m24_sq := m24 * m24 + 1.0
	t60 := math.ldexp(1.0, -60)
	mut adv4_1 := [
		1.0,
		t60,
		0.0,
		0.0,
		0.0,
		t60,
		1.0,
		m24,
		0.0,
		0.0,
		0.0,
		m24,
		m24_sq,
		m24,
		0.0,
		0.0,
		0.0,
		m24,
		m24_sq,
		m24,
		0.0,
		0.0,
		0.0,
		m24,
		m24_sq,
	]
	defer {
		unsafe { adv4_1.free() }
	}
	if mut bad_a41 := new_covariance(5, adv4_1, exact_cfg) {
		bad_a41.destroy()
		assert false
	} else {
		expect_err_code(err, err_not_psd)
	}

	// Rev-R4 M2: 64x64 singular 2x2 block + 62x62 2^1000 diagonal + subnormal off-diagonals
	// completes in milliseconds via connected-component + Rump decomposition (not minutes!).
	mut m64_m2 := []f64{len: 64 * 64, cap: 64 * 64}
	defer {
		unsafe { m64_m2.free() }
	}
	d1000 := math.ldexp(1.0, 1000)
	m64_m2[0] = d1000
	m64_m2[1] = d1000
	m64_m2[64] = d1000
	m64_m2[65] = d1000
	for i := 2; i < 64; i++ {
		m64_m2[i * 64 + i] = d1000
		for j := i + 1; j < 64; j++ {
			m64_m2[i * 64 + j] = min_sub
			m64_m2[j * 64 + i] = min_sub
		}
	}
	mut c64_m2 := new_covariance(64, m64_m2, exact_cfg)!
	c64_m2.destroy()
}

fn test_hardening_round6_and_round7_psd_and_strict_pd() ! {
	exact_cfg := CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	}
	d1000 := math.ldexp(1.0, 1000)
	min_sub := math.f64_from_bits(u64(1))
	c_tiny := math.ldexp(1.0, -1000)

	// Adv-R5 #6: 64x64 sign-opposite rows (row 1 == -row 0 except diagonal) deduplicated cleanly
	mut m64_neg := []f64{len: 64 * 64, cap: 64 * 64}
	defer {
		unsafe { m64_neg.free() }
	}
	for i := 0; i < 64; i++ {
		m64_neg[i * 64 + i] = d1000
		for j := i + 1; j < 64; j++ {
			m64_neg[i * 64 + j] = min_sub
			m64_neg[j * 64 + i] = min_sub
		}
	}
	m64_neg[1] = -d1000
	m64_neg[64] = -d1000
	for j := 2; j < 64; j++ {
		m64_neg[1 * 64 + j] = -m64_neg[j]
		m64_neg[j * 64 + 1] = -m64_neg[j]
	}
	mut c64_neg := new_covariance(64, m64_neg, exact_cfg)!
	c64_neg.destroy()

	// Rev-R5 MEDIUM: 64x64 rank-2 3x3 core [[1,0,1],[0,1,1],[1,1,2]] coupled to 61 nodes by 2^-1000
	// (row 2 = row 0 + row 1 across all 64 columns), deflated via exact nullspace M*u == 0.
	mut m64_r5 := []f64{len: 64 * 64, cap: 64 * 64}
	defer {
		unsafe { m64_r5.free() }
	}
	m64_r5[0 * 64 + 0] = 1.0
	m64_r5[1 * 64 + 1] = 1.0
	m64_r5[0 * 64 + 2] = 1.0
	m64_r5[2 * 64 + 0] = 1.0
	m64_r5[1 * 64 + 2] = 1.0
	m64_r5[2 * 64 + 1] = 1.0
	m64_r5[2 * 64 + 2] = 2.0
	for i := 3; i < 64; i++ {
		m64_r5[i * 64 + i] = 1.0
		m64_r5[0 * 64 + i] = c_tiny
		m64_r5[i * 64 + 0] = c_tiny
		m64_r5[1 * 64 + i] = c_tiny
		m64_r5[i * 64 + 1] = c_tiny
		m64_r5[2 * 64 + i] = 2.0 * c_tiny
		m64_r5[i * 64 + 2] = 2.0 * c_tiny
		for j := i + 1; j < 64; j++ {
			m64_r5[i * 64 + j] = c_tiny
			m64_r5[j * 64 + i] = c_tiny
		}
	}
	mut c64_r5 := new_covariance(64, m64_r5, exact_cfg)!
	c64_r5.destroy()

	// Rev-R6 MEDIUM-1: non-dyadic nullvector (3, 1, -1, 0, ...) on 64x64 core [[1,0,3],[0,1,1],[3,1,10]]
	// coupled to 61 nodes by c = 2^-1000 -> deflated via CF rationalization without Bareiss cliff.
	mut m64_r6 := []f64{len: 64 * 64, cap: 64 * 64}
	defer {
		unsafe { m64_r6.free() }
	}
	m64_r6[0 * 64 + 0] = 1.0
	m64_r6[1 * 64 + 1] = 1.0
	m64_r6[0 * 64 + 2] = 3.0
	m64_r6[2 * 64 + 0] = 3.0
	m64_r6[1 * 64 + 2] = 1.0
	m64_r6[2 * 64 + 1] = 1.0
	m64_r6[2 * 64 + 2] = 10.0
	for i := 3; i < 64; i++ {
		m64_r6[i * 64 + i] = 1.0
		m64_r6[0 * 64 + i] = c_tiny
		m64_r6[i * 64 + 0] = c_tiny
		m64_r6[1 * 64 + i] = c_tiny
		m64_r6[i * 64 + 1] = c_tiny
		m64_r6[2 * 64 + i] = 4.0 * c_tiny
		m64_r6[i * 64 + 2] = 4.0 * c_tiny
		for j := i + 1; j < 64; j++ {
			m64_r6[i * 64 + j] = c_tiny
			m64_r6[j * 64 + i] = c_tiny
		}
	}
	mut c64_r6 := new_covariance(64, m64_r6, exact_cfg)!
	c64_r6.destroy()

	// Adv-R6 MEDIUM #3: 64x64 H=2^1018, p=2^-1074, core H*[[1,0,3],[0,1,3],[3,3,18]]
	// (nullvector [-3,-3,1,0,...]), cross [p,-p,0], remaining 61x61 H*(I + 11^T).
	h1018 := math.ldexp(1.0, 1018)
	mut m64_a63 := []f64{len: 64 * 64, cap: 64 * 64}
	defer {
		unsafe { m64_a63.free() }
	}
	m64_a63[0 * 64 + 0] = h1018
	m64_a63[1 * 64 + 1] = h1018
	m64_a63[0 * 64 + 2] = 3.0 * h1018
	m64_a63[2 * 64 + 0] = 3.0 * h1018
	m64_a63[1 * 64 + 2] = 3.0 * h1018
	m64_a63[2 * 64 + 1] = 3.0 * h1018
	m64_a63[2 * 64 + 2] = 18.0 * h1018
	for i := 3; i < 64; i++ {
		m64_a63[i * 64 + i] = 2.0 * h1018
		m64_a63[0 * 64 + i] = min_sub
		m64_a63[i * 64 + 0] = min_sub
		m64_a63[1 * 64 + i] = -min_sub
		m64_a63[i * 64 + 1] = -min_sub
		for j := i + 1; j < 64; j++ {
			m64_a63[i * 64 + j] = h1018
			m64_a63[j * 64 + i] = h1018
		}
	}
	mut c64_a63 := new_covariance(64, m64_a63, exact_cfg)!
	c64_a63.destroy()
}

fn test_polish_subnormal_cholesky_mahalanobis() ! {
	// Adv-R7 HIGH #2: u = 2^-1074, cov = u * [[2, 1], [1, 1]], residual = [0, 2^-537].
	// Unscaled f64 Cholesky underflowed L[1,0]^2 = 2^-1075 -> 0.0 giving mahalanobis_sq = 1.0
	// instead of exact 2.0.
	u := math.f64_from_bits(u64(1))
	mat := [2.0 * u, u, u, u]
	res := [0.0, math.ldexp(1.0, -537)]
	defer {
		unsafe {
			mat.free()
			res.free()
		}
	}
	mut cov := new_covariance(2, mat, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov.destroy()
	}
	d2 := cov.mahalanobis_sq(res)!
	assert math.abs(d2 - 2.0) < 1e-12
	d := cov.mahalanobis(res)!
	assert math.abs(d - math.sqrt(2.0)) < 1e-12
	mut fac := cholesky_from_covariance(cov)!
	defer {
		fac.destroy()
	}
	d2_fac := fac.mahalanobis_sq(res)!
	assert math.abs(d2_fac - 2.0) < 1e-12
}

fn test_polish_dd_pivot_amplification_6x6_bidiagonal() ! {
	// Adv-R7 HIGH #3: A = 6 * B * B^T where B is 6x6 unit lower bidiagonal with subdiag 65536
	// and residual e_6 = [0,0,0,0,0,1]. 106-bit DD Cholesky amplified pivot error to L[5,5]~=160529
	// giving mahalanobis_sq ~= 3.88e-11 instead of exact 1/6.
	n := 6
	s := 65536.0
	mut a := []f64{len: n * n, cap: n * n}
	mut e6 := []f64{len: n, cap: n}
	defer {
		unsafe {
			a.free()
			e6.free()
		}
	}
	a[0] = 6.0
	for i := 1; i < n; i++ {
		a[i * n + i] = 6.0 * (s * s + 1.0)
		a[i * n + (i - 1)] = 6.0 * s
		a[(i - 1) * n + i] = 6.0 * s
	}
	e6[n - 1] = 1.0
	mut cov := new_covariance(n, a, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov.destroy()
	}
	exp_sixth := 1.0 / 6.0
	d2 := cov.mahalanobis_sq(e6)!
	assert math.abs(d2 - exp_sixth) < 1e-12
	d := cov.mahalanobis(e6)!
	assert math.abs(d - math.sqrt(exp_sixth)) < 1e-12
	mut fac := cholesky_from_covariance(cov)!
	defer {
		fac.destroy()
	}
	assert math.abs(fac.at(n - 1, n - 1)! - math.sqrt(6.0)) < 1e-12
	d2_fac := fac.mahalanobis_sq(e6)!
	assert math.abs(d2_fac - exp_sixth) < 1e-12

	// Non-power-of-2 subdiagonal s2 = 65537 with cancelling residual r = B * e_1 = [1, 65537, 0, ...]
	s2 := 65537.0
	mut a2 := []f64{len: n * n, cap: n * n}
	mut r2 := []f64{len: n, cap: n}
	defer {
		unsafe {
			a2.free()
			r2.free()
		}
	}
	a2[0] = 6.0
	for i := 1; i < n; i++ {
		a2[i * n + i] = 6.0 * (s2 * s2 + 1.0)
		a2[i * n + (i - 1)] = 6.0 * s2
		a2[(i - 1) * n + i] = 6.0 * s2
	}
	r2[0] = 1.0
	r2[1] = s2
	mut cov2 := new_covariance(n, a2, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov2.destroy()
	}
	d2_r2 := cov2.mahalanobis_sq(r2)!
	assert math.abs(d2_r2 - exp_sixth) < 1e-15

	// Adv-R1 #1 & Rev-R1 M3: CholeskyFactor from Bareiss-escalated covariance must agree
	// bit-for-bit with Covariance on both cancelling residuals (B * e_1) and range residuals (A[:,3]).
	mut fac2 := cholesky_from_covariance(cov2)!
	defer {
		fac2.destroy()
	}
	d2_fac2_r2 := fac2.mahalanobis_sq(r2)!
	assert math.f64_bits(d2_fac2_r2) == math.f64_bits(d2_r2)
	mut col3 := []f64{len: n, cap: n}
	defer {
		unsafe { col3.free() }
	}
	for i := 0; i < n; i++ {
		col3[i] = a2[i * n + 3]
	}
	d2_cov2_col3 := cov2.mahalanobis_sq(col3)!
	d2_fac2_col3 := fac2.mahalanobis_sq(col3)!
	assert math.abs(d2_cov2_col3 - a2[3 * n + 3]) / a2[3 * n + 3] < 1e-15
	assert math.f64_bits(d2_fac2_col3) == math.f64_bits(d2_cov2_col3)

	// Rev-R1 M3 counterexample 2: n=12, subdiag 255, r = A[:,4] -> exact A[4,4] = 390156 on both paths.
	n12 := 12
	s12 := 255.0
	mut a12 := []f64{len: n12 * n12, cap: n12 * n12}
	mut col4 := []f64{len: n12, cap: n12}
	defer {
		unsafe {
			a12.free()
			col4.free()
		}
	}
	a12[0] = 6.0
	for i := 1; i < n12; i++ {
		a12[i * n12 + i] = 6.0 * (s12 * s12 + 1.0)
		a12[i * n12 + (i - 1)] = 6.0 * s12
		a12[(i - 1) * n12 + i] = 6.0 * s12
	}
	for i := 0; i < n12; i++ {
		col4[i] = a12[i * n12 + 4]
	}
	mut cov12 := new_covariance(n12, a12, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov12.destroy()
	}
	mut fac12 := cholesky_from_covariance(cov12)!
	defer {
		fac12.destroy()
	}
	d2_c12 := cov12.mahalanobis_sq(col4)!
	d2_f12 := fac12.mahalanobis_sq(col4)!
	assert math.abs(d2_c12 - a12[4 * n12 + 4]) / a12[4 * n12 + 4] < 1e-15
	assert math.f64_bits(d2_f12) == math.f64_bits(d2_c12)

	// Adv-R1 #2: 3x3 A = [[6, 1980, 0], [1980, 653406, 1980], [0, 1980, 653406]], r = [0, 0, 1].
	// Fast binary64 Cholesky passed Rump but lost 10 bits of pivot accuracy (0.16666737 vs 1/6).
	a3 := [6.0, 1980.0, 0.0, 1980.0, 653406.0, 1980.0, 0.0, 1980.0, 653406.0]
	r3 := [0.0, 0.0, 1.0]
	defer {
		unsafe {
			a3.free()
			r3.free()
		}
	}
	mut cov3 := new_covariance(3, a3, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov3.destroy()
	}
	d2_3 := cov3.mahalanobis_sq(r3)!
	assert math.abs(d2_3 - exp_sixth) < 1e-15

	// Adv-R2 #5: [[2, 1], [1, 1]] has exact second Schur complement 0.5, so
	// is_positive_definite(0.5) MUST be false (strict > tol), while nextafter(0.5, 0.0) is true.
	check_exact_tol_boundary_2x2()!

	// Rev-R2 HIGH-2: well-conditioned AR(1) rho=0.9 n=64 (cond ~= 361) must stay on fast path
	// and agree closely between Covariance and CholeskyFactor Mahalanobis solves.
	n64 := 64
	mut ar := []f64{len: n64 * n64, cap: n64 * n64}
	mut r64 := []f64{len: n64, cap: n64}
	defer {
		unsafe {
			ar.free()
			r64.free()
		}
	}
	for i := 0; i < n64; i++ {
		r64[i] = if i % 2 == 0 { 1.0 } else { -0.5 }
		for j := 0; j < n64; j++ {
			diff := if i >= j { i - j } else { j - i }
			ar[i * n64 + j] = math.pow(0.9, f64(diff))
		}
	}
	mut cov_ar := new_covariance(n64, ar, CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 0.0
	})!
	defer {
		cov_ar.destroy()
	}
	mut fac_ar := cholesky_from_covariance(cov_ar)!
	defer {
		fac_ar.destroy()
	}
	d2_ar_c := cov_ar.mahalanobis_sq(r64)!
	d2_ar_f := fac_ar.mahalanobis_sq(r64)!
	assert math.abs(d2_ar_c - d2_ar_f) / d2_ar_c < 1e-12
}

fn check_exact_tol_boundary_2x2() ! {
	mat2 := [2.0, 1.0, 1.0, 1.0]
	defer {
		unsafe { mat2.free() }
	}
	mut cov2 := new_covariance(2, mat2, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov2.destroy()
	}
	check_pd_tol_verdict(cov2, 0.5, false)!
	check_pd_tol_verdict(cov2, math.nextafter(0.5, 0.0), true)!
	check_pd_tol_verdict(cov2, math.nextafter(0.5, 1.0), false)!

	// Adv-R3 #2: 5x5 A = 7 * B * B^T (unit lower bidiagonal, subdiag 65537).
	// Every exact Schur pivot is 7 (smallest relative pivot 2.33e-10 > chol_cancel_eps).
	// DD pivot noise must escalate to Bareiss before rejecting -> is_positive_definite(0) == true.
	n5 := 5
	s5 := 65537.0
	mut a5 := []f64{len: n5 * n5, cap: n5 * n5}
	defer {
		unsafe { a5.free() }
	}
	a5[0] = 7.0
	for i := 1; i < n5; i++ {
		a5[i * n5 + i] = 7.0 * (s5 * s5 + 1.0)
		a5[i * n5 + (i - 1)] = 7.0 * s5
		a5[(i - 1) * n5 + i] = 7.0 * s5
	}
	mut cov5 := new_covariance(n5, a5, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov5.destroy()
	}
	check_pd_tol_verdict(cov5, 0.0, true)!
	mut fac5 := cholesky_from_covariance(cov5)!
	defer {
		fac5.destroy()
	}
	assert math.abs(fac5.at(n5 - 1, n5 - 1)! - math.sqrt(7.0)) < 1e-12

	// Adv-R3 #3: 7x7 A = [[4*I_6, c], [c^T, 1.5 + 2^-52]] with c = [1, 1, 2^-26, 2^-26, 2^-26, 2^-26].
	// Exact last Schur pivot is 1.5 + 2^-52 - (0.25 + 0.25 + 4*2^-54) == 1.0,
	// so is_positive_definite(1.0) MUST be false (strict > tol).
	n7 := 7
	mut a7 := []f64{len: n7 * n7, cap: n7 * n7}
	defer {
		unsafe { a7.free() }
	}
	c7 := [1.0, 1.0, math.ldexp(1.0, -26), math.ldexp(1.0, -26), math.ldexp(1.0, -26),
		math.ldexp(1.0, -26)]
	defer {
		unsafe { c7.free() }
	}
	for i := 0; i < 6; i++ {
		a7[i * n7 + i] = 4.0
		a7[i * n7 + 6] = c7[i]
		a7[6 * n7 + i] = c7[i]
	}
	a7[6 * n7 + 6] = 1.5 + math.ldexp(1.0, -52)
	mut cov7 := new_covariance(n7, a7, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov7.destroy()
	}
	check_pd_tol_verdict(cov7, 1.0, false)!
	check_pd_tol_verdict(cov7, math.nextafter(1.0, 0.0), true)!
}

fn check_pd_tol_verdict(cov Covariance, tol f64, expected bool) ! {
	got := cov.is_positive_definite(tol)!
	assert got == expected
}

fn check_singular_64_cov(cov Covariance) ! {
	assert cov.dim() == 64
	pd := cov.is_positive_definite(0.0)!
	assert !pd
}

fn test_polish_psd_nullspace_support_13x13_in_64x64() ! {
	// Adv-R7 MEDIUM #5: connected 64x64 PSD matrix with singular 13x13 leading block
	// H * [[I_12, c], [c^T, c^T c]] (H = 2^975, u = 2^-1074, c_i = 1000003 + 2*i, i = 0..11)
	// coupled to remaining 51 nodes by u while preserving A * [c, -1, 0..] == 0.
	// Must be accepted cleanly without hitting >12s full-64x64 Bareiss cliff.
	n := 64
	h := math.ldexp(1.0, 975)
	u := math.f64_from_bits(u64(1))
	mut m := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { m.free() }
	}
	mut c_sq_sum := 0.0
	for i := 0; i < 12; i++ {
		ci := f64(1000003 + 2 * i)
		m[i * n + i] = h
		m[i * n + 12] = h * ci
		m[12 * n + i] = h * ci
		c_sq_sum += ci * ci
	}
	m[12 * n + 12] = h * c_sq_sum
	// Couple remaining 51 nodes to the 13x13 block via u while keeping nullspace exact:
	// c_0 * u - 1 * (c_0 * u) == 0 on every row r >= 13.
	c0 := 1000003.0
	for r := 13; r < n; r++ {
		m[r * n + r] = 2.0 * h
		m[r * n + 0] = u
		m[0 * n + r] = u
		m[r * n + 12] = c0 * u
		m[12 * n + r] = c0 * u
		for j := r + 1; j < n; j++ {
			m[r * n + j] = h
			m[j * n + r] = h
		}
	}
	mut cov := new_covariance(n, m, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov.destroy()
	}
	check_singular_64_cov(cov)!

	// Exercise exact_nullspace_support_bi directly at support size 13 (> 12) with prime
	// denominator p = 70_000_001 > 2^26 (bypassing both min-entry integer snap and CF snap):
	// core = H * [[p^2 * I_12, p * c], [p * c^T, c^T c]] with nullvector [c_0..c_11, -p].
	p := 70000001.0
	h_p := math.ldexp(1.0, 960)
	mut m2 := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { m2.free() }
	}
	mut c2_sq := 0.0
	for i := 0; i < 12; i++ {
		ci := f64(25000009 + 2 * i)
		m2[i * n + i] = h_p * (p * p)
		m2[i * n + 12] = h_p * (p * ci)
		m2[12 * n + i] = h_p * (p * ci)
		c2_sq += ci * ci
	}
	m2[12 * n + 12] = h_p * c2_sq
	// Preserve exact nullspace A * [c_0..c_11, -p, 0..] == 0 with subnormal cross-coupling:
	// row r >= 13 has m2[r, 0] = p * u, m2[r, 12] = c_0 * u -> c_0 * (p * u) - p * (c_0 * u) == 0.
	c2_0 := 25000009.0
	for r := 13; r < n; r++ {
		m2[r * n + r] = 2.0 * h_p * (p * p)
		m2[r * n + 0] = p * u
		m2[0 * n + r] = p * u
		m2[r * n + 12] = c2_0 * u
		m2[12 * n + r] = c2_0 * u
		for j := r + 1; j < n; j++ {
			m2[r * n + j] = h_p * (p * p)
			m2[j * n + r] = h_p * (p * p)
		}
	}
	mut cov2 := new_covariance(n, m2, CovarianceConfig{
		sym_tol: 0.0
		psd_tol: 0.0
	})!
	defer {
		cov2.destroy()
	}
	check_singular_64_cov(cov2)!
}

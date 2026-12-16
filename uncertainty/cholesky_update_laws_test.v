module uncertainty

import math

struct CholRng {
mut:
	s u64
}

fn (mut r CholRng) next_u64() u64 {
	r.s += 0x9e3779b97f4a7c15
	mut z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

fn (mut r CholRng) next_f64() f64 {
	return f64(r.next_u64() >> 11) * (1.0 / f64(u64(1) << 53))
}

fn chol_frob_rel_residual(f CholeskyFactor, target []f64) !f64 {
	n := f.dim()
	mut diff_sq := 0.0
	mut ref_sq := 0.0
	for i := 0; i < n; i++ {
		// Verify strict upper triangle is exact zero
		for j := i + 1; j < n; j++ {
			assert f.at(i, j)! == 0.0
		}
		assert f.at(i, i)! > 0.0
		for j := 0; j < n; j++ {
			mut s := 0.0
			lim := if i < j { i } else { j }
			for k := 0; k <= lim; k++ {
				s += f.at(i, k)! * f.at(j, k)!
			}
			d := s - target[i * n + j]
			diff_sq += d * d
			t := target[i * n + j]
			ref_sq += t * t
		}
	}
	return math.sqrt(diff_sq) / math.sqrt(ref_sq)
}

// Overflow/underflow-safe scaled Frobenius relative difference ||A - B||_F / ||B||_F.
fn chol_factor_rel_diff(a CholeskyFactor, b CholeskyFactor) !f64 {
	n := a.dim()
	mut max_ref := 0.0
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			ab := math.abs(b.at(i, j)!)
			if ab > max_ref {
				max_ref = ab
			}
		}
	}
	mut diff_sq := 0.0
	mut ref_sq := 0.0
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			da := a.at(i, j)!
			db := b.at(i, j)!
			d := (da - db) / max_ref
			r := db / max_ref
			diff_sq += d * d
			ref_sq += r * r
		}
	}
	return math.sqrt(diff_sq) / math.sqrt(ref_sq)
}

fn check_chol_dim_oracle(d int, mut rng CholRng) ! {
	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}
	mut a := []f64{len: d * d, cap: d * d}
	defer {
		unsafe { a.free() }
	}
	mut p_mat := []f64{len: d * d, cap: d * d}
	defer {
		unsafe { p_mat.free() }
	}
	mut p_up := []f64{len: d * d, cap: d * d}
	defer {
		unsafe { p_up.free() }
	}
	mut p_dn := []f64{len: d * d, cap: d * d}
	defer {
		unsafe { p_dn.free() }
	}
	mut v := []f64{len: d, cap: d}
	defer {
		unsafe { v.free() }
	}
	mut r := []f64{len: d, cap: d}
	defer {
		unsafe { r.free() }
	}
	for i := 0; i < d * d; i++ {
		a[i] = rng.next_f64() - 0.5
	}
	for i := 0; i < d; i++ {
		v[i] = (rng.next_f64() - 0.5) * 0.6
		r[i] = rng.next_f64() - 0.5
		for j := 0; j < d; j++ {
			mut s := 0.0
			for k := 0; k < d; k++ {
				s += a[i * d + k] * a[j * d + k]
			}
			if i == j {
				s += f64(d) * 2.0 + 1.0
			}
			p_mat[i * d + j] = s
		}
	}
	alpha := 1.35
	for i := 0; i < d; i++ {
		for j := 0; j < d; j++ {
			p_up[i * d + j] = p_mat[i * d + j] + alpha * v[i] * v[j]
			p_dn[i * d + j] = p_mat[i * d + j] - alpha * v[i] * v[j]
		}
	}

	mut cov0 := new_covariance(d, p_mat, cfg)!
	defer {
		cov0.destroy()
	}
	mut cov_up_ref := new_covariance(d, p_up, cfg)!
	defer {
		cov_up_ref.destroy()
	}
	mut cov_dn_ref := new_covariance(d, p_dn, cfg)!
	defer {
		cov_dn_ref.destroy()
	}
	mut l0 := cholesky_from_covariance(cov0)!
	defer {
		l0.destroy()
	}
	mut l_up_ref := cholesky_from_covariance(cov_up_ref)!
	defer {
		l_up_ref.destroy()
	}
	mut l_dn_ref := cholesky_from_covariance(cov_dn_ref)!
	defer {
		l_dn_ref.destroy()
	}
	mut l_up := cholesky_rank1_update(l0, alpha, v)!
	defer {
		l_up.destroy()
	}
	mut l_dn := cholesky_rank1_downdate(l0, alpha, v)!
	defer {
		l_dn.destroy()
	}

	assert chol_frob_rel_residual(l_up, p_up)! < 1e-13
	assert chol_frob_rel_residual(l_dn, p_dn)! < 1e-13
	assert chol_factor_rel_diff(l_up, l_up_ref)! < 1e-13
	assert chol_factor_rel_diff(l_dn, l_dn_ref)! < 1e-13

	mut l_ip := l0.clone()
	defer {
		l_ip.destroy()
	}
	l_ip.rank1_update_in_place(alpha, v)!
	assert chol_factor_rel_diff(l_ip, l_up)! < 1e-15
	l_ip.rank1_downdate_in_place(alpha, v)!
	assert chol_factor_rel_diff(l_ip, l0)! < 1e-13

	d2_up := l_up.mahalanobis_sq(r)!
	d2_up_ref := cov_up_ref.mahalanobis_sq(r)!
	assert math.abs(d2_up - d2_up_ref) / (1.0 + d2_up_ref) < 1e-13
	d2_dn := l_dn.mahalanobis_sq(r)!
	d2_dn_ref := cov_dn_ref.mahalanobis_sq(r)!
	assert math.abs(d2_dn - d2_dn_ref) / (1.0 + d2_dn_ref) < 1e-13
}

fn test_law_cholesky_rank1_differential_oracle_dims_1_to_64() ! {
	mut rng := CholRng{
		s: 0x77_2026_c01
	}
	dims := [1, 2, 4, 8, 16, 32, 64]
	defer {
		unsafe { dims.free() }
	}
	for d in dims {
		check_chol_dim_oracle(d, mut rng)!
	}
}

fn check_chol_extreme_scale(sc f64) ! {
	mut cov := new_isotropic_covariance(3, sc)!
	defer {
		cov.destroy()
	}
	mut f := cholesky_from_covariance(cov)!
	defer {
		f.destroy()
	}
	sv := math.sqrt(sc) * 0.25
	v := [sv, -sv, sv * 0.5]
	defer {
		unsafe { v.free() }
	}
	mut f_up := cholesky_rank1_update(f, 1.0, v)!
	defer {
		f_up.destroy()
	}
	mut f_dn := cholesky_rank1_downdate(f_up, 1.0, v)!
	defer {
		f_dn.destroy()
	}
	assert chol_factor_rel_diff(f_dn, f)! < 1e-13
}

fn test_law_cholesky_rank1_extreme_scales_and_ill_conditioned() ! {
	// Extreme scales spanning 1e-300, 1e-150, 1e150, and 1e300 variance via safe_hypot + scaled norm
	scales := [1e-300, 1e-150, 1e-100, 1e100, 1e150, 1e300]
	defer {
		unsafe { scales.free() }
	}
	for sc in scales {
		check_chol_extreme_scale(sc)!
	}

	// Prescribed ill-conditioned SPD matrix (condition number ~1e8):
	// P = diag(1, 1e-4, 1e-8, 1e-2) + symmetric coupling + sparse rank-1 update/downdate
	ill_diag := [1.0, 1e-4, 1e-8, 1e-2]
	sparse_v := [0.0, 5e-3, 0.0, -2e-2]
	r_ill := [0.5, 1e-2, 1e-4, -0.1]
	defer {
		unsafe {
			ill_diag.free()
			sparse_v.free()
			r_ill.free()
		}
	}
	mut cov_ill := new_diagonal_covariance(ill_diag)!
	defer {
		cov_ill.destroy()
	}
	mut l_ill := cholesky_from_covariance(cov_ill)!
	defer {
		l_ill.destroy()
	}
	mut l_ill_up := cholesky_rank1_update(l_ill, 2.0, sparse_v)!
	defer {
		l_ill_up.destroy()
	}
	mut l_ill_rt := cholesky_rank1_downdate(l_ill_up, 2.0, sparse_v)!
	defer {
		l_ill_rt.destroy()
	}
	assert chol_factor_rel_diff(l_ill_rt, l_ill)! < 1e-12
	mut cov_ill_up := l_ill_up.to_covariance(CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	})!
	defer {
		cov_ill_up.destroy()
	}
	d2_fac := l_ill_up.mahalanobis_sq(r_ill)!
	d2_cov := cov_ill_up.mahalanobis_sq(r_ill)!
	assert math.abs(d2_fac - d2_cov) / (1.0 + d2_cov) < 1e-12

	// Sequential multi-step rank-1 updates followed by reverse downdates
	mut cov_seq := new_isotropic_covariance(6, 4.0)!
	defer {
		cov_seq.destroy()
	}
	mut f_orig := cholesky_from_covariance(cov_seq)!
	defer {
		f_orig.destroy()
	}
	mut f_cur := f_orig.clone()
	defer {
		f_cur.destroy()
	}
	mut rng := CholRng{
		s: 0x5e0_c01
	}
	mut vecs := []f64{len: 8 * 6, cap: 8 * 6}
	defer {
		unsafe { vecs.free() }
	}
	for i := 0; i < vecs.len; i++ {
		vecs[i] = (rng.next_f64() - 0.5) * 2.0
	}
	mut v_tmp := []f64{len: 6, cap: 6}
	defer {
		unsafe { v_tmp.free() }
	}
	for step := 0; step < 8; step++ {
		for j := 0; j < 6; j++ {
			v_tmp[j] = vecs[step * 6 + j]
		}
		f_cur.rank1_update_in_place(0.75, v_tmp)!
	}
	for step := 7; step >= 0; step-- {
		for j := 0; j < 6; j++ {
			v_tmp[j] = vecs[step * 6 + j]
		}
		f_cur.rank1_downdate_in_place(0.75, v_tmp)!
	}
	assert chol_factor_rel_diff(f_cur, f_orig)! < 1e-12
}

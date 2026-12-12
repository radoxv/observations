module uncertainty

import base.errors
import math

// Deterministic splitmix64 PRNG for reproducible property tests.
struct Prng {
mut:
	state u64
}

fn (mut p Prng) next_u64() u64 {
	p.state += 0x9e3779b97f4a7c15
	mut z := p.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

fn (mut p Prng) next_f64(lo f64, hi f64) f64 {
	u := f64(p.next_u64() >> 11) / f64(u64(1) << 53)
	return lo + u * (hi - lo)
}

// Independent 2x2 cofactor-inverse oracle.
fn invert_2x2_oracle(m []f64) []f64 {
	det := m[0] * m[3] - m[1] * m[2]
	mut inv := []f64{len: 4, cap: 4}
	inv[0] = m[3] / det
	inv[1] = -m[1] / det
	inv[2] = -m[2] / det
	inv[3] = m[0] / det
	return inv
}

// Independent 3x3 cofactor-inverse oracle.
fn invert_3x3_oracle(m []f64) []f64 {
	c00 := m[4] * m[8] - m[5] * m[7]
	c01 := -(m[3] * m[8] - m[5] * m[6])
	c02 := m[3] * m[7] - m[4] * m[6]
	c10 := -(m[1] * m[8] - m[2] * m[7])
	c11 := m[0] * m[8] - m[2] * m[6]
	c12 := -(m[0] * m[7] - m[1] * m[6])
	c20 := m[1] * m[5] - m[2] * m[4]
	c21 := -(m[0] * m[5] - m[2] * m[3])
	c22 := m[0] * m[4] - m[1] * m[3]
	det := m[0] * c00 + m[1] * c01 + m[2] * c02
	mut inv := []f64{len: 9, cap: 9}
	inv[0] = c00 / det
	inv[1] = c10 / det
	inv[2] = c20 / det
	inv[3] = c01 / det
	inv[4] = c11 / det
	inv[5] = c21 / det
	inv[6] = c02 / det
	inv[7] = c12 / det
	inv[8] = c22 / det
	return inv
}

fn quad_form_oracle(inv_m []f64, r []f64, n int) f64 {
	mut acc := 0.0
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			acc += r[i] * inv_m[i * n + j] * r[j]
		}
	}
	return acc
}

fn test_law_interval_enclosure_and_semilattice() ! {
	mut rng := Prng{
		state: 0x1a2b3c4d5e6f7788
	}
	ks := [-3.5, 0.0, 2.5]!
	for _ in 0 .. 200 {
		a0 := rng.next_f64(-100.0, 100.0)
		a1 := a0 + rng.next_f64(0.0, 50.0)
		b0 := rng.next_f64(-100.0, 100.0)
		b1 := b0 + rng.next_f64(0.0, 50.0)
		c0 := rng.next_f64(-100.0, 100.0)
		c1 := c0 + rng.next_f64(0.0, 50.0)
		a := new_interval(a0, a1)!
		b := new_interval(b0, b1)!
		c := new_interval(c0, c1)!

		// Midpoint containment
		assert a.contains(a.midpoint())
		assert b.contains(b.midpoint())

		// Hull semilattice laws
		h_ab := a.hull(b)!
		h_ba := b.hull(a)!
		assert h_ab.lower() == h_ba.lower() && h_ab.upper() == h_ba.upper()
		assert h_ab.contains(a.lower()) && h_ab.contains(a.upper())
		assert h_ab.contains(b.lower()) && h_ab.contains(b.upper())
		h_aa := a.hull(a)!
		assert h_aa.lower() == a.lower() && h_aa.upper() == a.upper()
		h_abc1 := h_ab.hull(c)!
		h_abc2 := a.hull(b.hull(c)!)!
		assert h_abc1.lower() == h_abc2.lower() && h_abc1.upper() == h_abc2.upper()

		// Minkowski arithmetic containment
		x := rng.next_f64(a.lower(), a.upper())
		y := rng.next_f64(b.lower(), b.upper())
		assert a.add(b)!.contains(x + y)
		assert a.sub(b)!.contains(x - y)
		for k in ks {
			assert a.scale(k)!.contains(k * x)
		}

		// Intersect commutativity, idempotence, associativity, and disjointness
		i1 := a.intersect(b)
		i2 := b.intersect(a)
		if i1 != none && i2 != none {
			assert i1.lower() == i2.lower() && i1.upper() == i2.upper()
		} else {
			assert i1 == none && i2 == none
		}
		iaa := a.intersect(a) or {
			assert false
			Interval{}
		}
		assert iaa.lower() == a.lower() && iaa.upper() == a.upper()
		i_ab_c := if i_ab := a.intersect(b) { i_ab.intersect(c) } else { none }
		i_a_bc := if i_bc := b.intersect(c) { a.intersect(i_bc) } else { none }
		if i_ab_c != none && i_a_bc != none {
			assert i_ab_c.lower() == i_a_bc.lower() && i_ab_c.upper() == i_a_bc.upper()
		} else {
			assert i_ab_c == none && i_a_bc == none
		}
		disjoint := new_interval(a.upper() + 1.0, a.upper() + 2.0)!
		assert a.intersect(disjoint) == none
	}
}

fn check_mahalanobis_and_oracle_trial(mut rng Prng, n int) ! {
	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}
	// Construct PD matrix A = B * B^T + 0.5 * I
	mut b_mat := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { b_mat.free() }
	}
	for i := 0; i < n * n; i++ {
		b_mat[i] = rng.next_f64(-2.0, 2.0)
	}
	mut a_mat := []f64{len: n * n, cap: n * n}
	defer {
		unsafe { a_mat.free() }
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			mut s := if i == j { 0.5 } else { 0.0 }
			for k := 0; k < n; k++ {
				s += b_mat[i * n + k] * b_mat[j * n + k]
			}
			a_mat[i * n + j] = s
		}
	}
	mut cov := new_covariance(n, a_mat, cfg)!
	defer {
		cov.destroy()
	}

	mut r := []f64{len: n, cap: n}
	defer {
		unsafe { r.free() }
	}
	mut neg_r := []f64{len: n, cap: n}
	defer {
		unsafe { neg_r.free() }
	}
	mut scaled_r := []f64{len: n, cap: n}
	defer {
		unsafe { scaled_r.free() }
	}
	mut zeros := []f64{len: n, cap: n}
	defer {
		unsafe { zeros.free() }
	}
	k_scale := -2.5
	for i := 0; i < n; i++ {
		r[i] = rng.next_f64(-3.0, 3.0)
		neg_r[i] = -r[i]
		scaled_r[i] = k_scale * r[i]
	}

	assert cov.mahalanobis_sq(zeros)! == 0.0
	d2 := cov.mahalanobis_sq(r)!
	assert d2 >= 0.0
	assert math.abs(cov.mahalanobis_sq(neg_r)! - d2) < 1e-11
	assert math.abs(cov.mahalanobis_sq(scaled_r)! - (k_scale * k_scale * d2)) < 1e-9

	if n == 2 {
		mut inv2 := invert_2x2_oracle(a_mat)
		defer {
			unsafe { inv2.free() }
		}
		ref := quad_form_oracle(inv2, r, 2)
		assert math.abs(d2 - ref) < 1e-10
	} else if n == 3 {
		mut inv3 := invert_3x3_oracle(a_mat)
		defer {
			unsafe { inv3.free() }
		}
		ref := quad_form_oracle(inv3, r, 3)
		assert math.abs(d2 - ref) < 1e-9
	}

	// Linear propagation oracle J * Sigma * J^T
	out_dim := if n == 2 { 3 } else { 2 }
	mut jac := []f64{len: out_dim * n, cap: out_dim * n}
	defer {
		unsafe { jac.free() }
	}
	for i := 0; i < jac.len; i++ {
		jac[i] = rng.next_f64(-2.0, 2.0)
	}
	mut prop := cov.propagate_linear(jac, out_dim, cfg)!
	defer {
		prop.destroy()
	}
	for i := 0; i < out_dim; i++ {
		for j := 0; j < out_dim; j++ {
			mut expected := 0.0
			for p := 0; p < n; p++ {
				for q := 0; q < n; q++ {
					expected += jac[i * n + p] * a_mat[p * n + q] * jac[j * n + q]
				}
			}
			assert math.abs(prop.at(i, j)! - expected) < 1e-10
			assert prop.at(i, j)! == prop.at(j, i)!
		}
	}
}

fn assert_not_pd(c Covariance) ! {
	assert !c.is_positive_definite(0.0)!
}

fn check_rank1_psd_law() ! {
	cfg := CovarianceConfig{}
	v := [2.0, -1.0, 0.5]!
	mut r1 := []f64{len: 9, cap: 9}
	defer {
		unsafe { r1.free() }
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			r1[i * 3 + j] = v[i] * v[j]
		}
	}
	mut cov_r1 := new_covariance(3, r1, cfg)!
	defer {
		cov_r1.destroy()
	}
	assert_not_pd(cov_r1)!
}

fn check_indef_rejected_law() {
	cfg := CovarianceConfig{}
	mut indef := [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
	if mut bad := new_covariance(3, indef, cfg) {
		bad.destroy()
		unsafe { indef.free() }
		assert false
	} else {
		assert errors.code_of(err) == err_not_psd
		errors.destroy_error(err)
	}
	unsafe { indef.free() }
}

fn test_law_covariance_mahalanobis_and_propagation() ! {
	mut rng := Prng{
		state: 0xdeadbeef12345678
	}
	for _ in 0 .. 25 {
		check_mahalanobis_and_oracle_trial(mut rng, 2)!
		check_mahalanobis_and_oracle_trial(mut rng, 3)!
	}
	check_rank1_psd_law()!
	check_indef_rejected_law()
}

fn check_cov_fusion_trial(mut rng Prng) ! {
	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}
	mut a_mat := []f64{len: 4, cap: 4}
	mut b_mat := []f64{len: 4, cap: 4}
	defer {
		unsafe {
			a_mat.free()
			b_mat.free()
		}
	}
	a00 := rng.next_f64(0.5, 4.0)
	a11 := rng.next_f64(0.5, 4.0)
	a01 := rng.next_f64(-0.4, 0.4) * math.sqrt(a00 * a11)
	a_mat[0] = a00
	a_mat[1] = a01
	a_mat[2] = a01
	a_mat[3] = a11

	b00 := rng.next_f64(0.5, 4.0)
	b11 := rng.next_f64(0.5, 4.0)
	b01 := rng.next_f64(-0.4, 0.4) * math.sqrt(b00 * b11)
	b_mat[0] = b00
	b_mat[1] = b01
	b_mat[2] = b01
	b_mat[3] = b11

	mut cov_a := new_covariance(2, a_mat, cfg)!
	mut cov_b := new_covariance(2, b_mat, cfg)!
	defer {
		cov_a.destroy()
		cov_b.destroy()
	}

	mut ma := [rng.next_f64(-10.0, 10.0), rng.next_f64(-10.0, 10.0)]
	mut mb := [rng.next_f64(-10.0, 10.0), rng.next_f64(-10.0, 10.0)]
	defer {
		unsafe {
			ma.free()
			mb.free()
		}
	}

	mut fm1, mut fc1 := fuse_covariance_gaussian(ma, cov_a, mb, cov_b, cfg)!
	mut fm2, mut fc2 := fuse_covariance_gaussian(mb, cov_b, ma, cov_a, cfg)!
	defer {
		unsafe {
			fm1.free()
			fm2.free()
		}
		fc1.destroy()
		fc2.destroy()
	}

	// Commutativity & trace monotonicity
	assert math.abs(fm1[0] - fm2[0]) < 1e-11
	assert math.abs(fm1[1] - fm2[1]) < 1e-11
	assert fc1.trace()! <= math.min(cov_a.trace()!, cov_b.trace()!) + 1e-12

	// Independent 2x2 information-form oracle: (A^-1 + B^-1)^-1 and fused mean
	mut inv_a := invert_2x2_oracle(a_mat)
	mut inv_b := invert_2x2_oracle(b_mat)
	mut info := []f64{len: 4, cap: 4}
	defer {
		unsafe {
			inv_a.free()
			inv_b.free()
			info.free()
		}
	}
	for i := 0; i < 4; i++ {
		info[i] = inv_a[i] + inv_b[i]
	}
	mut ref_cov := invert_2x2_oracle(info)
	defer {
		unsafe { ref_cov.free() }
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			assert math.abs(fc1.at(i, j)! - ref_cov[i * 2 + j]) < 1e-11
		}
	}
	// Fused mean oracle: (A^-1 + B^-1)^-1 * (A^-1 * ma + B^-1 * mb)
	mut rhs := []f64{len: 2, cap: 2}
	defer {
		unsafe { rhs.free() }
	}
	for i := 0; i < 2; i++ {
		rhs[i] = (inv_a[i * 2] * ma[0] + inv_a[i * 2 + 1] * ma[1]) +
			(inv_b[i * 2] * mb[0] + inv_b[i * 2 + 1] * mb[1])
	}
	for i := 0; i < 2; i++ {
		ref_m := ref_cov[i * 2] * rhs[0] + ref_cov[i * 2 + 1] * rhs[1]
		assert math.abs(fm1[i] - ref_m) < 1e-11
	}
}

fn make_random_pd(mut rng Prng, n int) []f64 {
	mut b := []f64{len: n * n, cap: n * n}
	for i := 0; i < n * n; i++ {
		b[i] = rng.next_f64(-1.5, 1.5)
	}
	mut a := []f64{len: n * n, cap: n * n}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			mut s := if i == j { 0.5 } else { 0.0 }
			for k := 0; k < n; k++ {
				s += b[i * n + k] * b[j * n + k]
			}
			a[i * n + j] = s
		}
	}
	unsafe { b.free() }
	return a
}

fn check_cov_fusion_3x3_oracle(mut rng Prng) ! {
	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}
	mut a_mat := make_random_pd(mut rng, 3)
	mut b_mat := make_random_pd(mut rng, 3)
	defer {
		unsafe {
			a_mat.free()
			b_mat.free()
		}
	}
	mut cov_a := new_covariance(3, a_mat, cfg)!
	mut cov_b := new_covariance(3, b_mat, cfg)!
	defer {
		cov_a.destroy()
		cov_b.destroy()
	}
	mut ma := [rng.next_f64(-10.0, 10.0), rng.next_f64(-10.0, 10.0), rng.next_f64(-10.0, 10.0)]
	mut mb := [rng.next_f64(-10.0, 10.0), rng.next_f64(-10.0, 10.0), rng.next_f64(-10.0, 10.0)]
	defer {
		unsafe {
			ma.free()
			mb.free()
		}
	}
	mut fm, mut fc := fuse_covariance_gaussian(ma, cov_a, mb, cov_b, cfg)!
	defer {
		unsafe { fm.free() }
		fc.destroy()
	}
	mut inv_a := invert_3x3_oracle(a_mat)
	mut inv_b := invert_3x3_oracle(b_mat)
	mut info := []f64{len: 9, cap: 9}
	defer {
		unsafe {
			inv_a.free()
			inv_b.free()
			info.free()
		}
	}
	for i := 0; i < 9; i++ {
		info[i] = inv_a[i] + inv_b[i]
	}
	mut ref_cov := invert_3x3_oracle(info)
	defer {
		unsafe { ref_cov.free() }
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			assert math.abs(fc.at(i, j)! - ref_cov[i * 3 + j]) < 1e-9
		}
	}
	mut rhs := []f64{len: 3, cap: 3}
	defer {
		unsafe { rhs.free() }
	}
	for i := 0; i < 3; i++ {
		mut s := 0.0
		for j := 0; j < 3; j++ {
			s += inv_a[i * 3 + j] * ma[j] + inv_b[i * 3 + j] * mb[j]
		}
		rhs[i] = s
	}
	for i := 0; i < 3; i++ {
		mut ref_m := 0.0
		for j := 0; j < 3; j++ {
			ref_m += ref_cov[i * 3 + j] * rhs[j]
		}
		assert math.abs(fm[i] - ref_m) < 1e-9
	}
}

fn check_cov_fusion_ndim_ops(cov_a Covariance, cov_b Covariance, fm1 []f64, fc1 Covariance, fm2 []f64, fc2 Covariance, n int) ! {
	fc1_pd := fc1.is_positive_definite(0.0)!
	tr_fc1 := fc1.trace()!
	tr_a := cov_a.trace()!
	tr_b := cov_b.trace()!
	assert fc1_pd
	assert tr_fc1 <= math.min(tr_a, tr_b) + 1e-10
	for i := 0; i < n; i++ {
		assert math.abs(fm1[i] - fm2[i]) < 1e-9
		for j := 0; j < n; j++ {
			v1 := fc1.at(i, j)!
			v2 := fc2.at(i, j)!
			assert math.abs(v1 - v2) < 1e-9
		}
	}
}

fn check_cov_fusion_ndim_trial(mut rng Prng, n int) ! {
	cfg := CovarianceConfig{
		sym_tol: 1e-12
		psd_tol: 1e-12
	}
	mut a_mat := make_random_pd(mut rng, n)
	mut b_mat := make_random_pd(mut rng, n)
	mut cov_a := new_covariance(n, a_mat, cfg) or {
		unsafe {
			a_mat.free()
			b_mat.free()
		}
		return err
	}
	mut cov_b := new_covariance(n, b_mat, cfg) or {
		cov_a.destroy()
		unsafe {
			a_mat.free()
			b_mat.free()
		}
		return err
	}
	unsafe {
		a_mat.free()
		b_mat.free()
	}
	mut ma := []f64{len: n, cap: n}
	mut mb := []f64{len: n, cap: n}
	for i := 0; i < n; i++ {
		ma[i] = rng.next_f64(-10.0, 10.0)
		mb[i] = rng.next_f64(-10.0, 10.0)
	}
	mut fm1, mut fc1 := fuse_covariance_gaussian(ma, cov_a, mb, cov_b, cfg) or {
		cov_a.destroy()
		cov_b.destroy()
		unsafe {
			ma.free()
			mb.free()
		}
		return err
	}
	mut fm2, mut fc2 := fuse_covariance_gaussian(mb, cov_b, ma, cov_a, cfg) or {
		cov_a.destroy()
		cov_b.destroy()
		fc1.destroy()
		unsafe {
			ma.free()
			mb.free()
			fm1.free()
		}
		return err
	}
	check_cov_fusion_ndim_ops(cov_a, cov_b, fm1, fc1, fm2, fc2, n) or {
		cov_a.destroy()
		cov_b.destroy()
		fc1.destroy()
		fc2.destroy()
		unsafe {
			ma.free()
			mb.free()
			fm1.free()
			fm2.free()
		}
		return err
	}
	cov_a.destroy()
	cov_b.destroy()
	fc1.destroy()
	fc2.destroy()
	unsafe {
		ma.free()
		mb.free()
		fm1.free()
		fm2.free()
	}
}

fn test_law_gaussian_fusion_properties() ! {
	mut rng := Prng{
		state: 0x9988776655443322
	}
	for _ in 0 .. 40 {
		ma := rng.next_f64(-50.0, 50.0)
		mb := rng.next_f64(-50.0, 50.0)
		mc := rng.next_f64(-50.0, 50.0)
		sa := rng.next_f64(0.2, 5.0)
		sb := rng.next_f64(0.2, 5.0)
		sc := rng.next_f64(0.2, 5.0)

		m12, s12 := fuse_scalar_gaussian(ma, sa, mb, sb)!
		m21, s21 := fuse_scalar_gaussian(mb, sb, ma, sa)!
		assert math.abs(m12 - m21) < 1e-12
		assert math.abs(s12 - s21) < 1e-12
		assert s12 < math.min(sa, sb)

		// Closed-form scalar oracle
		pa := 1.0 / (sa * sa)
		pb := 1.0 / (sb * sb)
		ref_s := math.sqrt(1.0 / (pa + pb))
		ref_m := (pa * ma + pb * mb) / (pa + pb)
		assert math.abs(m12 - ref_m) < 1e-12
		assert math.abs(s12 - ref_s) < 1e-12

		m_ab_c, s_ab_c := fuse_scalar_gaussian(m12, s12, mc, sc)!
		m23, s23 := fuse_scalar_gaussian(mb, sb, mc, sc)!
		m_a_bc, s_a_bc := fuse_scalar_gaussian(ma, sa, m23, s23)!
		assert math.abs(m_ab_c - m_a_bc) < 1e-11
		assert math.abs(s_ab_c - s_a_bc) < 1e-11

		// Equal mean preservation
		meq, _ := fuse_scalar_gaussian(ma, sa, ma, sb)!
		assert meq == ma

		check_cov_fusion_trial(mut rng)!
		check_cov_fusion_3x3_oracle(mut rng)!
	}
	for dim in 1 .. 9 {
		check_cov_fusion_ndim_trial(mut rng, dim)!
	}
}
